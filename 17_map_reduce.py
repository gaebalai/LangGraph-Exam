from langgraph.graph import StateGraph, START, END
from langgraph.types import Send  # Map-Reduce用のSend API
from typing import TypedDict, List, Annotated, Dict
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import operator
import time
import os

# 1단계: Map-Reduce 지원 기본설정
load_dotenv()

# LLM설정
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
)

# 2단계: 상태 스키마 및 데이터 모델 정의
class SimpleTopics(BaseModel):
    topics: List[str] = Field(..., min_items=3, max_items=3)

class OverallState(TypedDict):
    research_field: str                          # 연구 분야
    subtopics: List[str]                         # 하위 주제
    papers: Annotated[List[Dict], operator.add]  # 논문 정보(자동 집계)
    summary: str                                 # 연구 요약

#3단계: Send API로 Map 처리
def split_research_field(state: OverallState):
    """연구 분야를 세 개의 하위 주제로 나누기"""
    print(f"🎯 研究分野「{state['research_field']}」を3つに分けます")

    prompt = f"""연구 분야 '{state['research_field']}'를 반드시 세 가지 구체적인 하위 주제로 나누어야 합니다.

    JSON 형식으로 다음과 같이 반환하십시오:
    {{
        "topics": ["하위 주제 1", "하위 주제 2", "하위 주제 3"]
    }}

    예: 
    기계학습 → {{"topics": ["깊은 학습", "강화 학습", "자연 언어 처리"]}} 
    데이터과학 → {{"topics": ["통계 분석", "데이터 시각화", "예측 모델링"]}} 
    컴퓨터비전 → {{"topics": ["이미지 인식", "물체 감지", "이미지 생성"]}}

    대상 연구 분야: {state['research_field']}
    반드시 세 개의 다른 하위 주제를 반환하십시오."""

    # AI에게 반드시 3개를 돌려준다
    structured_llm = llm.with_structured_output(SimpleTopics)

    try:
        result = structured_llm.invoke([HumanMessage(content=prompt)])
        print(f"   📝 결과: {result.topics}")
        return {"subtopics": result.topics}
    except Exception as e:
        print(f"   ⚠️ 구조화된 출력 오류: {e}")
        # 대체: 기본 세 가지 하위 주제
        fallback_topics = [
            f"{state['research_field']}의 기초 이론",
            f"{state['research_field']}의 응용 기술",
            f"{state['research_field']}의 최신 연구"
        ]
        print(f"   🔄 폴백 결과: {fallback_topics}")
        return {"subtopics": fallback_topics}

def continue_to_research(state: OverallState):
    """Send API에서 각 주제를 병렬 처리로 보내기"""
    # Send API로 여러 작업을 병렬 실행
    # Send (노드명, 상태) 형식으로 동적으로 노드 생성
    return [Send("research_topic", {"topic": topic}) for topic in state["subtopics"]]

def research_topic(state: Dict):
    """각 주제에 대한 연구 정보 수집(병렬 실행)"""
    topic = state["topic"]
    print(f"   🔍 '{topic}' 」조사 중...")

    prompt = f"""'{topic}'에 대해 알기 쉬운 논문 정보를 알려주세요.

    다음을 포함하여 설명하십시오.
    - 이 분야의 기본적인 설명(초보자라도 알 수 있듯이)
    - 중요한 연구 포인트
    - 왜 이 연구가 주목받고 있는가

    연구 분야: {topic}
   이해하기 쉽게 설명하십시오:"""

    response = llm.invoke([HumanMessage(content=prompt)])

    # Annotated[List[Dict], operator.add]에 의해 자동으로 집계됨
    return {
        "papers": [{
            "topic": topic,
            "content": response.content,
            "timestamp": time.time()
        }]
    }

# 4단계: Reduce 단계구현
def create_summary(state: OverallState):
    """모든 논문 정보를 모아서 연구 요약 만들기"""
    print("🏆 논문 정보를 정리하고 있습니다....")

    # Annotated에서 자동 집계된 결과 얻기
    all_papers = state["papers"]
    research_field = state["research_field"]

    print(f"   📄 {len(all_papers)}개의 연구 결과 통합 중...")

    # 각 논문 정보를 텍스트로 변환
    papers_text = "\n\n".join([
        f"■ {p['topic']}연구\n{p['content']}"
        for p in all_papers
    ])

    prompt = f"""아래의 '{research_field}'에 대한 연구 정보를 요약하고, 이해하기 쉬운 요약을 만드십시오.

    연구 정보:
    {papers_text}
    """

    response = llm.invoke([HumanMessage(content=prompt)])
    summary = response.content.strip()
    return {"summary": summary}






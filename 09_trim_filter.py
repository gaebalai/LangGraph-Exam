import os
from dotenv import load_dotenv
from langchain_core.messages import (
    AnyMessage, HumanMessage, AIMessage, SystemMessage,
    filter_messages, trim_messages  # 메시지 관리의 주요 기능
)
from langgraph.graph import MessagesState  # 메시지 관리의 주요기능
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import RunnableLambda  # 체인 처리용

# 1단계: 기본 라이브러리 가져오기 및 상태 정의
# 환경변수로드
load_dotenv()

# 2단계: 메시지 필터링(유형, 이름, ID로 씨닝)
def select_for_model(all_msgs: list[AnyMessage]) -> list[AnyMessage]:
    """모델에 대한 메시지 추출"""
    # Human/AI에만 한정（System제외로 통일）
    msgs = filter_messages(all_msgs, include_types=[HumanMessage, AIMessage])

    # 특정name제외（예시용, bot등）
    msgs = filter_messages(msgs, exclude_names=["example_user", "example_assistant"])

    return msgs  # include_types, exclude_names로 유연하게 추출

# 3단계: 메시지 트리밍(토큰 제한에 안전하게 맞추기)
def shrink_for_context(msgs: list[AnyMessage]) -> list[AnyMessage]:
    """컨텍스트 길이 제한에 맞게 메시지 압축"""
    llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
)  # 실제 모델로 정확도 향상
    return trim_messages(
        msgs,
        strategy="last",                          # 최신 우선순위로 남기기
        token_counter=llm,                       # 실제 모델에서 정확한 토큰 수
        max_tokens=800,                          # 목표: 입력 800 토큰 정도
        start_on="human",                        # 선두는 Human(또는 System→Human)
        end_on=("human", "tool"),               # 끝은 Human 또는 Tool
        include_system=False,                    # System 메시지는 제외로 통일
        allow_partial=False,                     # 메시지 중간 잘라내기
    )  # 토큰 기준 + 유효한 대화형 유지

# 4단계: LLM 전처리 체인(filter → trim → LLM)
def build_prompt(state: MessagesState) -> list[AnyMessage]:
    """LLM 호출 직전에 메시지를 정리하고 준비"""
    msgs = select_for_model(state["messages"])  # filter: 필요한 메시지만 추출
    msgs = shrink_for_context(msgs)             # trim: 토큰 제한 내에 압축
    return msgs  # 정리된 메시지를 LLM에 전달

# 5단계: Runnable 합성 버전(체인 처리)
# LLM초기화
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# filter → trim → LLM체인 생성
filter_step = RunnableLambda(lambda msgs: filter_messages(msgs, include_types=[HumanMessage, AIMessage]))
trim_step = RunnableLambda(lambda msgs: trim_messages(
    msgs, strategy="last", token_counter=llm, max_tokens=800, start_on="human"  # 실제 모델에서 정밀도 향상
))

# 체인으로 합성
preprocessing_chain = filter_step | trim_step | llm  # 파이프로 전처리 → LLM 자동화

# 6단계: 실행 및 테스트
def create_sample_messages():
    """샘플 메시지 만들기"""
    return [
        SystemMessage("연구 도우미에 오신 것을 환영합니다"),
        HumanMessage("LangGraph에 대해 알려주세요"),
        AIMessage("LangGraph는 상태가 있는 워크플로를 구축하는 라이브러리입니다"),
        HumanMessage("구체적인 사용 예시는?"),
        AIMessage("챗봇, 에이전트, 여러 단계 추론 시스템 등에 사용됩니다"),
        HumanMessage("메시지 관리는 어떻게 합니까?"),
        AIMessage("filter_messages 및 trim_messages로 효율적으로 관리할 수 있습니다")
    ]

def demo_build_prompt_with_llm():
    """build_prompt를 사용한 실제 LLM 호출 예시"""
    llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
)
    sample_messages = create_sample_messages()

    # filter → trim 실행
    prompt_msgs = build_prompt({"messages": sample_messages})
    print(f"🔄 전처리 완료: {len(prompt_msgs)}개의 메시지를 LLM에 보내기")

    # LLM에 실제로 던지기 (임의 실행)
    # reply = llm.invoke(prompt_msgs)
    # print("🗣️ LLM응답:", reply.content[:100], "...")

def demo_trim_filter():
    """trim-filter-messages의 완전한 데모"""
    print("📚 Trim & Filter Messages 데모")
    print("=" * 50)

    # 샘플 메시지 작성
    sample_messages = create_sample_messages()
    print(f"초기 메시지 수: {len(sample_messages)}")

    # filter → trim 실행
    filtered_msgs = select_for_model(sample_messages)
    trimmed_msgs = shrink_for_context(filtered_msgs)

    print(f"필터 후: {len(filtered_msgs)}건")
    print(f"자르기 후: {len(trimmed_msgs)}건")

    # 결과표시
    print("\n마지막으로 남은 메시지:")
    for i, msg in enumerate(trimmed_msgs, 1):
        print(f"  {i}. [{type(msg).__name__}] {msg.content[:50]}...")

if __name__ == "__main__":
    demo_trim_filter()
    # demo_build_prompt_with_llm()  # LLM 호출 예(주석 처리)

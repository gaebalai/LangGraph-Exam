"""
research_assistant.py
AI학술연구지원 어시스턴트
작성자: 김재우 (gaebalai.official@gmail.com)

StateGraph, Chain, Router, Agent, Memory 통합
"""

from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
from datetime import datetime
import asyncio
import json
import os

from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
import arxiv

from langchain_core.runnables import RunnableConfig

# 1단계: 기본 설정 및 StateGraph 정의 확인
# 환경 변수 로드
load_dotenv()

# ================================================================
# 공통 LLM 설정
# ================================================================
def create_llm():
    """공통 LLM 초기화 함수(환경 미설정 시에는 None)"""
    try:
        if not os.getenv("GOOGLE_API_KEY"):
            print("⚠️ GOOGLE_API_KEY가 설정되지 않았습니다. LLM 기능이 제한됩니다.")
            return None

        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        )
    except Exception as e:
        print(f"⚠️ LLM 초기화 오류: {e}")
        raise

# ================================================================
# Multiple Schemas: 여러 스키마 정의
# ================================================================
class UserProfile(BaseModel):
    """사용자 프로필 스키마"""
    user_id: str = Field(description="사용자ID")
    research_fields: List[str] = Field(default_factory=list, description="연구분야")
    preferred_language: str = Field(default="ja", description="우선언어")
    search_history: List[str] = Field(default_factory=list, description="검색기록")
    search_results_limit: int = Field(default=50, description="검색결과상한")
    display_results_count: int = Field(default=3, description="표시할 논문수")

class SearchSession(BaseModel):
    """검색 세션 스키마"""
    session_id: str = Field(description="세션ID")
    start_time: datetime = Field(default_factory=datetime.now, description="시작 시간")
    query_count: int = Field(default=0, description="쿼리 횟수")
    total_results: int = Field(default=0, description="총 결과 수")

class ResearchState(BaseModel):
    """연구 도우미의 상태 관리（Pydantic State + Multiple Schemas）"""
    query: str = Field(default="", description="연구 질문")
    route: str = Field(default="", description="Router 판정 결과")
    language: str = Field(default="unknown", description="언어")
    translated_query: str = Field(default="", description="번역 후 쿼리")
    search_results: List[Dict[str, Any]] = Field(
        default_factory=list, description="검색 결과"
    )
    filtered_messages: List[Dict[str, Any]] = Field(
        default_factory=list, description="필터링된 메시지"
    )
    user_profile: UserProfile = Field(
        default_factory=lambda: UserProfile(user_id="default_user"),
        description="사용자 프로필"
    )
    session: SearchSession = Field(
        default_factory=lambda: SearchSession(
            session_id=f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        ),
        description="검색 세션"
    )
    current_step: str = Field(default="start", description="현재 단계")
    needs_confirmation: bool = Field(default=False, description="사용자 확인 필요")
    confirmation_message: str = Field(default="", description="확인 메시지")

    # 통합 Intent 처리 필드
    intent: str = Field(default="", description="입력 의도（research/other）")
    intent_confidence: float = Field(default=0.0, description="의도 판정 신뢰도")

    # 전문 분석 필드
    analysis_result: str = Field(default="", description="전문 분석 결과")
    research_field: str = Field(default="", description="연구 분야")
    specialist_role: str = Field(default="", description="전문가 역할")
    platform_configured: bool = Field(default=False, description="Platform설정이 적용되었는지")

# 2단계: 통합 Intent 처리 시스템 설계
# ================================================================
# 통합 Intent 처리 : 효율적인 의도 해석 및 번역 통합 시스템
# ================================================================
class IntentAnalyzer:
    """통합 Intent 처리 시스템: LLM 호출로 의도 해석·번역"""

    def __init__(self):
        self.llm = create_llm()

    def analyze_and_process(self, query: str) -> tuple[str, float, str, str]:
        """
        LLM 호출로 의도 해석 및 번역을 통합 실행
        Returns: (intent, confidence, language, processed_query)
        """
        if not self.llm:
            # LLM이 설정되지 않은 경우 폴백 처리
            return "research", 0.5, "unknown", query

        # 통합 처리 프롬프트 설계
        prompt = f"""
        사용자 입력을 한 번에 분석하고 처리하십시오: 

        사용자 입력: "{query}"

        다음 통합 작업을 수행합니다：
        1. 의도 분류: "research" (학술/논문 검색) 또는 "other" (인사/잡담)
        2. 신뢰도 평가 (0.0-1.0)
        3. 번역 (research 의도의 경우 학술 검색용 영어 번역)

        답변 형식:
        Intent: research/other
        Confidence: 0.XX
        Language: en/non_en/unknown
        Query: [other 의도라면 원래대로, research이고 비영어라면 영어 번역]
        """

        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            content = response.content.strip()

            # 기본값
            intent = "research"
            confidence = 0.5
            language = "unknown"
            processed_query = query

            # 응답 분석
            lines = content.lower().split('\n')
            for line in lines:
                if line.startswith('intent:'):
                    intent = line.split(':', 1)[1].strip()
                elif line.startswith('confidence:'):
                    try:
                        confidence = float(line.split(':', 1)[1].strip())
                        confidence = min(max(confidence, 0.0), 1.0)
                    except:
                        pass
                elif line.startswith('language:'):
                    language = line.split(':', 1)[1].strip()
                elif line.startswith('query:'):
                    processed_query = line.split(':', 1)[1].strip()

            return intent, confidence, language, processed_query

        except Exception as e:
            raise Exception(f"Intent분석 오류: {e}")

intent_analyzer = IntentAnalyzer()

# ================================================================
# Router: Intent 판정에 의한 처리 분기 제어
# ================================================================
class RouterProcessor:
    """Router 기술을 통한 LLM 기반 Intent 판정 분기 처리"""

    def __init__(self):
        self.llm = create_llm()

    def route_decision(self, intent: str, confidence: float, query: str) -> str:
        """
        LLM 기반 Intent 판정에 의한 처리 분기 결정
        Returns: "research" or "chat"
        """
        # 높은 신뢰도로 research로 판정 된 경우
        if intent == "research" and confidence >= 0.8:
            return "research"

        # 명확하게 other(인사·잡담)로 판정된 경우
        if intent == "other" and confidence >= 0.8:
            return "chat"

        # 낮은 신뢰도에서도 IntentAnalyzer 판정 사용
        return "research" if intent == "research" else "chat"


# ================================================================
# Chat: 잡담 · 인사 응답 시스템
# ================================================================
class ChatResponder:
    """잡담·인사응답시스템"""

    def __init__(self):
        self.llm = create_llm()

    def generate_response(self, query: str, language: str) -> str:
        """
        잡담·인사에 대한 응답 생성
        """

        prompt = f"""
        사용자 입력: "{query}"

        사용자 입력과 같은 언어로 자연스럽고 친숙하게 응답하세요. 인사하면 따뜻하게 응답하고,
        캐주얼한 질문이라면 도움이 되는 답변을 제공해 주세요.
        반드시 논문 검색 등의 연구 지원이 가능한 것을 안내해 주세요.

        회화조로 100문자 이내로 회답해 주세요.
        """

        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            return response.content.strip()
        except Exception as e:
            raise Exception(f"잡담 응답 오류: {e}")

# ================================================================
# Specialist Analysis: 전문 분야 분석 기술
# ================================================================
class SpecialistAnalyzer:
    """
    전문 분야별 LLM 분석 엔진 - 사회학/경제학/심리학/AI·정보학의 전문 분석
    22장 기반의 LLM기반 기술을 전문분야 분석으로 확장 
    """

    def __init__(self):
        self.llm = create_llm()

    def determine_field(self, query: str) -> tuple[str, str]:
        """LLM에 의한 전문 분야의 자동 판정"""
        if not self.llm:
            return "일반", "당신은 학술 연구 전문가로서 광범위한 관점에서 분석합니다."

        prompt = f"""
연구 질문을 분석하여 최적의 전문 분야를 결정합니다.

연구 질문: "{query}"

전문 분야 선택:
1. 사회학 - 사회구조, 사회문제, 사회제도, 사회변동에 관한 연구
2. 경제학 - 경제 이론, 정책 효과, 시장 분석, 금융 시스템에 관한 연구
3. 심리학 - 인지 행동, 학습 메커니즘, 기억 처리, 심리적 과정에 관한 연구
4. AI·정보학 - 기계 학습, 인공 지능, 정보 처리, 컴퓨터 과학에 관한 연구
5. 일반 - 상기에 해당하지 않거나 복수 분야에 걸친 연구

답변 형식:
분야: [사회학/경제학/심리학/AI·정보학/일반]
역할: [전문가 역할 설명]
"""

        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            content = response.content.strip()

            field = "일반"
            role = "당신은 학술 연구 전문가로서 광범위한 관점에서 분석하십시오."

            lines = content.split('\n')
            for line in lines:
                if line.startswith('분야:'):
                    field = line.split(':', 1)[1].strip()
                elif line.startswith('역할:'):
                    role = line.split(':', 1)[1].strip()

            return field, role

        except Exception as e:
            raise Exception(f"전문 분야 판정 에러: {e}")

    async def analyze_papers(self, papers: List[Dict], query: str, field: str, role: str) -> str:
        """전문 분야에 특화된 논문 분석"""
        if not self.llm or not papers:
            return "분석 대상 논문을 찾을 수 없거나 LLM을 사용할 수 없습니다."

        papers_text = "\n\n".join([
            f"논문{i+1}: {paper.get('title', '')}\n저자: {', '.join(paper.get('authors', [])[:3])}\n개요: {paper.get('summary', '')[:200]}..."
            for i, paper in enumerate(papers[:3])
        ])

        analysis_prompt = [HumanMessage(content=f"""
{role}

연구 질문: "{query}"

다음 논문을 {field} 관점에서 전문적으로 분석하십시오.

{papers_text}

분석 관점:
1. {field}의 이론적 기여
2. 연구 방법의 타당성
3. 실용적인 구현
4. 향후 연구과제

200자 정도로 간결하게 정리해 주세요.
""")]

        try:
            response = await asyncio.to_thread(
                lambda: self.llm.invoke(analysis_prompt)
            )
            return response.content if hasattr(response, 'content') else str(response)
        except Exception as e:
            raise Exception(f"전문 분석 오류: {e}")

# ================================================================
# Memory Management: 세션 및 사용자 설정 관리
# ================================================================
class MemoryManager:
    """메모리 관리 시스템"""
    
    def __init__(self):
        self.sessions = {}
        self.user_settings = UserProfile(user_id="default_user")
    
    def save_session(self, state: ResearchState):
        """세션 저장"""
        session_id = state.session.session_id
        self.sessions[session_id] = {
            'query': state.query,
            'results': state.search_results,
            'timestamp': datetime.now()
        }
    
    def load_session(self, session_id: str) -> Optional[Dict]:
        """세션 로드"""
        return self.sessions.get(session_id)
    
    def list_sessions(self) -> List[str]:
        """세션 목록"""
        return list(self.sessions.keys())
    
    def load_user_settings(self) -> UserProfile:
        """사용자 설정 로드"""
        return self.user_settings
    
    def save_user_settings(self, profile: UserProfile) -> bool:
        """사용자 설정 저장"""
        self.user_settings = profile
        return True

# 글로벌 인스턴스 생성
router_processor = RouterProcessor()
chat_responder = ChatResponder()
specialist_analyzer = SpecialistAnalyzer()  # 전문 분석

# 3단계: Message Filtering 통합
# ================================================================
# Message Filtering: 히스토리 최적화 기술
# ================================================================
class MessageFilter:
    """Message Filtering 기술을 사용한 히스토리 최적화"""

    @staticmethod
    def filter_conversation_history(messages: List[Dict[str, Any]],
                                  max_messages: int = 10) -> List[Dict[str, Any]]:
        """대화 기록 필터링"""
        if len(messages) <= max_messages:
            return messages

        # 중요 메시지 우선 순위 유지
        important = [msg for msg in messages if msg.get('type') in ['system', 'error']]
        recent = messages[-max_messages//2:]

        filtered = important[-max_messages//2:] + recent
        return filtered[-max_messages:]

    @staticmethod
    def summarize_session(session: SearchSession) -> Dict[str, Any]:
        """세션 요약"""
        return {
            'type': 'session_summary',
            'session_id': session.session_id,
            'query_count': session.query_count,
            'total_results': session.total_results,
            'duration': str(datetime.now() - session.start_time)
        }

message_filter = MessageFilter()

# 4단계: Agent 외부 API 검색 시스템 구현
# ================================================================
# Agent: arXiv검색 에이전트 기술
# ================================================================
class ArxivAgent:
    """Agent기술을 사용한 arXiv 검색(arxiv.Search 라이브러리 사용)"""

    def __init__(self):
        # arXiv공식 클라이언트
        self.client = arxiv.Client(
            page_size=10,
            delay_seconds=1.0,  # API예의: 요청 간격
            num_retries=3       # 자동 재시도
        )

    def _search_sync(self, query: str, max_results: int = 10) -> List[Dict[str, Any]]:
        """동기화 arXiv 검색 처리"""
        search = arxiv.Search(query=query, max_results=max_results)
        results = []

        for paper in self.client.results(search):
            authors = [author.name for author in paper.authors[:3]]
            paper_data = {
                'title': paper.title,
                'authors': authors,
                'published': paper.published.strftime('%Y-%m-%d'),
                'summary': paper.summary[:200] + '...' if len(paper.summary) > 200 else paper.summary,
                'url': paper.entry_id
            }
            results.append(paper_data)

        return results

    async def search_papers(self, query: str, max_results: int = 10) -> List[Dict[str, Any]]:
        """arXiv논문 검색(비동기 처리)"""
        return await asyncio.to_thread(self._search_sync, query, max_results)

arxiv_agent = ArxivAgent()


# 5단계: StateGraph 워크플로 구축

# from langchain_core.runnables import RunnableConfig

class ResearchAssistantGraph:
    """AI 학술 연구 지원 어시스턴트 통합 시스템(Ch22 기반 활용)"""

    def __init__(self):
        # 이전 코드 기반 초기화 
        self.intent_analyzer = IntentAnalyzer()
        self.router_processor = RouterProcessor()
        self.chat_responder = ChatResponder()
        self.specialist_analyzer = SpecialistAnalyzer()
        self.memory_manager = MemoryManager()

        # StateGraph구축
        self.workflow = StateGraph(ResearchState)
        self._build_graph()

    def _build_graph(self):
        """이전 코드를 사용한 간단한 워크플로 구축"""
        # 노드 추가
        self.workflow.add_node("intent_analysis", self.intent_analysis_node)
        self.workflow.add_node("router_decision", self.router_decision_node)
        self.workflow.add_node("search", self.search_node)
        self.workflow.add_node("specialist_analysis", self.specialist_analysis_node)
        self.workflow.add_node("chat", self.chat_node)
        self.workflow.add_node("memory", self.memory_node)

        # 엣지 정의(Router 판정에 의한 분기 워크플로우)
        self.workflow.set_entry_point("intent_analysis")
        self.workflow.add_edge("intent_analysis", "router_decision")
        self.workflow.add_conditional_edges(
            "router_decision",
            self.route_condition,
            {
                "research": "search",
                "chat": "chat"
            }
        )
        self.workflow.add_edge("search", "specialist_analysis")
        self.workflow.add_edge("specialist_analysis", "memory")
        self.workflow.add_edge("chat", "memory")
        self.workflow.add_edge("memory", END)

        # 워크플로 컴파일
        self.workflow = self.workflow.compile()

    def _inject_configurable_settings(self, state: ResearchState, config: RunnableConfig):
        """모든 노드 공통: configurable 설정의 state 주입(LangChain Academy 준수)"""
        print(f"🔧 RunnableConfig수신: {config}")
        print(f"🔧 Config type: {type(config)}")

        configurable_found = False

        # RunnableConfig에서 configurable 설정 가져오기
        if config:
            # configurable속성의 직접 액세스
            configurable = getattr(config, 'configurable', {})
            print(f"📋 Configurable属性: {configurable}")

            # 사전 형식으로도 액세스 시도
            if hasattr(config, 'get') and not configurable:
                configurable = config.get('configurable', {})
                print(f"📋 Configurable辞書: {configurable}")

            if configurable:
                # research_field설정
                research_field = configurable.get("research_field")
                if research_field:
                    state.research_field = research_field
                    state.platform_configured = True
                    configurable_found = True
                    print(f"🔧 Platform연구 분야 설정: {research_field}")

                # specialist_role설정
                specialist_role = configurable.get("specialist_role")
                if specialist_role:
                    state.specialist_role = specialist_role
                    configurable_found = True
                    print(f"🎓 Platform전문가 역할 설정: {specialist_role[:50]}...")

                if configurable_found:
                    print("🚀 Platform Assistant설정 완료")
                    return True

        # 설정을 찾을 수없는 경우
        print("ℹ️ configurable 설정을 찾을 수 없습니다(AI 자동 판정 사용)")
        print(f"🔍 Platform설정 확인:")
        print(f"  platform_configured: {getattr(state, 'platform_configured', False)}")
        print(f"  research_field: {getattr(state, 'research_field', '')}")
        print(f"  specialist_role: {getattr(state, 'specialist_role', 'None')[:50]}...")

        return False

    async def intent_analysis_node(self, state: ResearchState, config: RunnableConfig) -> ResearchState:
        """통합 Intent 처리 노드"""
        # Platform Assistant의 configurable 설정을 state에 주입
        self._inject_configurable_settings(state, config)

        # 통합 Intent 처리 사용
        intent, confidence, language, processed_query = self.intent_analyzer.analyze_and_process(state.query)

        # 상태 업데이트
        state.intent = intent
        state.intent_confidence = confidence
        state.language = language
        state.translated_query = processed_query
        state.current_step = "analyzed"

        return state

    async def router_decision_node(self, state: ResearchState, config: RunnableConfig) -> ResearchState:
        """Router 판정 노드"""
        # Platform Assistant설정 주입
        self._inject_configurable_settings(state, config)

        # RouterProcessor 사용
        route = self.router_processor.route_decision(
            state.intent,
            state.intent_confidence,
            state.query
        )

        state.route = route
        state.current_step = "routed"
        return state

    def route_condition(self, state: ResearchState) -> str:
        """조건 분기 판정 함수"""
        return state.route

    async def chat_node(self, state: ResearchState, config: RunnableConfig) -> ResearchState:
        """잡담 응답 노드"""
        # Platform Assistant 설정 주입
        self._inject_configurable_settings(state, config)

        # ChatResponder 사용
        response = self.chat_responder.generate_response(
            state.query,
            state.language
        )

        # 응답을 검색 결과 형식으로 저장(통합된 데이터 구조로 인해)
        state.search_results = [{
            "title": "잡담 응답",
            "summary": response,
            "authors": ["AI Assistant"],
            "published": "2024",
            "link": "#"
        }]

        state.current_step = "chatted"
        return state

    async def search_node(self, state: ResearchState, config: RunnableConfig) -> ResearchState:
        """aarXiv 논문 검색 노드(Router 결정됨)"""
        # Platform Assistant 설정 주입
        self._inject_configurable_settings(state, config)

        # Router 판정에 의해 research 루트에 도달(조건 체크 불필요)

        # 사전 처리된 영어 쿼리 사용
        papers = await arxiv_agent.search_papers(state.translated_query)

        # State Reducers: 중복 제거
        state.search_results = deduplicate_papers(papers)
        state.session.total_results = len(state.search_results)
        state.current_step = "searched"

        return state

    async def specialist_analysis_node(self, state: ResearchState, config: RunnableConfig) -> ResearchState:
        """전문 분석 노드(CSpecialistAnalyzer 활용)"""
        # Platform Assistant 설정 주입(최우선)
        self._inject_configurable_settings(state, config)

        if not state.search_results:
            state.analysis_result = "분석할 논문을 찾을 수 없습니다."
            state.current_step = "completed"
            return state

        # Platform Assistant 설정 최종 확인 및 강제 적용
        platform_configured = (
            (hasattr(state, 'platform_configured') and state.platform_configured) or
            (state.research_field and
             state.specialist_role and
             state.research_field.strip() != "" and
             state.specialist_role.strip() != "" and
             state.research_field != "일반" and
             len(state.research_field.strip()) > 1)
        )

        print(f"🔍 Platform 설정 확인:")
        print(f"  platform_configured: {getattr(state, 'platform_configured', False)}")
        print(f"  research_field: {getattr(state, 'research_field', '')}")
        print(f"  specialist_role: {getattr(state, 'specialist_role', 'None')[:50]}...")

        if platform_configured:
            # Platform Assistant 설정을 최우선 사용
            research_field = state.research_field
            specialist_role = state.specialist_role
            print(f"🚀 Platform Assistant설정 사용: {research_field}")
        else:
            # Platform설정이 유효하지 않은 경우 AI 자동 판정
            print("🤖 Platform 설정을 찾을 수 없기 때문에 AI 자동 판정 실행")
            research_field, specialist_role = self.specialist_analyzer.determine_field(state.query)
            state.research_field = research_field
            state.specialist_role = specialist_role
            print(f"   AI 판정 결과: {research_field}")

        # SpecialistAnalyzer 분석 실행
        analysis = await self.specialist_analyzer.analyze_papers(
            state.search_results,
            state.query,
            research_field,
            specialist_role
        )

        state.analysis_result = f"""🎓 {research_field}전문 분석 결과

연구 질문: {state.query}
전문 분야: {research_field}
논문 수: {len(state.search_results)}件

{analysis}

검색된 주요 논문:
"""

        # 상위 3건의 논문 정보 추가
        for i, paper in enumerate(state.search_results[:3], 1):
            state.analysis_result += f"\n{i}. {paper['title']}\n   저자: {', '.join(paper['authors'][:2])}\n   게시: {paper['published']}\n"

        state.current_step = "analyzed"
        print(f"✅ {research_field}전문 분석 완료")
        return state

    async def memory_node(self, state: ResearchState, config: RunnableConfig) -> ResearchState:
        """Memory 지속성 노드"""
        # Platform Assistant설정 주입
        self._inject_configurable_settings(state, config)

        # Message Filtering: 대화 기록 최적화
        conversation_entry = {
            'type': 'query',
            'content': state.query,
            'results': len(state.search_results),
            'intent': state.intent
        }

        if state.filtered_messages:
            state.filtered_messages = message_filter.filter_conversation_history(
                state.filtered_messages + [conversation_entry]
            )
        else:
            state.filtered_messages = [conversation_entry]

        # 세션 저장
        self.memory_manager.save_session(state)
        state.current_step = "completed"

        return state

# ================================================================
# State Reducers: 결과 통합 기술
# ================================================================
def deduplicate_papers(papers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """State Reducers 기술을 사용한 중복 제거"""
    unique_papers = []
    seen_titles = set()

    for paper in papers:
        title = paper.get('title', '').lower().strip()
        if title not in seen_titles and title and title != 'no title':
            seen_titles.add(title)
            unique_papers.append(paper)

    return unique_papers

# 글로벌 인스턴스 생성
research_graph = ResearchAssistantGraph()


# 6단계: 실제 메뉴 시스템 구현
# ================================================================
# 실용 메뉴 시스템
# ================================================================
async def main():
    """AI 학술 연구 지원 어시스턴트 실용 메뉴"""
    print("🎯 AI학술연구지원 어시스턴트")
    print("=" * 50)

    # ResearchAssistantGraph인스턴스 생성
    assistant = ResearchAssistantGraph()

    while True:
        print("\n📋 메뉴:")
        print("1. 연구·질문")
        print("2. 이력 확인")
        print("3. 설정")
        print("4. 종료")

        try:
            choice = input("\n선택하십시오 (1-4): ").strip()

            if choice == "1":
                # 전문 에이전트 선택 기능
                print("\n🎓 전문 에이전트 선택:")
                print("1. 자동 판정(AI가 내용에 따라 최적으로 처리)")
                print("2. 사회학 전문")
                print("3. 경제학 전문")
                print("4. 심리학 전문")
                print("5. AI·정보학 전문")

                specialist_choice = input("\n전문가 선택(1-5): ").strip()

                # StateGraph워크플로 실행
                query = input("\n💬 질문을 입력하세요: ").strip()
                if query:
                    # 초기 상태 생성
                    initial_state = ResearchState(query=query)

                    # 전문 분야 사전 설정 (수동 선택시)
                    if specialist_choice == "2":
                        initial_state.research_field = "사회학"
                        initial_state.specialist_role = "사회학 전문가로서 사회 구조와 사회 문제의 관점에서 분석하십시오."
                    elif specialist_choice == "3":
                        initial_state.research_field = "경제학"
                        initial_state.specialist_role = "경제학 전문가로서 경제 이론과 시장 분석의 관점에서 분석하십시오."
                    elif specialist_choice == "4":
                        initial_state.research_field = "심리학"
                        initial_state.specialist_role = "심리학 전문가로서 인지 행동과 학습 메커니즘의 관점에서 분석하십시오."
                    elif specialist_choice == "5":
                        initial_state.research_field = "AI/정보학"
                        initial_state.specialist_role = "AI 및 정보학 전문가로서 기계 학습 및 정보 처리 기술 관점에서 분석하십시오."
                    # choice == "1" (자동 판정)인 경우 필드를 비워두고 SpecialistAnalyzer가 자동 판정하도록 합니다.

                    print(f"\n🔄 선택한 전문 에이전트: {initial_state.research_field or '자동 판정'}")

                    # StateGraph워크플로 실행
                    final_state = await assistant.workflow.ainvoke(initial_state)

                    # StateGraph의 결과는 사전 형식으로 반환됨 
                    search_results = final_state.get('search_results', [])

                    print(f"\n✅ 검색 완료!")
                    print(f"📊 결과: {len(search_results)} 件")

                    # 사용자 설정에 따라 표시
                    profile = assistant.memory_manager.load_user_settings()
                    display_count = profile.display_results_count

                    for i, paper in enumerate(search_results[:display_count], 1):
                        print(f"\n{i}. {paper['title']}")
                        # 잡담 응답의 경우 응답 내용 표시
                        if paper['title'] == "잡담 응답":
                            print(f"   {paper['summary']}")
                        else:
                            print(f"   저자: {', '.join(paper['authors'][:2])}")
                            if len(paper['authors']) > 2:
                                print(f"   그외 {len(paper['authors'])-2} 이름")

            elif choice == "2":
                # Memory기록 관리
                print("\n📚 기록:")
                sessions = assistant.memory_manager.list_sessions()

                if sessions:
                    print(f"저장된 세션: {len(sessions)} 건")
                    for session_id in sessions[-10:]:  # 최근 10건
                        session_data = assistant.memory_manager.load_session(session_id)
                        if session_data:
                            query = session_data.get('query', '쿼리 알 수 없음')
                            results_count = len(session_data.get('results', []))
                            print(f"  🔍 {query} ({results_count}건) - {session_id}")
                else:
                    print("  검색 기록 없음")

            elif choice == "3":
                # 사용자 설정 관리
                print("\n⚙️ 설정:")
                profile = assistant.memory_manager.load_user_settings()
                print("현재 설정:")
                print(f"  표시할 논문수: {profile.display_results_count} 件")

                try:
                    # 표시 논문 수 변경
                    new_display = input(f"\n표시할 논문 수(현재: {profile.display_results_count}): ").strip()
                    if new_display.isdigit() and int(new_display) > 0:
                        profile.display_results_count = int(new_display)

                        # 설정 저장
                        if assistant.memory_manager.save_user_settings(profile):
                            print("✅ 설정이 저장되었습니다")
                        else:
                            print("❌ 설정 저장 실패")
                    elif new_display:
                        print("❌ 유효한 숫자를 입력하세요")

                except KeyboardInterrupt:
                    print("\n설정을 취소했습니다")

            elif choice == "4":
                print("👋 종료합니다")
                break
            else:
                print("❌ 잘못된 선택입니다")

        except KeyboardInterrupt:
            print("\n👋 종료합니다")
            break
        except Exception as e:
            print(f"❌ 오류: {e}")
            continue

# 메인 진입점
if __name__ == "__main__":
    asyncio.run(main())

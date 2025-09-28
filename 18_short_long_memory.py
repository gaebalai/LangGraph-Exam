from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage
from typing import TypedDict, List, Annotated
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
import time
import os

load_dotenv()

# 1단계: 단기저장 시스템(Checkpointer)구현 
# LLM설정
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
)

# 채팅봇의 상태 정의
class ChatState(TypedDict):
    messages: Annotated[List, add_messages]  # 대화 기록 자동 관리

def chat_node(state: ChatState):
    """채팅봇의 응답 생성"""
    messages = state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}

# 단기 기억 시스템 (Checkpointer) 만들기
def create_short_memory_system():
    """단기 기억(Thread/Checkpointer) 시스템"""
    workflow = StateGraph(ChatState)
    workflow.add_node("chat", chat_node)
    workflow.add_edge(START, "chat")
    workflow.add_edge("chat", END)

    # MemorySaver = 단기 저장 시스템
    checkpointer = MemorySaver()
    return workflow.compile(checkpointer=checkpointer)

print("✅ 단기 기억 시스템(Checkpointer) 초기화 완료")

# 2단계: 장기 스토리지 시스템(Store) 구현
from langgraph.store.memory import InMemoryStore

# 장기 기억 시스템 (Store) 작성
store = InMemoryStore()
print("✅ 장기 기억 시스템(Store) 초기화 완료")

# 사용자 프로필 저장 기능
def save_user_profile(user_id: str, name: str, preferences: dict):
    """사용자 프로필을 장기 기억에 저장"""
    profile_data = {
        "name": name,
        "preferences": preferences,
        "created_at": time.time()
    }

    # Store에 영구 저장 (앱을 다시 시작해도 남아 있음)
    namespace = ("users", user_id)  # 사용자별 네임스페이스
    store.put(namespace, "profile", profile_data)
    print(f"💾 {name}님의 전체 프로필을 영구 저장했습니다")

# 사용자 프로필 로딩 기능
def load_user_profile(user_id: str):
    """사용자 프로필을 장기 기억에서 가져오기"""
    namespace = ("users", user_id)
    result = store.get(namespace, "profile")

    if result:
        profile = result.value
        print(f"📖 {profile['name']}님의 전체 프로필 로드 중")
        return profile
    else:
        print("📝 신규 사용자입니다")
        return None

# 3단계: 두 스토리지 시스템의 통합 구현
# 단기 기억과 장기 기억을 통합한 채팅봇
def create_hybrid_memory_system():
    """단기 기억 + 장기 기억의 하이브리드 시스템"""

    def enhanced_chat_node(state: ChatState):
        """장기 기억을 활용한 고급 채팅 기능"""
        messages = state["messages"]

        # 최신 메시지에서 사용자 ID 추정 (간단한 예)
        user_id = "user_demo"

        # 장기 기억에서 사용자 프로필 로드
        profile = load_user_profile(user_id)

        # 프로필 정보를 프롬프트에 포함
        if profile:
            context_message = f"사용자 정보: {profile['name']}님(선호: {profile['preferences']}）"
            enhanced_messages = messages + [HumanMessage(content=context_message)]
        else:
            enhanced_messages = messages

        response = llm.invoke(enhanced_messages)
        return {"messages": [response]}

    workflow = StateGraph(ChatState)
    workflow.add_node("enhanced_chat", enhanced_chat_node)
    workflow.add_edge(START, "enhanced_chat")
    workflow.add_edge("enhanced_chat", END)

    # 단기 기억 시스템 통합
    checkpointer = MemorySaver()
    return workflow.compile(checkpointer=checkpointer)

print("✅ 하이브리드 스토리지 시스템 구축 완료")

# 4단계: 실제 동작 테스트
# 스토리지 시스템의 동작 테스트
def test_memory_systems():
    """단기 기억과 장기 기억의 동작 확인"""
    print("🧪 메모리 시스템 테스트 시작")
    print("=" * 40)

    # 1. 장기 기억에 사용자 프로필을 저장
    save_user_profile("user_demo", "길동님", {
        "level": "초보자",
        "interests": ["AI", "프로그래밍"]
    })

    # 2. 단기 기억 시스템에서 채팅 실행
    short_memory_bot = create_short_memory_system()

    print("\n💬 단기 기억 테스트(같은 스레드에서 연속 대화)")
    thread_config = {"configurable": {"thread_id": "test_session"}}

    # 첫 번째 질문
    result1 = short_memory_bot.invoke(
        {"messages": [HumanMessage(content="내 이름은 AI입니다")]},
        config=thread_config
    )
    print(f"Bot: {result1['messages'][-1].content[:150]}...")

    # 계속 질문 (이전 대화를 기억하거나 테스트)
    result2 = short_memory_bot.invoke(
        {"messages": [HumanMessage(content="내 이름은 무엇이었나요?")]},
        config=thread_config
    )
    print(f"Bot: {result2['messages'][-1].content[:150]}...")

    # 3. 장기 기억 시스템의 독립 테스트
    print("\n🗄️ 장기 기억 테스트(영구 데이터 관리)")

    # 프로필 업데이트 테스트
    save_user_profile("user_demo", "홍길동", {
        "level": "중급자",
        "interests": ["머신러닝", "딥러닝", "자연어처리"]
    })

    # 프로필 로드 확인
    updated_profile = load_user_profile("user_demo")
    print(f"📋 저장된 프로필: {updated_profile['name']} ({updated_profile['preferences']['level']})")
    print(f"📚 관심 분야: {updated_profile['preferences']['interests']}")

    # 4. 하이브리드 시스템에서 고급 채팅
    print("\n🔄 하이브리드 시스템 테스트(장기 기억 활용)")
    hybrid_bot = create_hybrid_memory_system()

    result3 = hybrid_bot.invoke(
        {"messages": [HumanMessage(content="나에게 맞는 학습 방법을 가르쳐")]},
        config={"configurable": {"thread_id": "hybrid_session"}}
    )
    print(f"Enhanced Bot: {result3['messages'][-1].content[:200]}...")

    print("\n✅ 전체 테스트 완료")

if __name__ == "__main__":
    test_memory_systems()

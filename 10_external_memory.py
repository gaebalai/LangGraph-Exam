import os
from dotenv import load_dotenv
from typing_extensions import Literal
from langchain_core.messages import HumanMessage, AIMessage, RemoveMessage, SystemMessage
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
from langchain_google_genai import ChatGoogleGenerativeAI

# 1단계: 기본 라이브러리 가져오기
# 환경변수 로드
load_dotenv()

llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
)

# 2단계: 상태 정의(MessagesState + 요약)
class State(MessagesState):
    summary: str  # 대화 요약 유지

# 3단계: 채팅 기능 (요약을 컨텍스트로 활용)
def chat(state: State):
    """요약을 SystemMessage로 사용하고 역할을 유지하면서 LLM을 호출합니다"""
    messages = []

    # 요약이 있으면 SystemMessage로 추가
    if state.get("summary"):
        messages.append(SystemMessage(
            content=f"Summary of conversation earlier: {state['summary']}"
        ))

    # 기존 메시지 기록을 그대로 추가
    messages += state["messages"]

    response = llm.invoke(messages)
    return {"messages": [AIMessage(content=response.content)]}

# 4단계: 요약 기능(이전 메시지 삭제 및 경량화)
def summarize_conversation(state: State):
    """대화를 요약하여 이전 메시지 삭제"""
    # 기존 요약이 있는지 확인
    existing_summary = state.get("summary", "")

    # 대화 내역을 문자열 형식으로 구성
    conversation = "\n".join([
        f"{'사용자' if m.type == 'human' else 'AI'}: {m.content}"
        for m in state["messages"]
    ])

    if existing_summary:
        # 요약 확장
        prompt = (
            f"기존 요약: {existing_summary}\n\n"
            f"새 대화:\n{conversation}\n\n"
            "위의 기존 요약을 새 대화 내용으로 업데이트하여 간결한 요약을 만드세요."
        )
    else:
        # 새 요약 만들기
        prompt = (
            f"다음 대화를 간결하게 요약하세요:\n\n{conversation}\n\n"
            "중요한 고유 명사, 숫자, 결정 사항을 유지하고 주요 주제와 결론을 요약하십시오."
        )

    # 프롬프트를 HumanMessage로 보내기
    messages = [HumanMessage(content=prompt)]
    summary_response = llm.invoke(messages)
    new_summary = summary_response.content

    # 이전 메시지 삭제(최신 2건만 남기기)
    messages_to_delete = [
        RemoveMessage(id=m.id) for m in state["messages"][:-2]
    ]

    return {
        "summary": new_summary,
        "messages": messages_to_delete  # RemoveMessage에서 이전 메시지 삭제
    }

# 5단계: 조건분기(요약실행결정)
def should_summarize(state: State) -> Literal["summarize", END]:
    """메시지 수가 많으면 요약 실행"""
    return "summarize" if len(state["messages"]) > 6 else END

# 6단계: 외부 DB 지속성 그래프 구축
def create_memory_graph():
    """요약 메모리 + 외부 DB 지속성 그래프"""
    workflow = StateGraph(State)

    # 노드 추가
    workflow.add_node("chat", chat)
    workflow.add_node("summarize", summarize_conversation)

    # 엣지 설정
    workflow.add_edge(START, "chat")
    workflow.add_conditional_edges(
        "chat",
        should_summarize,
        {"summarize": "summarize", END: END}
    )
    workflow.add_edge("summarize", END)

    # SQLite체크포인터로 영속화
    conn = sqlite3.connect("research_memory.db", check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return workflow.compile(checkpointer=checkpointer)

# 7단계: 완전 데모 실행
def demo_memory_summarization():
    """요약 메모리 + 외부 DB 지속성의 완전한 데모"""
    # 첫 번째 실행을 위해 DB 재설정 (선택 사항)
    import os
    import time
    if os.path.exists("research_memory.db"):
        print("🗑️ 기존 DB를 클리어하여 첫 실행 상태로 만듭니다")
        os.remove("research_memory.db")
        time.sleep(0.1)  # DB 파일 삭제 후 짧은 대기

    app = create_memory_graph()
    thread_id = "research_session_1"
    config = {"configurable": {"thread_id": thread_id}}

    # 많은 질문으로 요약 기능을 발동시킨다
    questions = [
        "LangGraph의 기본 개념을 알려줘",
        "StateGraph를 사용하는 방법은?",
        "메시지 관리는 어떻게 합니까?",
        "지속화 메커니즘은?",
        "체크포인터란?",
        "요약 기능의 이점은?",
        "구현상의 주의점은?",
        "이전의 내용을 근거로, 실제 도입 방법을 가르쳐"  # 4번째로 요약 발동
    ]

    print("📚 Memory Summarization Demo")
    print("=" * 50)

    for i, question in enumerate(questions, 1):
        print(f"\n--- 질문 {i} ---")
        print(f"👤 사용자: {question}")

        # 그래프 실행
        result = app.invoke(
            {"messages": [HumanMessage(content=question)]},
            config
        )

        # 실행 후의 현재 상태를 취득(invoke의 반환값은 차분이므로)
        cur_state = app.get_state(config).values
        msg_count = len(cur_state.get("messages", []))
        has_summary = "있음" if cur_state.get("summary") else "없음"
        print(f"📊 현재 메시지수: {msg_count}")
        print(f"📝 요약: {has_summary}")

        if cur_state.get("summary"):
            print(f"💡 요약: {cur_state['summary'][:50]}...")

def demo_persistence_restoration():
    """지속화 및 복원 기능 데모"""
    print("\n" + "=" * 50)
    print("🔄 영속화·복원 데모")
    print("=" * 50)

    # 새 앱 인스턴스(재부팅 시뮬레이션)
    app = create_memory_graph()
    thread_id = "research_session_1"
    config = {"configurable": {"thread_id": thread_id}}

    # 기존 상태 복원 확인
    try:
        state = app.get_state(config)
        if state.values.get("summary"):
            print("✅ 지속성 상태 복원 성공")
            print(f"📝 복원된 요약: {state.values['summary'][:80]}...")
            print(f"📊 복원된 메시지 수: {len(state.values.get('messages', []))}")
        else:
            print("ℹ️  지속된 상태를 찾을 수 없습니다(첫 번째 실행의 경우)")
    except Exception as e:
        print(f"⚠️  상태 복원 오류: {e}")

if __name__ == "__main__":
    demo_memory_summarization()
    demo_persistence_restoration()  # 지속성 확인 추가




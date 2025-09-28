from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os
import uuid

# 1단계 기본 환경 및 에이전트 구축
load_dotenv()

# LLM설정
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
)

@tool
def search_papers(query: str) -> str:
    """논문 데이터베이스 검색"""
    return f"검색 결과: '{query}'에 관한 논문 5건을 발견했습니다"

@tool
def analyze_content(content: str) -> str:
    """논문 내용 분석"""
    return f"분석 완료: '{content}'에서 세 가지 중요한 추세를 확인했습니다."

def create_agent_with_tools():
    """도구 통합 에이전트 만들기"""
    tools = [search_papers, analyze_content]
    llm_with_tools = llm.bind_tools(tools)
    tool_node = ToolNode(tools)

    def agent_node(state: MessagesState):
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)

    builder.add_edge(START, "agent")
    # tools_condition: LLM의 최신 출력이 도구 호출이라면 'tools', 그렇지 않으면 END를 반환하는 판정 함수
    builder.add_conditional_edges("agent", tools_condition,
                                 {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)

# 2단계: 시간 여행 기본 기능
# 기본 시간 여행 기능 그룹
def _pick_checkpoint(history, target_step: int):
    """기록에서 지정된 단계의 체크포인트를 안전하게 선택"""
    # target_step: 1=최신, 2=최신 1개 전, ...
    if not 1 <= target_step <= len(history):
        raise ValueError(f"단계{target_step}이 존재하지 않습니다(이력: {len(history)})")
    return history[target_step - 1]

def replay_from_checkpoint(graph, config, target_step):
    """Replay: 과거 checkpoint에서 동일한 결과를 재현"""
    history = list(graph.get_state_history(config))

    try:
        target_checkpoint = _pick_checkpoint(history, target_step)
    except ValueError as e:
        print(f"❌ {e}")
        return None

    print(f"🔄 Replay: 단계 {target_step}에서 재생")

    # 과거 checkpoint에서 재실행
    replay_result = None
    for chunk in graph.stream(None, target_checkpoint.config, stream_mode="values"):
        replay_result = chunk

    print("✅ Replay 완료")
    return replay_result

def fork_from_checkpoint(graph, config, target_step, new_message):
    """Fork: 과거로 돌아가서 입력을 변경하여 새 실행 경로 만들기"""
    history = list(graph.get_state_history(config))

    try:
        target_checkpoint = _pick_checkpoint(history, target_step)
    except ValueError as e:
        print(f"❌ {e}")
        return None

    print(f"🌿 Fork: 단계{target_step}에서 분기- {new_message}")

    # 덮어 쓰기로 분기 (동일한 ID를 사용하여 과거 메시지 대체)
    messages = target_checkpoint.values.get("messages", [])
    first_human = next((m for m in messages if getattr(m, "type", "") == "human"), None)

    if first_human:
        # 덮어 쓰기 패턴 : "만약 다른 질문이라면"
        new_config = graph.update_state(
            target_checkpoint.config,
            {"messages": [HumanMessage(new_message, id=first_human.id)]}
        )
    else:
        # 추가 패턴 : "대화 추가"
        new_config = graph.update_state(
            target_checkpoint.config,
            {"messages": [HumanMessage(new_message)]}
        )

    # 새 실행 경로 실행
    fork_result = None
    for chunk in graph.stream(None, new_config, stream_mode="values"):
        fork_result = chunk

    print("✅ Fork 완료")
    return fork_result

# 3단계: 통합 시간 여행 데모
def time_travel_demo():
    """시간 여행 기능 실습 데모"""
    print("⏰ 시간 여행 실습 데모")
    print("=" * 50)

    graph = create_agent_with_tools()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    # 1. 첫 번째 실행
    print("\n1️⃣ 첫 번째 실행")
    result = graph.invoke(
        {"messages": [HumanMessage("AI에 대한 논문 검색")]}, config
    )

    # 2. 역사 확인
    print("\n2️⃣ 이력 확인")
    history = list(graph.get_state_history(config))
    print(f"💾 저장된 기록: {len(history)}점")

    for i, checkpoint in enumerate(history):
        messages = checkpoint.values.get("messages", [])
        print(f"  [{i+1}] 메시지 수: {len(messages)}")

    # 3. Replay (재생)
    print("\n3️⃣ Replay - 과거 결과를 재현")
    replay_result = replay_from_checkpoint(graph, config, 2)

    # 4. Fork (분기) - 덮어 쓰기 및 추가 세부 사항 데모
    print("\n4️⃣ Fork - 덮어쓰기 및 추가에 대한 자세한 데모")

    # 과거 상태 얻기
    to_fork = history[-2] if len(history) >= 2 else history[0]

    # 4-1. 덮어쓰기 패턴
    print("\n📝 4-1. 덮어쓰기 패턴(메시지 ID 지정)")
    original_message = to_fork.values["messages"][0] if to_fork.values.get("messages") else None
    if original_message:
        updated_message = HumanMessage(
            content="머신러닝(기계학습)의 최신 논문을 검색해 주세요",
            id=original_message.id
        )
        overwrite_config = graph.update_state(to_fork.config, {"messages": [updated_message]})
        print(f"덮어쓰기: \"{updated_message.content}\"")

        for chunk in graph.stream(None, overwrite_config, stream_mode="values"):
            overwrite_result = chunk
        print("✅ 덮어쓰기 패턴 완료")

    # 4-2. 추가 패턴
    print("\n📝 4-2. 추가 패턴(새 ID)")
    append_message = HumanMessage("추가 질문: 데이터 과학 분야의 논문도 검색하십시오")
    append_config = graph.update_state(to_fork.config, {"messages": [append_message]})
    print(f"추가: \"{append_message.content}\"")

    for chunk in graph.stream(None, append_config, stream_mode="values"):
        append_result = chunk
    print("✅ 추가 패턴 완료")

    return result, replay_result, overwrite_result if 'overwrite_result' in locals() else None

# 4단계: 실행
if __name__ == "__main__":
    print("⏰ LangGraph 시간 여행 기술")
    print("=" * 60)

    # 통합 시간 여행 데모
    time_travel_demo()

    print("\n✅ 시간 여행 기술 습득 완료!")
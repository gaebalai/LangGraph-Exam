from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import MemorySaver  # 永続化用
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os
import uuid

# 1단계: 기본 설정 및 도구 정의
load_dotenv()

# LLM설정
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
)

@tool
def search_papers(query: str) -> str:
    """연구 논문 검색(데모용: 실제 API 호출 없음)"""
    return f"'{query}'에 관한 논문을 3건 발견했습니다"

@tool
def analyze_data(data: str) -> str:
    """데이터 분석(데모용: 실제 분석 처리 없음)"""
    return f"'{data}'의 분석 결과: 중요한 패턴 발견"

# 2단계: 에이전트 및 도구 정의 
def create_agent():
    llm_with_tools = llm.bind_tools([search_papers, analyze_data])

    def agent(state: MessagesState):
        # 도구 사용을 강제하는 프롬프트
        system_prompt = (
            "논문 검색 쿼리가 오면 search_papers 도구를 사용하십시오."
            "데이터 분석 요청이 있으면 analyze_data 도구를 사용하세요."
            "반드시 도구를 사용하여 답변하십시오. 직접 답변은 금지입니다."
        )
        messages = [SystemMessage(content=system_prompt)] + state["messages"]
        return {"messages": [llm_with_tools.invoke(messages)]}

    def should_continue(state: MessagesState):
        last_message = state["messages"][-1]
        tool_calls = getattr(last_message, "tool_calls", [])
        return "tools" if tool_calls else END

    return agent, should_continue

# 3단계: interrupt_before 구현
def create_breakpoint_graph():
    agent, should_continue = create_agent()

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode([search_papers, analyze_data]))

    builder.add_edge(START, "agent")
    # keys: should_continue가 반환하는 값("tools" 또는 END)
    # values: 실제로 전환할 노드명（"tools" or END）
    builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")

    # interrupt_before에서 도구를 실행하기 전에 중지
    return builder.compile(
        checkpointer=MemorySaver(),
        interrupt_before=["tools"]  # 도구 실행 전 중단
    )

# 4단계: 승인 워크플로 구현
def run_approval_workflow():
    graph = create_breakpoint_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    # 초기 요청
    query = "머신러닝(기계학습)의 최신 논문을 검색하십시오"
    state = {"messages": [HumanMessage(content=query)]}

    print(f"요청: {query}")

    # 중단점까지 실행
    for event in graph.stream(state, config, stream_mode="values"):
        last_message = event["messages"][-1]
        if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
            print("\n중단점: 도구 실행 승인 필요")

            # 현재 상태 표시
            current_state = graph.get_state(config)
            print(f"현재 상태:")
            print(f"  메시지 수: {len(current_state.values['messages'])}")
            print(f"  다음 노드:: {current_state.next}")
            print(f"  작업 수: {len(current_state.tasks)}")

            for tool_call in last_message.tool_calls:
                print(f"\실행 예정: {tool_call['name']}")
                print(f"인수: {tool_call.get('args', {})}")

            # 승인 확인 (실제 입력)
            approval = input("\n승인하시겠습니까? (yes/no): ")
            if approval.lower() == "yes":
                print("도구 실행 중...")
                # 처리 계속
                for cont_event in graph.stream(None, config, stream_mode="values"):
                    final_message = cont_event["messages"][-1]
                    # 마지막에 나타나는 AIMessage를 최종 결과로 간주
                    if final_message.__class__.__name__.lower().startswith("ai") and final_message.content:
                        print(f"결과: {final_message.content}")
                        break
            else:
                print("처리 중지")
            break

# 5단계: 상태편집 기능
def demo_state_editing():
    graph = create_breakpoint_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    state = {"messages": [HumanMessage("데이터 분석")]}

    # 중단점까지 실행
    for event in graph.stream(state, config, stream_mode="values"):
        last_message = event["messages"][-1]
        if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
            print("상태 편집 중단점")

            # 현재 상태 표시
            current_state = graph.get_state(config)
            print(f"메시지 수: {len(current_state.values['messages'])}")

            # 새 메시지 추가
            new_message = HumanMessage("매출 데이터 분석")
            graph.update_state(config, {"messages": [new_message]}, as_node="agent")
            print("메시지 업데이트")

            # 처리 계속
            for cont_event in graph.stream(None, config, stream_mode="values"):
                result_message = cont_event["messages"][-1]
                if result_message.content:
                    print(f"편집 후 결과: {result_message.content}")
                    break
            break

# 6단계: interrupt_after 데모
def demo_interrupt_after():
    """interrupt_after 데모 - 도구 실행 후 자동 중지"""
    # interrupt_after 데모용 그래프 재구성
    agent, should_continue = create_agent()
    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode([search_papers, analyze_data]))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")

    graph = builder.compile(
        checkpointer=MemorySaver(),
        interrupt_after=["tools"]  # ← 도구 실행 "뒤"에서 중지
    )

    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    state = {"messages": [HumanMessage("머신러닝(기계학습)의 최신 논문 검색")]}

    print("\ninterrupt_after 데모")
    print("도구 실행 후 자동 정지")

    # 도구 실행까지 진행
    for event in graph.stream(state, config, stream_mode="values"):
        pass

    current_state = graph.get_state(config)

    if current_state.next:
        print("도구 실행 후 중단되었습니다")

        # 실행 결과 확인
        tool_messages = [msg for msg in current_state.values["messages"]
                        if hasattr(msg, 'name') and msg.name]
        if tool_messages:
            latest_result = tool_messages[-1]
            print(f"실행 결과: {latest_result.content}")

        # 인간 개입 : 결과를 확인하고 계속 판단
        approval = input("이 결과에서 처리를 계속하시겠습니까? (yes/no): ")
        if approval.lower() == "yes":
            print("처리를 계속합니다...")
            for event in graph.stream(None, config, stream_mode="values"):
                final_message = event["messages"][-1]
                if final_message.__class__.__name__.lower().startswith("ai") and final_message.content:
                    print(f"최종 결과: {final_message.content}")
                    break
        else:
            print("처리를 중지했습니다")
    else:
        print("중단되지 않았습니다")

# 7단계: 통합 데모
if __name__ == "__main__":
    print("LangGraph 브레이크포인트 기술 데모")
    print("=" * 50)

    # 기본 승인 워크플로
    run_approval_workflow()

    # 상태 편집 데모
    demo_state_editing()

    # interrupt_after 데모
    demo_interrupt_after()

    print("\n중단점 기술 습득 완료")




from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt
from typing import TypedDict
import uuid

# 1단계: 기본 설정 및 인터럽트 가져오기
class State(TypedDict):
    input: str

def receive_input(state: State) -> State:
    """입력수신"""
    return state

# 2단계: 조건부 인터럽트를 구현하는 검증 노드
def validate_input(state: State) -> State:
    """동적 조건에 의한 중단 제어"""
    text = state["input"]

    # 조건: 문자 수가 5자를 초과하면 중단
    if len(text) > 5:
        interrupt(f"입력이 너무 깁니다: {text}")

    return state
    
# 3단계: 처리 실행 노드
def process_data(state: State) -> State:
    """최종 처리 실행"""
    text = state["input"]
    result = f"처리 완료: {text.upper()}"
    return {"input": result}

# 4단계: 그래프 작성
def create_dynamic_graph():
    """동적 인터럽트 기능을 가진 그래프 구축"""
    builder = StateGraph(State)

    builder.add_node("receive_input", receive_input)
    builder.add_node("validate_input", validate_input)
    builder.add_node("process_data", process_data)

    builder.add_edge(START, "receive_input")
    builder.add_edge("receive_input", "validate_input")
    builder.add_edge("validate_input", "process_data")
    builder.add_edge("process_data", END)

    # checkpointer필수(중단 기능에 필요)
    memory = MemorySaver()
    return builder.compile(checkpointer=memory)

# 5단계: 실행 및 Human-in-the-Loop
def run_dynamic_interrupt_demo():
    """동적 중단점 데모 실행"""
    graph = create_dynamic_graph()

    test_cases = [
        "OK",
        "긴 입력 문자열"
    ]

    for test_input in test_cases:
        print(f"\n🔍 테스트: {test_input}")

        thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}

        # 중단 처리 루프
        current_input = test_input
        while True:
            if current_input is not None:
                # 첫 실행
                events = list(graph.stream({"input": current_input}, config=config, stream_mode="values"))
            else:
                # 계속 실행 (새 입력이 아닌 중간부터 재개 신호)
                events = list(graph.stream(None, config=config, stream_mode="values"))

            # 보다 안정적인 중단 감지 방법
            state = graph.get_state(config)

            # 중단이 발생했는지 확인
            if state.tasks and len(state.tasks) > 0:
                # 중단 정보 얻기
                task = state.tasks[0]
                if hasattr(task, 'interrupts') and task.interrupts:
                    interrupt_info = task.interrupts[0]
                    print(f"⏸️ 중단 발생: {interrupt_info.value}")
                    print(f"📍 정지 위치: {state.next}")

                    fixed_input = input("수정 후 값 입력: ").strip()
                    graph.update_state(config, {"input": fixed_input})
                    current_input = None  # 다음 번에는 계속 실행
                else:
                    print(f"✅ 정상 완료: {state.values}")
                    break
            else:
                print(f"✅ 정상 완료: {state.values}")
                break

# 6단계: 통합 실행
if __name__ == "__main__":
    print("🎯 LangGraph 동적 중단점 기술 데모")
    print("=" * 50)

    run_dynamic_interrupt_demo()

    print("\n✅ 동적 중단점 습득 완료!")
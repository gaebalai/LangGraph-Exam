from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict

# 1단계: 서브그래프 기본구현
# 메인 그래프에서 사용하는 상태 (전체를 관리하는 역할)
class MainState(TypedDict):
    input_text: str
    processed: str      # 서브 그래프가 작성하는 데이터
    final_result: str

# 서브그래프에서 사용하는 상태 (부품 내에서 사용하는 전용 상태)
class SubState(TypedDict):
    input_text: str      # 메인과 같은 이름 → 데이터가 자동으로 전달됨
    processed: str       # 하위 그래프 내에서만 사용

# 서브그래프 출력의 상태 정의
class SubOut(TypedDict):
    processed: str  # 메인 그래프에 반환하는 데이터만

def text_processor(state: SubState) -> dict:
    """문자열을 처리하는 서브 그래프의 핵이 되는 처리"""
    # 메인 그래프에서 받은 데이터 가져오기
    text = state["input_text"]
    # 대문자 변환 처리 실행
    processed = f"처리됨: {text.upper()}"
    # 서브 그래프 결과로 반환
    return {"processed": processed}

# 2단계: 서브그래프 구축 시스템
# 서브 그래프를 작성 (부품으로 재사용할 수 있는 형태로 한다)
def create_text_subgraph():
    """문자열 처리를 위한 하위 그래프 만들기"""
    # 1단계: 서브그래프 프레임워크 생성(출력 제한)
    sub_builder = StateGraph(SubState, output_schema=SubOut)

    # 2단계: 처리 노드 추가
    sub_builder.add_node("processor", text_processor)

    # 3단계: 처리 흐름 정의
    sub_builder.add_edge(START, "processor")    # 시작 → 처리
    sub_builder.add_edge("processor", END)      # 처리 → 종료

    # 4단계: 실행 가능한 형태로 변환하고 반환
    return sub_builder.compile()

# 3단계: 메인 그래프와 서브그래프 통합
# 메인 그래프의 노드 정의
def prepare_input(state: MainState) -> dict:
    """처리할 데이터를 준비하는 첫 번째 단계"""
    text = state.get("input_text") or "hello world"
    return {"input_text": text}

def finalize_output(state: MainState) -> dict:
    """서브그래프의 처리 결과를 함께 완성하는 마지막 단계"""
    # 서브 그래프가 작성한 「processed」가 자동으로 이용 가능하게 되어 있다
    return {"final_result": f"완성: {state.get('processed', '처리 없음')}"}

# 메인 그래프 구축 (서브 그래프를 부품으로 포함)
def create_main_graph():
    """하위 그래프를 사용하여 전체 시스템 구축"""
    # 우선, 사용하는 파트(서브 그래프)를 작성
    text_subgraph = create_text_subgraph()

    # 메인 그래프 프레임 워크 만들기
    main_builder = StateGraph(MainState)

    # 각 노드 추가
    main_builder.add_node("prepare", prepare_input)     # 준비 노드
    main_builder.add_node("process", text_subgraph)     # 서브 그래프를 보통의 노드로서 추가!
    main_builder.add_node("finalize", finalize_output)  # 완료 노드

    # 처리 흐름 정의
    main_builder.add_edge(START, "prepare")     # 시작 → 준비
    main_builder.add_edge("prepare", "process")  # 준비 → 서브그래프 처리
    main_builder.add_edge("process", "finalize") # 서브그래프 처리 → 완료
    main_builder.add_edge("finalize", END)       # 완료 → 종료

    return main_builder.compile()

# 4단계: 서로 다른 상태 이름을 가진 협력 시스템
# 다른 상태 이름을 사용하는 서브 그래프
class SpecialState(TypedDict):
    special_input: str      # 메인과 다른 이름
    special_output: str

def special_processor(state: SpecialState) -> dict:
    """특수 처리를 수행하는 서브 그래프"""
    return {"special_output": f"특수 처리: {state['special_input']}"}

def create_special_subgraph():
    """상태 이름이 다른 하위 그래프 만들기"""
    builder = StateGraph(SpecialState)
    builder.add_node("process", special_processor)
    builder.add_edge(START, "process")
    builder.add_edge("process", END)
    return builder.compile()

def bridge_node(state: MainState) -> dict:
    """변환 노드 - 상태 이름이 다른 서브 그래프와의 교차 역할"""
    special_subgraph = create_special_subgraph()

    # 메인 상태 이름 → 서브 그래프 상태 이름으로 변환
    special_result = special_subgraph.invoke({
        "special_input": state["input_text"],  # input_text → special_input
        "special_output": ""  # 초기화
    })

    # 서브 그래프 결과 → 메인 상태 이름으로 변환
    return {"final_result": special_result["special_output"]}  # special_output → final_result

# 5단계 통합 서브그래프 데모
def subgraph_demo():
    """하위 그래프의 각 패턴을 실행하는 데모"""
    print("🧩 LangGraph 서브그래프 기술 데모")
    print("=" * 50)

    # 1. 기본 서브 그래프 (동일한 상태 이름)
    print("\n1️⃣ 기본 서브 그래프(자동 데이터 전달)")
    main_graph = create_main_graph()
    result1 = main_graph.invoke({
        "input_text": "",
        "processed": "",
        "final_result": ""
    })
    print("결과:", result1["final_result"])
    print("처리 데이터:", result1["processed"])

    # 2. 응용 서브 그래프 (다른 상태 이름)
    print("\n2️⃣ 응용 서브그래프(변환 노드 사용)")

    # 변환 노드를 사용하여 그래프 만들기
    bridge_graph = StateGraph(MainState)
    bridge_graph.add_node("prepare", prepare_input)
    bridge_graph.add_node("bridge", bridge_node)  # 변환 노드
    bridge_graph.add_edge(START, "prepare")
    bridge_graph.add_edge("prepare", "bridge")
    bridge_graph.add_edge("bridge", END)

    bridge_compiled = bridge_graph.compile()
    result2 = bridge_compiled.invoke({
        "input_text": "",
        "processed": "",
        "final_result": ""
    })
    print("결과:", result2["final_result"])

    print("\n✅ 서브그래프 기술 습득 완료!")
    return result1, result2

if __name__ == "__main__":
    subgraph_demo()
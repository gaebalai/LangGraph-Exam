from typing_extensions import TypedDict
from typing import List
from langgraph.graph import StateGraph, START, END

# 1단계: 기본 설정 및 Private State 패턴 
# 공개상태 (외부에 표시되는 정보)
class OverallState(TypedDict):
    foo: int

# 사용자상태 (중간처리만 사용, 외부 비공개)
class PrivateState(TypedDict):
    baz: int

def node_1(state: OverallState) -> PrivateState:
    print("---Node 1: 공개→사용자---")
    return {"baz": state['foo'] + 1}

def node_2(state: PrivateState) -> OverallState:
    print("---Node 2: 사용자→공개---")
    return {"foo": state['baz'] + 1}

# Private State 그래프 구축
builder = StateGraph(OverallState)
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)
builder.add_edge(START, "node_1")
builder.add_edge("node_1", "node_2")
builder.add_edge("node_2", END)

graph = builder.compile()
result = graph.invoke({"foo": 1})
print("Private State 결과:", result)  # {'foo': 3} - baz 는 비공개

# 2단계: Input/Output Schema 패턴
# 입력스키마 (외부로부터 받는 데이터)
class InputState(TypedDict):
    question: str

# 출력스키마 (외부로 리턴되는 데이터)
class OutputState(TypedDict):
    answer: str

# 내부 처리 스키마 (모든 데이터 관리)
class InternalState(TypedDict):
    question: str
    answer: str
    notes: str

def thinking_node(state: InputState):
    print("---사고노드: 입력→내부---")
    return {"answer": "bye", "notes": "... his name is Lance"}

def answer_node(state: InternalState) -> OutputState:
    print("---응답노드: 내부→출력---")
    return {"answer": "bye Lance"}

# Input/Output Schema 지정
graph = StateGraph(InternalState, input_schema=InputState, output_schema=OutputState)
graph.add_node("thinking_node", thinking_node)
graph.add_node("answer_node", answer_node)
graph.add_edge(START, "thinking_node")
graph.add_edge("thinking_node", "answer_node")
graph.add_edge("answer_node", END)

graph = graph.compile()
result = graph.invoke({"question": "hi"})
print("Input/Output Schema 결과:", result)  # {'answer': 'bye Lance'}

# 3단계: 2패턴 통합 동작 확인
def demo_multiple_schemas():
    """Multiple Schemas 통합데모"""
    print("=== 패턴1: Private State ===")

    # Private State 패턴실행
    builder = StateGraph(OverallState)
    builder.add_node("node_1", node_1)
    builder.add_node("node_2", node_2)
    builder.add_edge(START, "node_1")
    builder.add_edge("node_1", "node_2")
    builder.add_edge("node_2", END)

    graph = builder.compile()
    result = graph.invoke({"foo": 1})
    print(f"결과: {result}")  # baz 필드가 자동 제외

    print("\n=== 패턴2: Input/Output Schema ===")

    # Input/Output Schema 패턴실행
    graph2 = StateGraph(InternalState, input_schema=InputState, output_schema=OutputState)
    graph2.add_node("thinking_node", thinking_node)
    graph2.add_node("answer_node", answer_node)
    graph2.add_edge(START, "thinking_node")
    graph2.add_edge("thinking_node", "answer_node")
    graph2.add_edge("answer_node", END)

    graph2 = graph2.compile()
    result2 = graph2.invoke({"question": "hi"})
    print(f"결과: {result2}")  # question, notes 필드가 자동제외

if __name__ == "__main__":
    demo_multiple_schemas()

from typing import List, Sequence, TypedDict
try:
    from typing import Annotated  # Py>=3.9
except ImportError:
    from typing_extensions import Annotated  # Py3.8 호환 

from operator import add
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage, RemoveMessage

# 1단계 기본설정 및 충돌 오류 경험 
# Reducer 없음 상태 정의
class UnsafeState(TypedDict):
    query: str
    results: List[str]  # Annotated 없음 = Reducer 없음

def create_unsafe_graph():
    def ml(_: UnsafeState):
        return {"results": ["ML결과"]}  # 같은 키에 값을 설정

    def nlp(_: UnsafeState):
        return {"results": ["NLP결과"]}  # 같은 키에 값을 설정

    g = StateGraph(UnsafeState)
    g.add_node("ml", ml)
    g.add_node("nlp", nlp)

    # 병렬실행: 2개 노드가 동시에 results를 업데이트함
    g.add_edge(START, "ml")
    g.add_edge(START, "nlp")
    g.add_edge("ml", END)
    g.add_edge("nlp", END)
    return g.compile()

# 경쟁오류 경험
try:
    create_unsafe_graph().invoke({"query": "test", "results": []})
except Exception as e:
    print("💥 충돌오류발생:", type(e).__name__)

# 2단계: operator.add로 충돌 해결
# Reducer 구성된 상태 정의 
class SimpleState(TypedDict):
    results: Annotated[List[str], add]  # operator.add에 자동조인

def create_add_graph():
    def ml(_: SimpleState):
        return {"results": ["ML결과"]}

    def nlp(_: SimpleState):
        return {"results": ["NLP결과"]}

    g = StateGraph(SimpleState)
    g.add_node("ml", ml)
    g.add_node("nlp", nlp)

    # 같은 병렬구조이지만, 이번에는 안전
    g.add_edge(START, "ml")
    g.add_edge(START, "nlp")
    g.add_edge("ml", END)
    g.add_edge("nlp", END)
    return g.compile()

# 실행: 충돌이 자동 해결 
res = create_add_graph().invoke({"results": []})
print("✅ 결합결과:", res["results"])  # ['ML결과', 'NLP결과']

# 3단계: 사용자지정 Reducer 구현
def reduce_list(left: List[str] | None, right: List[str] | None) -> List[str]:
    """None을 안전하게 처리하는 사용자지정 Reducer"""
    left = left or []  # None → 빈 목록
    right = right or []  # None → 빈 목록
    return left + right

class SafeState(TypedDict):
    results: Annotated[List[str], reduce_list]  # 사용자정의 Reducer

def test_custom_reducer():
    result1 = reduce_list(None, ["테스트"])  # → ["테스트"]
    result2 = reduce_list(["A"], None)       # → ["A"]
    result3 = reduce_list(["A"], ["B"])      # → ["A", "B"]
    print("사용자정의 Reducer 동작확인:", result3)

test_custom_reducer()

def create_safe_graph():
    g = StateGraph(SafeState)
    g.add_node("n", lambda _: {"results": ["X"]})
    g.add_edge(START, "n")
    g.add_edge("n", END)
    return g.compile()

print("🧩 None 안전결과:", create_safe_graph().invoke({"results": None})["results"])

# 4단계: add_messages로 대화 기록 관리
# 메시지 전용 Reducer
class ChatState(TypedDict):
    messages: Annotated[Sequence[AnyMessage], add_messages]

def create_chat_graph():
    def user(_: ChatState):
        return {"messages": [HumanMessage(content="State Reducers란 무엇입니까?")]}

    def bot(state: ChatState):
        last = state["messages"][-1].content
        return {"messages": [AIMessage(content=f"'{last}'→ 충돌을 합체규칙으로 해결하는 메커니즘입니다.")]}

    g = StateGraph(ChatState)
    g.add_node("user", user)
    g.add_node("bot", bot)                                                                                           

    # 순차적 실행으로 메시지 축적 
    g.add_edge(START, "user")
    g.add_edge("user", "bot")
    g.add_edge("bot", END)
    return g.compile()

# 실행: 대화이력 자동축적
chat = create_chat_graph().invoke({"messages": []})
print("💬 메시지수:", len(chat["messages"]))  # 2

# 5단계 통합동작확인
if __name__ == "__main__":
    print("🧪 State Reducers 데모")

    # 競合エラー体験
    print("\n[경쟁 에러 체험]")
    try:
        create_unsafe_graph().invoke({"query": "test", "results": []})
    except Exception as e:
        print("💥 오류발생:", type(e).__name__)

    # 기본 Reducer동작
    print("\n[기본Reducer]")
    res = create_add_graph().invoke({"results": []})
    print("✅ 결합결과:", res["results"])

    # 메시지Reducer동작
    print("\n[기본Reducer]")
    chat = create_chat_graph().invoke({"messages": []})
    print("💬 메시지수:", len(chat["messages"]))

    # add_messages 고급기능 데모
    print("\n[add_messages고급기능]")
    # 동일한 ID 덮어쓰기
    msgs = [AIMessage("hi", id="bot_1")]
    msgs = add_messages(msgs, [AIMessage("수정후", id="bot_1")])
    print("✏️ 덮어쓰기결과:", [m.content for m in msgs])

    # ID지정삭제
    msgs = add_messages(msgs, [RemoveMessage(id="bot_1")])
    print("🗑 삭제 후:", len(msgs))
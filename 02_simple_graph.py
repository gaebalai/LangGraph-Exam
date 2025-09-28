import arxiv
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

# State정의 
class State(TypedDict):
    keyword: str
    result: str

# 논문 가져오기 노드
def get_paper(state: State) -> State:
    query = state["keyword"]
    client = arxiv.Client()
    search = arxiv.Search(query=query, max_results=1)
    papers = list(client.results(search))

    if papers:
        p = papers[0]
        state["result"] = f"제목: {p.title}\nURL: {p.entry_id}"
    else:
        state["result"] = "논문이 없습니다"
    return state

# 그래프 구축
builder = StateGraph(State)
builder.add_node("get_paper", get_paper)
builder.add_edge(START, "get_paper")
builder.add_edge("get_paper", END)
graph = builder.compile()

# 실행
if __name__ == "__main__":
    result = graph.invoke({"keyword": "LangGraph", "result": ""})
    print(result["result"])
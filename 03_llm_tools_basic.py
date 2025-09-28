from langgraph.graph import StateGraph, START, END, MessagesState
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
import arxiv
import os

# 1단계: arXiv 검색 도구 정의
@tool
def search_arxiv(keyword: str) -> dict:
    """arXiv에서 논문을 검색하여 자세한 정보를 리턴함"""
    client = arxiv.Client()
    search = arxiv.Search(query=keyword, max_results=1)
    papers = list(client.results(search))

    if not papers:
        return {"error": "논문을 찾을 수 없습니다"}

    p = papers[0]
    authors = [a.name for a in getattr(p, "authors", [])]
    published_date = getattr(p, "published", None)
    year = published_date.year if published_date else None

    return {
        "title": p.title,
        "authors": authors[:3] if len(authors) > 3 else authors,
        "year": year,
        "abstract": p.summary[:200] + "..." if len(p.summary) > 200 else p.summary,
        "url": p.entry_id,
        "pdf_url": getattr(p, "pdf_url", None)
    }

# 2단계: LLM과 도구결합
# LLM 및 환경설정
load_dotenv()
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
)

# 도구 결합
tools = [search_arxiv]
llm_with_tools = llm.bind_tools(tools)

# 3단계: StateGraph 워크플로우 구축
def llm_node(state: MessagesState):
    """LLM은 사용자의 메시지를 분석하고 필요한 경우 도구를 사용합니다"""
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# 도구 노드 설정
tool_node = ToolNode(tools)

# StateGraph 워크플로우 구축
builder = StateGraph(MessagesState)
builder.add_node("llm", llm_node)
builder.add_node("tools", tool_node)

# 4단계: 자동판정 흐름 
# 흐름설계
builder.add_edge(START, "llm")
builder.add_conditional_edges("llm", tools_condition)  # 자동판정
builder.add_edge("tools", "llm")  # 도구 실행 후, LLM으로 돌아가기

# 챗봇 완성
chatbot = builder.compile()

# 5단계: 동작 테스트 
def test_llm_tools_integration():
    """LLM + 도구 연동 동작 테스트"""
    print("🤖 LLM + 도구 연동 테스트")
    print("=" * 40)

    test_cases = [
        "안녕하세요",  # 도구 필요없음
        "LangGraph 논문을 알려주세요",  # 논문검색 필요
        "오늘은 좋은 날씨입니다."  # 도구 필요없음
    ]

    for question in test_cases:
        print(f"\n질문: '{question}'")
        messages = [HumanMessage(content=question)]
        result = chatbot.invoke({"messages": messages})

        # 도구 사용여부 확인
        tool_used = any(hasattr(msg, 'tool_calls') and msg.tool_calls
                       for msg in result['messages'] if hasattr(msg, 'tool_calls'))

        print(f"판단: {'🔧 도구 사용' if tool_used else '💬 직접답변'}")
        print(f"판단: {result['messages'][-1].content[:80]}...")


if __name__ == "__main__":
    test_llm_tools_integration()

import arxiv
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing_extensions import Annotated, TypedDict
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
import os

# 1단계: 기본 설정 및 도구 구현
# State 정의
class State(TypedDict):
    messages: Annotated[list, add_messages]

# LLM 설정
load_dotenv()
llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))

# 논문 검색 도구
@tool
def search_arxiv(query: str) -> str:
    """arXiv에서 논문을 검색하고 기본정보를 리턴함"""
    client = arxiv.Client()
    search = arxiv.Search(query=query, max_results=1)
    papers = list(client.results(search))

    if not papers:
        return "논문을 찾을 수 없습니다"

    paper = papers[0]
    authors = ", ".join([a.name for a in paper.authors[:2]])
    return f"제목: {paper.title}\n저자: {authors}\n년도: {paper.published.year}\nURL: {paper.entry_id}"

# 2단계: MemorySaver로 메모리 기능 추가 
# 메모리가 있는 에이전트 구축
tools = [search_arxiv]
memory = MemorySaver()  # 인메모리 체크 포인터
agent = create_react_agent(llm, tools, checkpointer=memory)

# 3단계: 메모리 테스트를 위한 실행함수 구현
def run_memory_agent(user_input: str, thread_id: str = "default"):
    """메모리기능이 있는 에이전트 실행"""
    config = {"configurable": {"thread_id": thread_id}}
    messages = [HumanMessage(content=user_input)]

    print(f"👤 사용자: {user_input}")
    print("-" * 50)

    result = agent.invoke({"messages": messages}, config)

    # AI의 최종 답변 표시
    ai_messages = [msg for msg in result["messages"] if msg.__class__.__name__ == "AIMessage"]
    if ai_messages:
        last_ai_message = ai_messages[-1]
        if hasattr(last_ai_message, "content") and last_ai_message.content:
            print(f"🤖 AI: {last_ai_message.content}")

    return result

# 4단계: 메모리기능 동작확인
def comprehensive_memory_test():
    """단계적으로 메모리 기능 체험"""
    print("=== [1단계] 초기 논문 검색 ===")
    run_memory_agent("LangGraph 논문 검색", "research_session")

    print("\n=== [2단계] 문맥 참조 테스트 ===")
    run_memory_agent("그 논문의 저자는 누구입니까?", "research_session")

    print("\n=== [3단계] 각 세션 테스트 ===")
    run_memory_agent("LangGraph의 논문에 대해 알려주세요.", "new_session")

if __name__ == "__main__":
    comprehensive_memory_test()


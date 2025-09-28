import arxiv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from dotenv import load_dotenv
import os

# 1단계: ReAct 에이전트의 기본설정
# LLM설정
load_dotenv()
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
)

# 2단계 논문 검색 도구 구현
@tool
def search_arxiv(keyword: str) -> dict:
    """arXiv에서 논문을 검색하여 자세한 정보를 리턴함"""
    client = arxiv.Client()
    search = arxiv.Search(query=keyword, max_results=2)
    papers = list(client.results(search))

    if not papers:
        return {"error": "논문을 찾을 수 없습니다"}

    results = []
    for paper in papers:
        authors = [a.name for a in getattr(paper, "authors", [])]
        published_date = getattr(paper, "published", None)
        year = published_date.year if published_date else None

        results.append({
            "title": paper.title,
            "authors": authors[:3] if len(authors) > 3 else authors,
            "year": year,
            "abstract": paper.summary[:200] + "..." if len(paper.summary) > 200 else paper.summary,
            "url": paper.entry_id,
            "pdf_url": getattr(paper, "pdf_url", None)
        })

    return {
        "count": len(results),
        "papers": results
    }

# 3단계: 논문 분석 도구 구현
@tool
def analyze_papers(search_results: dict) -> str:
    """논문 검색 결과를 분석하여 연구동향을 요약하빈다"""
    if "error" in search_results or not search_results.get("papers"):
        return "분석할 논문 없음"

    papers = search_results["papers"]

    # 논문 정보 정리 
    paper_info = []
    for i, paper in enumerate(papers, 1):
        authors_str = ", ".join(paper["authors"][:2])
        paper_info.append(f"{i}. {paper['title']} ({paper['year']})\n   저자: {authors_str}\n   개요: {paper['abstract'][:100]}...")

    analysis_text = "\n\n".join(paper_info)

    # LLM으로 분석실행
    prompt = f"""다음 논문 검색 결과를 분석하여 연구 동향을 요약합니다:

{analysis_text}

분석형식:
- 논문수와 연구분야 개요 
- 주요 연구 테마
- 최신 동향의 특징 """

    analysis = llm.invoke(prompt).content
    return analysis

# 4단계: ReAct 에이전트 구현
# 도구 목록 작성
tools = [search_arxiv, analyze_papers]

# ReAct 에이전트 구축
agent = create_react_agent(llm, tools)

# 5단계: 동작 테스트 구현 
def run_react_agent(question: str):
    """자율적 사고 에이전트로 질문처리"""
    messages = [HumanMessage(content=question)]

    print(f"👤 질문: {question}")
    print("-" * 50)

    result = agent.invoke({"messages": messages})

    # AI의 최종 답변 표시
    final_answer = result["messages"][-1].content
    print(f"🤖 AI: {final_answer}")

    return result

# ReAct 에이전트 테스트 
if __name__ == "__main__":
    print("🤖 ReAct 자율적 사고 에이전트 테스트")
    print("=" * 40)

    test_cases = [
        "안녕하세요",  # 직접 답변
        "LangGraph의 최신 논문을 검색하고 정리해주세요."  # 검색 → 분석의 2단계
    ]

    for question in test_cases:
        run_react_agent(question)
        print("\n")




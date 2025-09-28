from langgraph.graph import StateGraph, START, END
from typing_extensions import Annotated, TypedDict
from typing import List
import operator

# 1단계: 기본 병렬 처리 구현
# 기본 벙렬처리 상태 정의
class BasicParallelState(TypedDict):
    collected_results: Annotated[list, operator.add]  # 병렬 결과 자동 통합

# 병렬로 실행되는 노드들
def collect_news_data(state: BasicParallelState) -> BasicParallelState:
    """뉴스 검색 노드 - 병렬 실행"""
    return {"collected_results": ["뉴스: 최신 정보 가져오기"]}

def collect_social_media_data(state: BasicParallelState) -> BasicParallelState:
    """SNS 검색 노드 - 병렬 실행"""
    return {"collected_results": ["SNS: 주제 정보 가져오기"]}

def collect_official_data(state: BasicParallelState) -> BasicParallelState:
    """공식 정보 검색 노드 - 병렬 실행"""
    return {"collected_results": ["공식: 최신 공식 정보 가져오기"]}

# 2단계: 그래프 빌드 및 병렬 실행 설정
# 그래프 구축 - 여기서 병렬 처리 설정
basic_parallel_builder = StateGraph(BasicParallelState)
basic_parallel_builder.add_node("news_collector", collect_news_data)        # 뉴스 검색
basic_parallel_builder.add_node("social_collector", collect_social_media_data)    # SNS 검색
basic_parallel_builder.add_node("official_collector", collect_official_data) # 공식 정보 검색

# 병렬 실행 설정 - START에서 세 개의 노드로 동시에 분기
basic_parallel_builder.add_edge(START, "news_collector")     # 시작 → 뉴스 검색
basic_parallel_builder.add_edge(START, "social_collector")   # 시작 → SNS 검색(동시 실행)
basic_parallel_builder.add_edge(START, "official_collector") # 시작 → 공식 정보 검색(동시 실행)
basic_parallel_builder.add_edge("news_collector", END)       # 뉴스 검색 → 종료
basic_parallel_builder.add_edge("social_collector", END)     # SNS 검색 → 종료
basic_parallel_builder.add_edge("official_collector", END)   # 공식 정보 검색 → 종료

# 그래프를 실행 가능한 형태로 변환
def create_basic_parallel_graph():
    return basic_parallel_builder.compile()

# 3단계: 실용적인 정보수집 시스템
# 보다 실용적인 상태 정의
class InfoCollectionState(TypedDict):
    search_query: str                                    # 검색어
    collected_data: Annotated[list[str], operator.add]  # 병렬 수집된 결과
    final_summary: str                                 # 최종 요약

# 3개의 출처에서 병렬 수집
def collect_news_info(state: InfoCollectionState) -> InfoCollectionState:
    """뉴스 정보 수집"""
    return {"collected_data": [f"뉴스: {state['search_query']}에 대한 최신 정보"]}

def collect_social_info(state: InfoCollectionState) -> InfoCollectionState:
    """SNS 정보 수집"""
    return {"collected_data": [f"SNS: {state['search_query']}주제"]}

def collect_official_info(state: InfoCollectionState) -> InfoCollectionState:
    """공식 정보 수집"""
    return {"collected_data": [f"공식: {state['search_query']}에 대한 최신 정보"]}

def generate_final_summary(state: InfoCollectionState) -> InfoCollectionState:
    """수집된 정보 합치기 - 병렬 처리 후 실행"""
    all_collected_info = ", ".join(state['collected_data'])
    return {"final_summary": f"종합 정보: {all_collected_info}"}

# 4단계: 팬아웃 팬인 그래프 구축
# 정보 수집 시스템의 그래프 구축
info_collection_builder = StateGraph(InfoCollectionState)

# 노드 추가
info_collection_builder.add_node("news_collector", collect_news_info)
info_collection_builder.add_node("social_collector", collect_social_info)
info_collection_builder.add_node("official_collector", collect_official_info)
info_collection_builder.add_node("summary_generator", generate_final_summary)

# 병렬 콜렉션 설정 - 하나에서 다중으로 분기(팬아웃)
info_collection_builder.add_edge(START, "news_collector")     # 시작 → 뉴스 수집
info_collection_builder.add_edge(START, "social_collector")   # 시작→SNS 수집
info_collection_builder.add_edge(START, "official_collector") # 시작 → 공식 정보 수집

# 결과 통합 - 다중에서 하나로 집계(팬인)
info_collection_builder.add_edge("news_collector", "summary_generator")
info_collection_builder.add_edge("social_collector", "summary_generator")
info_collection_builder.add_edge("official_collector", "summary_generator")
info_collection_builder.add_edge("summary_generator", END)

def create_info_collection_graph():
    return info_collection_builder.compile()

# 5단계: 동적 병렬 처리 시스템(Send API)
from langgraph.types import Send

# 동적 병렬 처리의 상태 정의
class DynamicParallelState(TypedDict):
    search_query: str
    data_sources: List[str]  # 예: ["news", "social", "official"]
    parallel_results: Annotated[List[str], operator.add]
    combined_summary: str

def dispatch_to_sources(state: DynamicParallelState):
    """동적 디스패처: data_sources 수만큼 해당 노드를 병렬로 예약"""
    send_list = []
    for data_source in state["data_sources"]:
        # 특정 노드에만 전송하기 위한 Send 객체
        send_list.append(Send(data_source, {"search_query": state["search_query"], "parallel_results": []}))
    return send_list

# 간단한 동적 병렬 대체 구현 (간단한 데모)
def create_dynamic_parallel_demo():
    """동적 병렬 개념 데모(Send API의 간단한 버전)"""
    def dynamic_info_collector(search_query: str, data_sources: List[str]) -> str:
        """가변 길이 목록에 따른 정보 수집"""
        collected_results = []

        # data_sources의 내용에 따라 동적으로 처리
        for data_source in data_sources:
            if data_source == "news":
                collected_results.append(f"뉴스: {search_query}")
            elif data_source == "social":
                collected_results.append(f"SNS: {search_query}")
            elif data_source == "official":
                collected_results.append(f"공식: {search_query}")

        return "종합: " + ", ".join(collected_results)

    return dynamic_info_collector

# 6단계: 실행
def run_parallel_collection_demo():
    """병렬 데이터 수집 실습 데모"""
    print("⚡ LangGraph 병렬 데이터 수집 시스템")
    print("=" * 60)

    # 1. 기본 병렬 처리
    print("\n1️⃣ 기본 병렬 처리")
    basic_parallel_graph = create_basic_parallel_graph()
    basic_result = basic_parallel_graph.invoke({"collected_results": []})
    print("기본 병렬:", basic_result["collected_results"])

    # 2. 실용적인 정보 수집 시스템
    print("\n2️⃣ 실용적인 정보 수집 시스템")
    info_collection_graph = create_info_collection_graph()
    info_result = info_collection_graph.invoke({
        "search_query": "LangGraph",
        "collected_data": [],
        "final_summary": ""
    })
    print("수집 결과:", info_result["final_summary"])

    # 3. 동적 병렬도 시스템
    print("\n3️⃣ 동적 병렬도 시스템(컨셉 데모)")
    dynamic_info_collector = create_dynamic_parallel_demo()

    # 두 소스에서 정보 수집
    two_sources_result = dynamic_info_collector("LangGraph", ["news", "social"])
    print("2개의 소스 결과:", two_sources_result)

    # 세 가지 소스 모두에서 정보 수집
    three_sources_result = dynamic_info_collector("LangGraph", ["news", "social", "official"])
    print("3개의 소스 결과:", three_sources_result)

    print("\n✅ 병렬 처리 기술 습득 완료！")
    return basic_result, info_result, two_sources_result

if __name__ == "__main__":
    run_parallel_collection_demo()
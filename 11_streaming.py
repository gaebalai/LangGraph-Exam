from langgraph.graph import StateGraph, START, END, MessagesState
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv
import os
import asyncio

# 1단계: 기본 설정
load_dotenv()

# LLM설정
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
)

def call_model(state: MessagesState, config: RunnableConfig):
    """LLM을 호출하여 응답 생성"""
    response = llm.invoke(state["messages"], config)
    return {"messages": [response]}

def create_streaming_graph():
    """간단한 스트리밍 그래프 생성"""
    builder = StateGraph(MessagesState)
    builder.add_node("conversation", call_model)
    builder.add_edge(START, "conversation")
    builder.add_edge("conversation", END)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)

# 2단계: 실제 스트리밍 경험
async def demo_streaming_comparison():
    """일반 실행과 토큰 스트리밍의 차이를 실제 LLM으로 비교"""
    print("🎯 정상 실행 vs 토큰 스트리밍 차이")
    print("=" * 50)

    graph = create_streaming_graph()
    query = {"messages": [HumanMessage("LangGraph의 특징을 간결하게 가르쳐")]}

    # 1. 정상 실행 (결과를 기다린 후 일괄 표시)
    print("\n📋 통상 실행(일괄 표시)")
    print("처리 중...", end="", flush=True)
    config1 = {"configurable": {"thread_id": "normal_demo"}}
    result = graph.invoke(query, config1)
    print("\r✅ 완료")
    result["messages"][-1].pretty_print()

    # 2. 토큰 스트리밍(실시간 표시)
    print("\n🌊 토큰 스트리밍(실시간 표시)")
    config2 = {"configurable": {"thread_id": "streaming_demo"}}
    print("🤖 AI ", end="", flush=True)
    async for event in graph.astream_events(query, config2, version="v2"):
        if (event["event"] == "on_chat_model_stream" and
            event["metadata"].get("langgraph_node") == "conversation"):
            chunk = event["data"]["chunk"]
            if chunk.content:
                print(chunk.content, end="", flush=True)
    print("\n")

    print("\n" + "="*50)

# 3단계: 업데이트 모드
def demo_updates_mode():
    """stream_mode='updates' 데모 - 각 노드의 업데이트만"""
    print("📋 Updates Mode - 각 노드의 업데이트분만")
    print("용도: UI의 증분 업데이트, 새로운 요소만 추가하고 싶은 경우")
    print("-" * 50)

    graph = create_streaming_graph()
    config = {"configurable": {"thread_id": "1"}}
    query = {"messages": [HumanMessage("안녕하세요")]}

    for chunk in graph.stream(query, config, stream_mode="updates"):
        print(f"🔄 업데이트 노드: {list(chunk.keys())}")
        for node_name, update in chunk.items():
            messages = update.get("messages", [])
            for msg in messages:
                msg.pretty_print()
        print()

# 4단계: Values Mode
def demo_values_mode():
    """stream_mode='values'데모 - 각 단계 이후의 전체 상태"""
    print("📊 Values Mode - 각 단계 후의 완전 상태")
    print("용도: 디버깅, 상황 파악, 전체 기록 확인")
    print("-" * 50)

    graph = create_streaming_graph()
    config = {"configurable": {"thread_id": "2"}}
    input_message = HumanMessage("안녕하세요")
    query = {"messages": [input_message]}

    for event in graph.stream(query, config, stream_mode="values"):
        print(f"📊 전체 메시지 수: {len(event['messages'])}")
        for msg in event["messages"]:
            msg.pretty_print()
        print("---" * 25)
        print()

# 5단계 비교 데모 시스템
def demo_comparison():
    """Updates vs Values의 차이점을 명확하게 비교"""
    print("💡 Updates vs Values의 차이점")
    print("=" * 50)

    graph = create_streaming_graph()

    # 같은 질문으로 두 모드 비교
    query = {"messages": [HumanMessage("잘 부탁드립니다")]}

    print("\n🔄 Updates Mode 결과")
    config1 = {"configurable": {"thread_id": "compare_1"}}
    for chunk in graph.stream(query, config1, stream_mode="updates"):
        print(f"📝 노드 '{list(chunk.keys())[0]}' 업데이트")
        chunk[list(chunk.keys())[0]]["messages"][0].pretty_print()

    print("\n📊 Values Mode 결과")
    config2 = {"configurable": {"thread_id": "compare_2"}}
    step = 1
    for snapshot in graph.stream(query, config2, stream_mode="values"):
        print(f"📋 단계 {step} - 전체 상태")
        for i, msg in enumerate(snapshot["messages"], 1):
            print(f"  {i}. ", end="")
            msg.pretty_print()
        step += 1

# 6단계: 통합 실행 시스템
async def main():
    """통합 스트리밍 데모"""
    print("LangGraph 스트리밍 데모")
    print("=" * 50)

    # 1. 정상 실행과 스트리밍의 차이를 경험
    await demo_streaming_comparison()

    # 2. Updates Mode
    print("\n" + "=" * 50)
    demo_updates_mode()

    # 3. Values Mode
    print("\n" + "=" * 50)
    demo_values_mode()

    # 4. 비교 데모
    print("\n" + "=" * 50)
    demo_comparison()

if __name__ == "__main__":
    asyncio.run(main())

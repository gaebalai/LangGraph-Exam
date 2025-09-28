# pip install -U trustcall
from typing import Optional, List, Dict, Literal
from pydantic import BaseModel, Field, field_validator
from datetime import datetime
import uuid
import json
import os

from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.store.memory import InMemoryStore
from langgraph.checkpoint.memory import MemorySaver
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

# 1단계: 기본 설정 및 스키마 정의
# 새로운 라이브러리: Trustcall(차이점 업데이트 전용)
from trustcall import create_extractor

from dotenv import load_dotenv
load_dotenv()

# 스키마 정의
class Profile(BaseModel):
    """사용자 프로필"""
    name: Optional[str] = Field(description="사용자명", default=None)
    location: Optional[str] = Field(description="거주지", default=None)
    job: Optional[str] = Field(description="직업", default=None)
    connections: List[str] = Field(
        description="가족·친구·동료 등의 인맥",
        default_factory=list
    )
    interests: List[str] = Field(
        description="흥미·관심사",
        default_factory=list
    )

class ToDo(BaseModel):
    """ToDo 작업"""
    task: str = Field(description="실행할 작업")
    time_to_complete: Optional[int] = Field(
        description="예상 소요 시간(분)",
        default=None
    )
    deadline: Optional[datetime] = Field(
        description="마감일 시간",
        default=None
    )
    solutions: List[str] = Field(
        description="구체적인 해결책·아이디어",
        default_factory=list
    )
    status: Literal["not started", "in progress", "done", "archived"] = Field(
        description="작업 상태",
        default="not started"
    )

# 2단계: Spy 클래스 및 추출기 설정
# Spy 클래스(변경 추적용)
class Spy:
    def __init__(self):
        self.called_tools = []

    def __call__(self, run):
        q = [run]
        while q:
            r = q.pop()
            if r.child_runs:
                q.extend(r.child_runs)
            if r.run_type == "chat_model":
                self.called_tools.append(
                    r.outputs["generations"][0][0]["message"]["kwargs"]["tool_calls"]
                )

def extract_tool_info(tool_calls, schema_name="ToDo"):
    """Spy로 모니터링한 변경 내용 정리"""
    changes = []
    for call_group in tool_calls:
        for call in call_group:
            if call['name'] == 'PatchDoc':
                changes.append({
                    'type': 'update',
                    'doc_id': call['args']['json_doc_id'],
                    'plan': call['args']['planned_edits'],
                    'value': call['args']['patches'][0]['value']
                })
            elif call['name'] == schema_name:
                changes.append({
                    'type': 'new',
                    'value': call['args']
                })
    return changes

# LLM 및 추출기 설정
llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
profile_extractor = create_extractor(llm, tools=[Profile], tool_choice="Profile")

# 메모리 타입 판정용 구조화 출력
class MemoryDecision(BaseModel):
    target: Literal["profile", "todos", "instructions", "none"] = Field(...)

memory_decider = llm.with_structured_output(MemoryDecision)

# 3단계: 메인 노드 함수 구현
def note_ai(state: MessagesState, config: RunnableConfig, store):
    """메인 응답 노드 - 메모리를 로드하고 응답"""
    user_id = config["configurable"]["user_id"]

    # 기억 불러오기
    profile_memories = store.search(("profile", user_id))
    todo_memories = store.search(("todos", user_id))

    user_profile = profile_memories[0].value if profile_memories else None
    todo_list = "\n".join(f"- {mem.value}" for mem in todo_memories)

    system_msg = f"""당신은 할 일 목록 관리 AI "노트 AI"입니다.

현재 사용자 프로필:
{user_profile or "미설정"}

현재 ToDo:
{todo_list or "없음"}

사용자의 발언을 분석하고 필요에 따라 UpdateMemory 도구를 호출합니다.
- 개인정보 → update_type: "user"
- 작업 관련 → update_type: "todo"
- AI 설정 변경 → update_type: "instructions"
"""

    # UpdateMemory도구 정의
    from typing import TypedDict
    class UpdateMemory(TypedDict):
        update_type: Literal['user', 'todo', 'instructions']

    response = llm.bind_tools([UpdateMemory]).invoke(
        [SystemMessage(content=system_msg)] + state["messages"]
    )

    return {"messages": [response]}

def update_profile(state: MessagesState, config: RunnableConfig, store):
    """프로파일 업데이트 노드"""
    user_id = config["configurable"]["user_id"]
    namespace = ("profile", user_id)

    # 기존 프로필 가져 오기
    existing_items = store.search(namespace)
    existing_memories = ([(item.key, "Profile", item.value) for item in existing_items]
                        if existing_items else None)

    # Trustcall実行
    trustcall_instruction = f"""다음 상호작용을 되돌아봅니다.

제공된 도구를 사용하여 사용자에 대한 필요한 기억을 유지합니다.

병렬 도구 호출을 사용하여 업데이트와 삽입을 동시에 처리합니다.

시스템 시간: {datetime.now().isoformat()}"""

    system_msg = SystemMessage(content=trustcall_instruction)
    result = profile_extractor.invoke({
        "messages": [system_msg] + state["messages"][:-1],
        "existing": existing_memories
    })

    # Store 저장
    for r, rmeta in zip(result["responses"], result["response_metadata"]):
        store.put(namespace, rmeta.get("json_doc_id", str(uuid.uuid4())),
                  r.model_dump(mode="json"))

    tool_calls = state['messages'][-1].tool_calls
    return {"messages": [{"role": "tool", "content": "프로필 업데이트 완료",
                         "tool_call_id": tool_calls[0]['id']}]}

def update_todos(state: MessagesState, config: RunnableConfig, store):
    """ToDo 업데이트 노드(Spy 포함)"""
    user_id = config["configurable"]["user_id"]
    namespace = ("todos", user_id)

    # 기존 ToDo 취득
    existing_items = store.search(namespace)
    existing_memories = ([(item.key, "ToDo", item.value) for item in existing_items]
                        if existing_items else None)

    # Spy 초기화
    spy = Spy()
    todo_extractor = create_extractor(
        llm, tools=[ToDo], tool_choice="ToDo", enable_inserts=True
    ).with_listeners(on_end=spy)

    # Trustcall 실행(Spy 모니터링 포함)
    trustcall_instruction = f"""다음 상호작용을 되돌아봅니다.

제공된 도구를 사용하여 사용자에 대한 필요한 기억을 유지합니다.

병렬 도구 호출을 사용하여 업데이트와 삽입을 동시에 처리합니다.

시스템 시간: {datetime.now().isoformat()}"""

    system_msg = SystemMessage(content=trustcall_instruction)
    result = todo_extractor.invoke({
        "messages": [system_msg] + state["messages"][:-1],
        "existing": existing_memories
    })

    # Store 저장
    for r, rmeta in zip(result["responses"], result["response_metadata"]):
        store.put(namespace, rmeta.get("json_doc_id", str(uuid.uuid4())),
                  r.model_dump(mode="json"))

    # Spy 결과를 정리하고 반환
    changes = extract_tool_info(spy.called_tools, "ToDo")
    tool_calls = state['messages'][-1].tool_calls

    change_summary = []
    for change in changes:
        if change['type'] == 'new':
            change_summary.append(f"신규ToDo 작성: {change['value']}")
        else:
            change_summary.append(f"ToDo 업데이트 (ID:{change['doc_id']}): {change['plan']}")

    return {"messages": [{"role": "tool",
                         "content": "\n".join(change_summary) if change_summary else "ToDo 업데이트 완료",
                         "tool_call_id": tool_calls[0]['id']}]}

def update_instructions(state: MessagesState, config: RunnableConfig, store):
    """지시 업데이트 노드"""
    user_id = config["configurable"]["user_id"]
    namespace = ("instructions", user_id)

    # 기존 지침 얻기
    existing_memory = store.get(namespace, "user_instructions")
    current_instructions = existing_memory.value if existing_memory else None

    # 지시 갱신을 위한 시스템 메시지
    create_instructions_msg = f"""다음 상호작용을 되돌아보자.

이 상호작용에 따라 ToDo 목록 항목을 업데이트하는 방법에 대한 지침을 업데이트합니다.

사용자의 의견을 사용하여 항목을 추가하는 방법과 같은 환경 설정을 업데이트합니다.

현재 지시

<current_instructions>
{current_instructions or "미설정"}
</current_instructions>"""

    # LLM에서 새 지침 생성
    new_memory = llm.invoke([
        SystemMessage(content=create_instructions_msg)
    ] + state['messages'][:-1] + [
        HumanMessage(content="대화를 기반으로 지침 업데이트")
    ])

    # Store에 저장
    key = "user_instructions"
    store.put(namespace, key, {"memory": new_memory.content})

    tool_calls = state['messages'][-1].tool_calls
    return {"messages": [{"role": "tool", "content": "지시 업데이트 완료",
                         "tool_call_id": tool_calls[0]['id']}]}

# 4단계: 그래프 구축 및 실행 부분
# 라우팅 함수
def route_message(state: MessagesState) -> Literal[END, "update_todos", "update_instructions", "update_profile"]:
    """메시지 라우팅"""
    message = state['messages'][-1]
    if len(message.tool_calls) == 0:
        return END
    else:
        tool_call = message.tool_calls[0]
        update_type = tool_call['args']['update_type']

        if update_type == "user":
            return "update_profile"
        elif update_type == "todo":
            return "update_todos"
        elif update_type == "instructions":
            return "update_instructions"
        else:
            return END

# 그래프 구축
builder = StateGraph(MessagesState)

builder.add_node("note_ai", note_ai)
builder.add_node("update_profile", update_profile)
builder.add_node("update_todos", update_todos)
builder.add_node("update_instructions", update_instructions)

builder.add_edge(START, "note_ai")
builder.add_conditional_edges("note_ai", route_message)
builder.add_edge("update_profile", "note_ai")
builder.add_edge("update_todos", "note_ai")
builder.add_edge("update_instructions", "note_ai")

# Store & Checkpointer
store = InMemoryStore()
memory = MemorySaver()

# 그래프 컴파일
graph = builder.compile(checkpointer=memory, store=store)

# 테스트 실행
def test_note_ai():
    """노트 AI 테스트"""
    print("🎮 노트 AI 테스트 시작")
    print("=" * 50)

    config = {"configurable": {"thread_id": "1", "user_id": "user_001"}}

    # 테스트 케이스
    test_cases = [
        "내 이름은 길동으로 서울에 거주하는 엔지니어입니다.",
        "내일까지 자료 작성 작업을 추가하십시오.",
        "앞으로는 정중한 말로 응답해 주세요."
    ]

    for i, message in enumerate(test_cases, 1):
        print(f"\n--- 테스트 {i} ---")
        print(f"👤 사용자: {message}")

        # 그래프 실행
        for chunk in graph.stream({"messages": [HumanMessage(content=message)]},
                                 config, stream_mode="values"):
            chunk["messages"][-1].pretty_print()

    print("\n✅ 테스트 완료")

if __name__ == "__main__":
    test_note_ai()


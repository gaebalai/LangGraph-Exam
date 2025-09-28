from typing import TypedDict, Optional, Literal, List
from dataclasses import dataclass
from pydantic import BaseModel, Field

# 1단계: 기본 설정 및 TypedDict 사용
# TypedDict에서 기본 유형 안전
class ResearchState(TypedDict):
    query: str
    paper_count: int
    status: Literal["idle", "searching", "completed"]

def analyze_typeddict(state: ResearchState) -> ResearchState:
    return {
        "query": state["query"],
        "paper_count": 3,
        "status": "completed"
    }

# 2단계: dataclass를 통한 구조화 관리
@dataclass
class AdvancedState:
    query: str
    paper_count: int = 0
    status: Literal["idle", "searching", "completed"] = "idle"

    def is_ready(self) -> bool:
        return len(self.query) > 0

def analyze_dataclass(state: AdvancedState) -> dict:
    state.paper_count = 3
    state.status = "completed"
    return {"paper_count": state.paper_count, "status": state.status}

# 3단계: Pydantic을 통한 런타임 검증
class ValidatedState(BaseModel):
    query: str = Field(min_length=1, description="검색쿼리")
    paper_count: int = Field(ge=0, description="논문수")
    status: Literal["idle", "searching", "completed"] = "idle"

    class Config:
        validate_assignment = True

def analyze_pydantic(state: ValidatedState) -> dict:
    try:
        state.paper_count = 3
        state.status = "completed"
        return {"paper_count": state.paper_count, "status": state.status}
    except Exception as e:
        return {"error": str(e)}

# 4단계: 비교 테스트 실행
def compare_approaches():
    print("🔬 형안전성의 진화비교")

    # TypedDict 테스트 
    print("\n1. TypedDict: 기본형 안전")
    state1: ResearchState = {"query": "LangGraph", "paper_count": 0, "status": "idle"}
    result1 = analyze_typeddict(state1)
    print(f"📝 처리결과: {result1['paper_count']}건의 논문")

    # dataclass 테스트 
    print("\n2. dataclass: 구조화")
    state2 = AdvancedState(query="LangGraph")
    print(f"✅ 준비상태: {state2.is_ready()}")
    result2 = analyze_dataclass(state2)
    print(f"📝 처리결과: {result2['paper_count']}건의 논문")

    # Pydantic 테스트
    print("\n3. Pydantic: 엄격한 검증")
    state3 = ValidatedState(query="LangGraph", paper_count=0)
    result3 = analyze_pydantic(state3)
    print(f"📝 처리결과: {result3['paper_count']}건의 논문")

    # 검증 오류 테스트 
    print("\n🧪 검증 테스트")
    try:
        invalid_state = ValidatedState(query="", paper_count=-1)
    except Exception as e:
        print(f"❌ Pydantic이 잘못된 값을 감지했습니다: {type(e).__name__}")

if __name__ == "__main__":
    compare_approaches()
    





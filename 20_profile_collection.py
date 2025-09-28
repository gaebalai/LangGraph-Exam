from langgraph.store.memory import InMemoryStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from typing import TypedDict, List
import uuid
from dotenv import load_dotenv
from pydantic import BaseModel
import os

# 1단계: 구조화된 스키마 정의
load_dotenv()

# 프로파일 기억 스키마

class UserProfile(BaseModel):
    user_name: str
    user_location: str
    interests: List[str]

    model_config = {
        "extra": "forbid",  # 알 수 없는 키 금지
        "json_schema_serialization_defaults_required": True
    }

    @classmethod
    def model_json_schema(cls, by_alias=True, ref_template='#/$defs/{model}'):
        """프로바이더 호환 JSON Schema 생성(경고 회피)"""
        schema = super().model_json_schema(by_alias=by_alias, ref_template=ref_template)

        # 공급자가 지원하지 않는 키 제거
        schema.pop('additionalProperties', None)
        schema.pop('$schema', None)

        return schema

# LLM설정
llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
)

print("📋 프로필 기억 스키마")
print("=" * 50)

# 2단계: 구조화된 출력으로 자동 추출
# 구조화 된 출력으로 자동 프로파일 추출
def demonstrate_structured_output():
    """구조화된 출력으로 대화에서 프로필을 자동 추출"""

    # LLM에 구조화된 출력 설정
    structured_llm = llm.with_structured_output(UserProfile)

    # AI 교육 서적에 맞는 대화 데이터
    conversations = [
        "내 이름은 길동으로 서울에 거주합니다. 머신러닝에 관심이 있습니다.",
        "안녕하세요, 순신입니다. 경기 고양시에 거주하며 데이터 분석 및 통계학에 관심이 있습니다.",
        "인천에 살고 있는 찬영입니다. 웹 개발과 클라우드 기술을 배우고 있습니다."
    ]

    # 대화에서 프로필 자동 추출
    extracted_profiles = []

    for i, conversation in enumerate(conversations, 1):

        try:
            # 대화에서 자동으로 프로필 추출
            profile = structured_llm.invoke([HumanMessage(content=conversation)])

            # 추출 결과를 목록에 추가

            extracted_profiles.append(profile)

        except Exception as e:
            print(f"  ⚠️ 추출 오류: {str(e)[:50]}...")
            return None

    return extracted_profiles

extracted_profiles = demonstrate_structured_output()

# 3-1단계: ProfileMemorySystem 클래스 정의
# 핫 패스 스토리지 시스템 구현
class ProfileMemorySystem:
    """형 안전한 프로파일 저장 시스템"""

    def __init__(self):
        self.store = InMemoryStore()
        self.structured_llm = llm.with_structured_output(UserProfile)
        print("🔒 프로파일 저장 시스템 초기화 완료")

    def extract_and_save_profile(self, user_id: str, conversation: str):
        """대화에서 프로필 추출 및 저장(핫패스)"""
        print(f"\n⚡ 핫패스 업데이트: {user_id}")

        try:
            # 1. 구조화된 출력으로 자동 추출
            profile = self.structured_llm.invoke([
                HumanMessage(content=f"""
다음 대화에서 사용자 프로필 정보를 추출합니다.
{conversation}

정보가 불완전한 경우 알 수 있는 범위에서 추출하십시오.
""")
            ])

            # 2. Store에 저장
            namespace = ("memory", user_id)  # 통일 네임스페이스
            key = "user_profile"  # 프로필 키

            # Pydantic 객체를 사전으로 변환하고 저장
            profile_dict = profile.model_dump()
            self.store.put(namespace, key, profile_dict)

            print(f"  💾 저장 완료: {profile_dict['user_name']}")
            print(f"  🎯 관심: {', '.join(profile_dict['interests'])}")

            return profile_dict  # dict반환

        except Exception as e:
            print(f"  ❌ 추출 및 저장 오류: {e}")
            return None

    def get_user_profile(self, user_id: str):
        """사용자 프로필 가져오기"""
        namespace = ("memory", user_id)  # 통일 네임스페이스
        key = "user_profile"  # 프로필 키

        try:
            item = self.store.get(namespace, key)
            if item:
                profile_data = item.value
                # 프로필 획득 성공
                return profile_data
            else:
                # 프로필 미등록
                return None
        except Exception as e:
            print(f"  ⚠️ 검색 오류: {str(e)[:50]}...")
            return None

    def demonstrate_hotpath_system(self):
        """핫패스 시스템 데모"""
        # 핫패스 기억 시스템 데모

        # 핫 패스 스토리지 시스템 데모
        test_conversations = [
            ("user_001", "내 이름은 길동으로 서울에 거주합니다. 머신러닝에 관심이 있습니다."),
            ("user_002", "안녕하세요, 순신입니다. 경기 고양시에 거주하며 데이터 분석 및 통계학에 관심이 있습니다."),
            ("user_003", "인천에 살고 있는 찬영입니다. 웹 개발과 클라우드 기술을 배우고 있습니다.")
        ]

        # 즉시 프로필 추출 및 저장
        for user_id, conversation in test_conversations:
            self.extract_and_save_profile(user_id, conversation)

        # 저장된 프로필 목록
        # 저장된 프로필 확인
        for user_id, _ in test_conversations:
            profile = self.get_user_profile(user_id)

# 4단계: 개별화 응답 시스템
# 프로파일 기반 개인화 응답
def demonstrate_personalized_responses():
    """프로필을 활용한 개별화 응답"""
    # 프로파일 기반 개별화 응답

    # 각 사용자의 질문에 대한 개별화 응답
    user_questions = [
        ("user_001", "Python으로 머신러닝(기계학습)을 하는 방법에 대해 알려주세요"),
        ("user_002", "웹애플레키이션 개발에 대해 알려주세요"),
        ("user_003", "데이터분석을 시작하는 방법을 알려주세요")
    ]

    for user_id, question in user_questions:

        # 프로필 가져 오기
        profile = profile_system.get_user_profile(user_id)

        if profile:
            # 프로필 정보를 활용한 개인화 프롬프트
            personalized_prompt = f"""
사용자 프로필
- 이름: {profile['user_name']}
- 거주지: {profile['user_location']}
- 관심 분야: {', '.join(profile['interests'])}

이 사용자의 관심 분야를 고려하여 다음 질문에 답하세요.
{question}

사용자의 관심과 관련하여 설명하고 거주 지역 정보가 있으면 활용하십시오.
"""

            try:
                response = llm.invoke([HumanMessage(content=personalized_prompt)])
                print(f"  🤖 개별화 응답: {response.content[:100]}...")

            except Exception as e:
                print(f"  ⚠️ 응답 생성 오류: {str(e)[:50]}...")
        else:
            print(f"  ⚠️ 프로필 정보 없음")

# 5단계: 컬렉션 스토리지 구현
# 컬렉션 스토리지 시스템 추가
class CollectionMemorySystem(ProfileMemorySystem):
    """프로필 + 컬렉션 스토리지 통합 시스템"""

    def add_collection_memory(self, user_id: str, memory_type: str, content: dict):
        """컬렉션 메모리 추가"""
        namespace = ("memory", user_id)
        # 컬렉션 키에는 유형과 타임 스탬프가 포함됩니다.
        import time
        key = f"collection_{memory_type}_{int(time.time())}"

        self.store.put(namespace, key, content)
        print(f"  📦 컬렉션 추가: {memory_type}")
        return key

    def get_user_collections(self, user_id: str, memory_type: str = None):
        """사용자의 컬렉션 메모리 가져오기"""
        namespace = ("memory", user_id)
        # 참고: InMemoryStore에는 list 메서드가 없으므로 구현이 간소화됩니다.
        print(f"  📋 콜렉션 취득: {memory_type or '전부'}")
        return []  # 구현 단순화

    def demonstrate_collection_system(self):
        """컬렉션 시스템 데모"""
        print("\n📦 컬렉션 기억 시스템")
        print("=" * 50)

        # 여러 유형의 기억 추가
        user_id = "user_001"

        # 좋아하는 책의 기억
        self.add_collection_memory(user_id, "favorite_books", {
            "title": "Clean Code",
            "author": "Robert C. Martin",
            "rating": 5
        })

        # 학습 이력 기억
        self.add_collection_memory(user_id, "learning_history", {
            "topic": "LangGraph",
            "date": "2024-01-15",
            "progress": "Chapter 20 completed"
        })

        # 컬렉션 획득
        collections = self.get_user_collections(user_id)
        print(f"  📚 컬렉션 관리 기능 확인")

# 메인 실행 부분
if __name__ == "__main__":
    # 프로파일 저장 시스템
    profile_system = ProfileMemorySystem()
    profile_system.demonstrate_hotpath_system()
    demonstrate_personalized_responses()

    # 컬렉션 스토리지 시스템
    collection_system = CollectionMemorySystem()
    collection_system.demonstrate_collection_system()


from langgraph.store.memory import InMemoryStore
from langgraph.store.base import BaseStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import uuid
import time
from dotenv import load_dotenv

# 1단계: UUID 관리 구현 및 중복 위험 증명
load_dotenv()

# 메모리 저장소 기본 시스템
print("🗄️ 메모리 스토어 기초 - UUID 관리")
print("=" * 50)

# NOTE: 18장에서 배운 Store개념을 실제로 사용가능한 형태로 구현

def demonstrate_key_collision():
    """중복 위험을 입증하고 UUID 안전성을 확인"""
    print("⚠️ 시간 기반 키 중복 위험 증명")

    time_based_keys = []
    for i in range(3):
        key = f"conv_{int(time.time())}"
        time_based_keys.append(key)
        print(f"  시간 기반 {i+1}: {key}")

    unique_count = len(set(time_based_keys))
    print(f"  중복 상황: {len(time_based_keys)}개 생성 → {unique_count}개 고유")
    if unique_count < len(time_based_keys):
        print("  ❌ 중복 발생! 데이터가 덮어쓸 위험성")

    print("\n✅ UUID 키의 안전성 증명")
    uuid_keys = []
    for i in range(3):
        key = str(uuid.uuid4())
        uuid_keys.append(key)
        print(f"  UUID {i+1}: {key}")

    unique_uuid_count = len(set(uuid_keys))
    print(f"  중복 상황: {len(uuid_keys)}개 생성 → {unique_uuid_count}개 고유")
    print("  ✅ 실용상 독특! 안전 확실")

demonstrate_key_collision()

# 2단계: BaseStore 인터페이스 기초
def demonstrate_basestore_interface():
    """BaseStore 통합 인터페이스의 기본 조작"""
    print("\n🗄️ BaseStore 통합 인터페이스")

    stores = {
        "개발 환경": InMemoryStore(),
        # "프로덕션 환경": PostgresStore()  # 다음 장에서
    }

    for env_name, store in stores.items():
        print(f"\n📍 {env_name}에서 테스트")

        namespace = ("user_123", "memories")
        key = str(uuid.uuid4())
        value = {"preference": "coffee", "timestamp": time.time()}

        store.put(namespace, key, value)
        retrieved = store.get(namespace, key)

        print(f"  저장: {key[:8]}... → {value['preference']}")
        print(f"  취득: {retrieved.value['preference'] if retrieved else '없음'}")
        print(f"  ✅ 같은 코드로 {env_name}이 작동")

demonstrate_basestore_interface()

def create_basic_semantic_store():
    """기본 의미 검색 기능 설정"""
    print("\n🔍 기본 시맨틱 검색 설정")

    # 내장 모델 기본 설정
    try:
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            output_dimensionality=768  # 차원 수 명시
        )

        # index 설정에서 시맨틱 검색 사용
        store = InMemoryStore(
            index={
                "dims": 768,
                "embed": embeddings,
                "fields": ["content"]  # 검색할 필드(BasicMemoryManager의 저장된 데이터와 일치)
            }
        )

        print("  ✅ 시맨틱 검색 대응 Store 작성 성공")
        print(f"  📊 임베디드 차원 수: 768")
        print(f"  🔍 검색 필드: ['text']")

        return store

    except Exception as e:
        print(f"  ⚠️ 시맨틱 검색 설정 오류: {e}")
        print("  💡 기본 InMemoryStore에서 계속")
        return InMemoryStore()

semantic_store = create_basic_semantic_store()

# 4단계: 안전한 스토리지 관리의 기본 패턴
class BasicMemoryManager:
    """UUID 관리를 통한 기본 저장 관리 클래스"""

    def __init__(self, store: BaseStore):
        self.store = store

    def save_memory(self, user_id: str, memory_type: str, content: str) -> str:
        """안전한 메모리 저장의 기본 패턴"""
        memory_id = str(uuid.uuid4())
        namespace = (user_id, memory_type)

        value = {
            "id": memory_id,
            "content": content,
            "timestamp": time.time(),
            "type": memory_type
        }

        self.store.put(namespace, memory_id, value)
        print(f"✅ 저장: {content[:30]}... (ID: {memory_id[:8]}...)")
        return memory_id

    def get_memory(self, user_id: str, memory_type: str, memory_id: str):
        """안전한 메모리 획득의 기본 패턴"""
        namespace = (user_id, memory_type)
        result = self.store.get(namespace, memory_id)

        if result:
            print(f"✅ 기억 취득: {result.value['content'][:30]}...")
            return result.value
        else:
            print("⚠️ 기억을 찾을 수 없습니다")
            return None

    def demonstrate_basic_usage(self):
        """기본 사용법 데모"""
        print("\n💾 기본 기억 관리 데모")

        # 여러 사용자가 저장 저장 테스트
        users = ["user_001", "user_002"]

        for user in users:
            memory_id = self.save_memory(
                user,
                "preferences",
                f"{user}는 커피를 좋아합니다"
            )

            # 저장된 기억을 즉시 취득
            retrieved = self.get_memory(user, "preferences", memory_id)
            print(f"  확인: {user} → {retrieved['content'] if retrieved else '없음'}")

# 실제 데모 실행
memory_manager = BasicMemoryManager(InMemoryStore())
memory_manager.demonstrate_basic_usage()



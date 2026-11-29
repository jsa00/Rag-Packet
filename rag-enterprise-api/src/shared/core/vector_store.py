"""
# vector_store.py
- LLM·임베딩·벡터 스토어·DB 커넥션을 만들어 주는 팩토리 함수 모음
- 반환 타입을 구체 클래스(ChatOpenAI, PGVector)가 아닌 추상 타입(BaseChatModel, VectorStore)으로 선언
  → 호출하는 쪽은 추상 타입의 공통 메서드(invoke, similarity_search 등)만 쓰므로,
    나중에 모델 제공자나 벡터 DB를 바꿔도 이 파일만 고치면 된다.

참고: pgvector 확장은 PGVector 생성 시 자동으로 설치된다. 직접 확인할 때는 아래 SQL 사용
  CREATE EXTENSION IF NOT EXISTS vector;
  SELECT * FROM pg_extension WHERE extname = 'vector';
"""

from typing import Protocol, Any
import psycopg
from langchain.chat_models import init_chat_model
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_postgres.vectorstores import DistanceStrategy
from shared.core.config import settings
from shared.core.logger import get_logger

logger = get_logger(__name__)


def get_llm() -> BaseChatModel:
    """채팅 모델(LLM) 반환

    init_chat_model은 model_provider 문자열("openai", "anthropic" 등)을 보고
    알맞은 채팅 모델 클래스를 골라 만들어 준다. 그래서 .env의 LLM_PROVIDER만 바꿔도 모델이 교체된다.
    """
    return init_chat_model(
        model=settings.LLM_MODEL,
        model_provider=settings.LLM_PROVIDER,
        api_key=settings.API_KEY,
        reasoning_effort=settings.REASONING_EFFORT,  # 추론 모델(gpt-5 계열)이 얼마나 깊게 생각할지
    )


def get_embeddings() -> Embeddings:
    """임베딩 모델 반환

    임베딩 = 문장을 숫자 배열(벡터)로 바꾸는 것. 의미가 비슷한 문장일수록 벡터가 가까워진다.
    text-embedding-3-small은 문장 하나를 1536개의 숫자로 바꾼다.
    """
    return OpenAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        api_key=settings.API_KEY,
    )


def get_vector_store(collection_name: str) -> VectorStore:
    """지정한 컬렉션의 PGVector 벡터 스토어 반환

    객체를 만드는 순간 DB에 아래 작업이 자동으로 수행된다. (이미 있으면 건너뜀)
      1) vector 확장 설치
      2) langchain_pg_collection(컬렉션 목록), langchain_pg_embedding(문서·벡터·메타데이터) 테이블 생성
      3) collection_name 컬렉션 행 생성
    main.py의 lifespan에서 서버 시작 시 미리 호출해 두는 이유가 이것이다.
    """
    return PGVector(
        embeddings=get_embeddings(),  # 문서를 저장·검색할 때 벡터로 바꿀 임베딩 모델
        collection_name=collection_name,
        connection=settings.DATABASE_URL,
        # 코사인 거리: 두 벡터의 "방향"이 얼마나 비슷한지로 유사도를 잰다. (문장 길이의 영향을 덜 받음)
        distance_strategy=DistanceStrategy.COSINE,
        # 메타데이터(부서, 가격 등)를 JSONB 컬럼에 저장한다.
        # JSONB여야 {"department": {"$eq": "인사팀"}} 같은 메타데이터 필터 검색이 동작한다.
        use_jsonb=True,
    )


class DBConnection(Protocol):
    """DB 커넥션이 갖춰야 할 메서드 목록 (Protocol = 구조적 타입)

    Protocol은 "이 메서드들만 있으면 같은 타입으로 본다"는 약속이다.
    psycopg.Connection이 이 클래스를 상속하지 않아도 cursor/commit/rollback/close를 갖고 있으므로
    DBConnection 타입으로 인정된다. 덕분에 호출부가 psycopg에 직접 묶이지 않는다.
    """

    def cursor(self) -> Any: ...
    def commit(self) -> None: ...
    def rollback(self) -> None: ...
    def close(self) -> None: ...


def get_raw_db_connection() -> DBConnection:
    """PGVector를 거치지 않고 SQL을 직접 실행할 DB 커넥션 반환

    용도: 증분 적재 시 기존 해시·상품 ID 조회, BM25 검색용 전체 문서 로드
    DATABASE_URL의 "+psycopg"는 SQLAlchemy 전용 표기라서 psycopg.connect()는 이해하지 못한다.
    그래서 "postgresql+psycopg://" → "postgresql://"로 바꿔서 넘긴다.

    사용 예 (with 블록을 벗어나면 커넥션이 자동으로 닫힌다):
        with get_raw_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
    """
    raw_dsn = settings.DATABASE_URL.replace("postgresql+psycopg://", "postgresql://")
    return psycopg.connect(raw_dsn)

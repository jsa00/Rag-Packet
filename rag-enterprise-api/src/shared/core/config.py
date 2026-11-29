"""
# config.py
- 전역에서 참조할 LLM·임베딩 모델 설정과 PGVector 접속 정보
- 값은 .env 파일에서 읽고, .env에 없으면 아래 기본값을 쓴다.
"""

import os
from dotenv import load_dotenv

# .env 파일의 "키=값"을 프로세스 환경변수(os.environ)로 불러온다.
# 이 줄이 os.getenv()보다 먼저 실행돼야 .env 값이 반영된다.
load_dotenv()


class Settings:
    """앱 전체 설정 모음

    클래스 속성은 클래스가 정의되는 순간(=이 모듈이 처음 import될 때) 한 번만 계산된다.
    os.getenv("키", 기본값)은 환경변수에 키가 없으면 기본값을 돌려준다.
    """

    # LLM·임베딩 모델 설정
    API_KEY: str = os.getenv("OPENAI_API_KEY", "")  # OpenAI API 키 (코드에 직접 쓰지 않고 .env로 관리)
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")  # 텍스트를 벡터로 바꾸는 모델
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "openai")  # init_chat_model에 넘길 제공자 이름
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-6-luna")  # 답변 생성에 쓰는 채팅 모델
    REASONING_EFFORT: str = os.getenv("REASONING_EFFORT", "low")  # 추론 강도 (low일수록 빠르고 저렴)

    # PostgreSQL(PGVector) 접속 정보
    # 형식: postgresql+psycopg://사용자:비밀번호@호스트:포트/DB이름
    # "+psycopg"는 SQLAlchemy(PGVector 내부)에게 psycopg3 드라이버를 쓰라고 알려 주는 부분
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://postgres:postgres@localhost:5433/postgres",  # rag-pgvector 컨테이너와 같은 값
    )

    # 도메인별 컬렉션 분리
    # 컬렉션 = 같은 테이블 안에서 문서 묶음을 나누는 이름표. 챗봇 문서와 상품 문서가 섞이지 않는다.
    CHATBOT_COLLECTION: str = os.getenv("CHATBOT_COLLECTION", "company_policies")  # 사내 규정 문서
    RECOMMEND_COLLECTION: str = os.getenv("RECOMMEND_COLLECTION", "product_catalog")  # 상품 카탈로그


# 모듈 전체에서 공유하는 설정 인스턴스
# 다른 파일은 `from shared.core.config import settings`로 가져다 쓴다.
settings = Settings()

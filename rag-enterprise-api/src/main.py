"""
# main.py
- FastAPI 앱 생성, 수명주기(lifespan), 예외 핸들러·라우터 등록을 담당하는 진입점
- 실행 (rag-enterprise-api 폴더에서):
  uv run uvicorn main:app --app-dir src --reload
  --app-dir src: src 폴더를 import 기준 경로로 잡아서 `from shared.core...`가 동작하게 한다.
"""

from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from shared.core.config import settings
from shared.core.exception_handlers import register_exception_handlers
from shared.core.logger import get_logger
from shared.core.vector_store import get_vector_store

from chatbot.router import router as chatbot_router
from recommend.router import router as recommend_router
from evaluation.router import router as evaluation_router

logger = get_logger("app.main")


def _prepare_sample_data() -> None:
    """챗봇 실습용 샘플 규정 문서 2개 생성

    경로 "data"는 서버를 실행한 위치(rag-enterprise-api) 기준의 상대 경로다.
    write_text는 파일이 이미 있으면 덮어쓰므로 서버를 켤 때마다 같은 내용으로 다시 만들어진다.
    """
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)  # 폴더가 이미 있어도 에러 없이 넘어간다.
    # 문단 사이를 "\n\n"으로 나눠 두면 2단계 청킹에서 조항 단위로 깔끔하게 잘린다.
    (data_dir / "hr_policy.txt").write_text(
        "제1조(연차휴가) 입사 1년 미만 근로자는 1개월 개근 시 1일의 유급휴가가 발생한다.\n\n"
        "제2조(재택근무) 주 2회까지 팀장 승인 하에 원격 근무를 신청할 수 있으며, 코어타임은 10:00~16:00이다.",
        encoding="utf-8",
    )
    (data_dir / "security_guide.txt").write_text(
        "제10조(VPN 접속) 외부 네트워크에서 사내 Git 저장소 접근 시 반드시 사내 VPN(오류코드 E-401 발생 시 인증서 재발급)을 사용해야 한다.\n\n"
        "제11조(API 키 관리) 소스 코드 내에 OPENAI_API_KEY 등 비밀키를 하드코딩하는 행위는 엄격히 금지된다.",
        encoding="utf-8",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """서버 수명주기 관리

    yield 앞: 서버가 요청을 받기 시작하기 전에 한 번 실행 (초기화)
    yield 뒤: 서버가 종료될 때 한 번 실행 (정리)
    """
    logger.info("애플리케이션 시작: 샘플 데이터 생성 및 PGVector 컬렉션 초기화 중...")
    _prepare_sample_data()
    # 반환값은 쓰지 않는다. 객체를 만드는 과정에서 테이블과 컬렉션이 DB에 생성되는 효과만 이용한다.
    # 첫 요청 전에 DB 연결 문제를 미리 드러내는 역할도 한다.
    get_vector_store(settings.CHATBOT_COLLECTION)
    get_vector_store(settings.RECOMMEND_COLLECTION)
    logger.info("애플리케이션 준비 완료.")
    yield  # 이 지점에서 서버가 요청을 처리하며 대기한다.
    logger.info("애플리케이션 종료.")


app = FastAPI(
    title="엔터프라이즈 RAG 통합 실습 API",
    description="1) 사내 규정 챗봇 / 2) 고객 활동 로그 기반 하이브리드 상품 추천 / 3) RAGAS 평가 시스템",
    version="1.0.0",
    lifespan=lifespan,
)

# 전역 예외 핸들러 등록 (어떤 오류든 APIResponse.fail 형식으로 응답)
register_exception_handlers(app)

# 라우터 등록
app.include_router(chatbot_router)
app.include_router(recommend_router)
app.include_router(evaluation_router)

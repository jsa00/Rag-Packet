"""
# logger.py
- 전역 로거 포맷과 로그 레벨 설정
- print() 대신 로거를 쓰면 시간·레벨·파일 위치가 함께 찍혀서 문제 추적이 쉽다.
"""

import os
import logging
from dotenv import load_dotenv

load_dotenv()

# LOGGING_MODE=debug면 DEBUG 레벨까지, 그 외에는 INFO 레벨 이상만 출력한다.
# 레벨 순서: DEBUG < INFO < WARNING < ERROR < CRITICAL
log_mode = os.getenv("LOGGING_MODE", "info").lower()
log_level = logging.DEBUG if log_mode == "debug" else logging.INFO

# 출력 예: 2026-11-30 00:40:17 [INFO] app.main (main.py:32) - 애플리케이션 시작
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d) - %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# 루트 로거 설정 (모든 로거가 이 설정을 물려받는다)
# force=True: uvicorn 등이 먼저 로깅을 설정해 둔 경우에도 기존 핸들러를 지우고 이 설정으로 덮어쓴다.
#             없으면 basicConfig가 아무 일도 하지 않아서 위 포맷이 적용되지 않는다.
logging.basicConfig(
    level=log_level,
    format=LOG_FORMAT,
    datefmt=DATE_FORMAT,
    force=True,
)


def get_logger(name: str | None = None) -> logging.Logger:
    """이름별 로거 반환

    보통 get_logger(__name__)으로 호출해서 로그에 모듈 경로(예: shared.core.vector_store)가 찍히게 한다.
    이름을 생략하면 LOGGER_NAME 환경변수(기본 "rag-api")를 쓴다.
    같은 이름으로 여러 번 호출해도 같은 로거 객체가 돌아온다.
    """
    logger_name = name or os.getenv("LOGGER_NAME", "rag-api")
    return logging.getLogger(logger_name)


# 이름을 따로 줄 필요 없을 때 바로 import해서 쓰는 기본 로거
logger = get_logger()

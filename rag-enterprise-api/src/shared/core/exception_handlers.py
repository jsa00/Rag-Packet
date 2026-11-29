"""
# exception_handlers.py
- 3단계 전역 예외 처리기 (비즈니스 예외 → 입력값 검증 실패 → 그 밖의 모든 오류)
- 어떤 예외가 나도 응답은 항상 APIResponse.fail 형식으로 통일된다.

동작 흐름:
  요청 → 라우터/서비스 실행 중 예외 발생
    → FastAPI가 등록된 핸들러 중 예외 타입에 맞는 것을 찾아 호출
    → 핸들러가 JSONResponse(상태코드 + APIResponse.fail)를 만들어 반환
"""

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from shared.core.exceptions import SharedException
from shared.core.logger import get_logger
from shared.core.schemas import APIResponse

logger = get_logger(__name__)


def register_exception_handlers(app: FastAPI) -> None:
    """앱에 전역 예외 핸들러 3개 등록 (main.py에서 app 생성 직후 한 번 호출)"""

    # [1단계] 비즈니스 예외: 코드에서 직접 raise한 SharedException과 그 자식들
    @app.exception_handler(SharedException)
    async def shared_exception_handler(request: Request, exc: SharedException):
        # 예상한 실패라서 error가 아닌 warning 레벨로 남긴다.
        logger.warning("비즈니스 예외 [%s]: %s (path: %s)", exc.error_code, exc.message, request.url.path)
        response_dto = APIResponse.fail(code=exc.error_code, message=exc.message, errors=exc.errors)
        # model_dump(mode="json"): datetime 같은 값을 JSON에 넣을 수 있는 문자열로 바꿔 딕셔너리로 만든다.
        return JSONResponse(status_code=exc.status_code, content=response_dto.model_dump(mode="json"))

    # [2단계] 입력값 검증 실패: 요청 body/query가 Pydantic 스키마와 맞지 않을 때 FastAPI가 자동으로 발생시킨다.
    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        # exc.errors() 예: [{"loc": ("body", "top_k"), "msg": "Input should be less than or equal to 10", ...}]
        # 이를 {"top_k": ["Input should be less than or equal to 10"]} 형태로 정리한다.
        errors_map: dict[str, list[str]] = {}
        for err in exc.errors():
            # loc에서 "body"는 위치 표시일 뿐이라 빼고, 중첩 필드는 "."으로 잇는다. (예: activity_log.max_budget)
            loc = ".".join(str(item) for item in err["loc"] if item != "body")
            # 같은 필드에 에러가 여러 개면 리스트에 계속 추가한다. 필드명이 비면 non_field_errors로 모은다.
            errors_map.setdefault(loc or "non_field_errors", []).append(err["msg"])

        response_dto = APIResponse.fail(
            code="REQUEST_VALIDATION_ERROR",
            message="요청 입력값 검증에 실패했습니다.",
            errors=errors_map,
        )
        # Starlette 1.x부터 422 상수 이름이 HTTP_422_UNPROCESSABLE_CONTENT로 바뀌었다. (기존 ENTITY는 deprecated)
        return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, content=response_dto.model_dump(mode="json"))

    # [3단계] 그 밖의 모든 예외: 위 두 핸들러가 못 잡은 예상 못 한 오류 (버그, DB 연결 끊김 등)
    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        # logger.exception은 에러 메시지와 함께 traceback(어느 줄에서 터졌는지)까지 기록한다.
        logger.exception("미처리 시스템 오류 발생 (path: %s): %s", request.url.path, exc)
        # 클라이언트에는 내부 오류 내용을 숨기고 일반 문구만 보낸다. (보안상 스택 정보 노출 방지)
        response_dto = APIResponse.fail(
            code="INTERNAL_SERVER_ERROR",
            message="서버 내부 오류가 발생했습니다. 관리자에게 문의해주세요.",
        )
        return JSONResponse(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, content=response_dto.model_dump(mode="json"))

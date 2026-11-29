"""
# exceptions.py
- 비즈니스 규칙 위반을 알리는 커스텀 예외 클래스 모음
- 서비스 코드에서 raise만 하면 exception_handlers.py가 잡아서 APIResponse.fail 형식으로 바꿔 응답한다.
  예: raise NotFoundException("지정한 문서 파일을 찾을 수 없습니다")  →  404 + {"success": false, ...}
"""

from typing import Generic, TypeVar
from fastapi import status

# errors 필드에 담을 상세 정보의 타입 자리표시자 (dict, list 등)
T = TypeVar("T")


class SharedException(Exception, Generic[T]):
    """모든 애플리케이션 예외의 공통 부모 클래스

    핸들러는 이 부모 하나만 등록해 두면 자식 예외(BadRequest, NotFound...)까지 전부 잡을 수 있다.
    응답에 필요한 정보(HTTP 상태코드, 에러 코드, 메시지, 상세)를 예외 객체에 담아 둔다.
    """

    def __init__(
        self,
        message: str,  # 사용자에게 보여줄 설명
        status_code: int = status.HTTP_400_BAD_REQUEST,  # HTTP 응답 상태코드
        error_code: str = "BAD_REQUEST",  # 클라이언트가 분기 처리할 때 쓰는 고정 문자열
        errors: T | None = None,  # 필드별 오류 등 추가 상세
    ):
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.errors: T | None = errors
        # 부모(Exception)에도 메시지를 넘겨서 str(exc)나 로그 출력 시 메시지가 보이게 한다.
        super().__init__(message)


class BadRequestException(SharedException[T]):
    """잘못된 요청 (400)"""

    def __init__(self, message: str, error_code: str = "BAD_REQUEST", errors: T | None = None):
        # 상태코드만 400으로 고정하고 나머지는 부모에게 그대로 넘긴다.
        super().__init__(message=message, status_code=status.HTTP_400_BAD_REQUEST, error_code=error_code, errors=errors)


class NotFoundException(SharedException[None]):
    """리소스 없음 (404), 상세 정보(errors)는 쓰지 않음"""

    def __init__(self, message: str = "리소스를 찾을 수 없습니다.", error_code: str = "NOT_FOUND"):
        super().__init__(message=message, status_code=status.HTTP_404_NOT_FOUND, error_code=error_code, errors=None)

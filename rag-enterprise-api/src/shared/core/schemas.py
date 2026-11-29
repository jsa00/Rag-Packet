"""
# schemas.py
- 모든 /v1/... 엔드포인트의 응답 모양을 하나로 맞추는 제네릭 APIResponse[T] 스키마
- 성공이든 실패든 클라이언트는 항상 같은 키(success, code, message, errors, data, responded_at)를 받는다.
"""

from datetime import datetime, timezone
from typing import Any, Generic, TypeVar
from pydantic import BaseModel, Field

# 타입 변수 T: "아직 정해지지 않은 데이터 타입" 자리표시자
# APIResponse[dict], APIResponse[list] 처럼 쓰면 data 필드의 타입이 그때 정해진다.
T = TypeVar("T")


class APIResponse(BaseModel, Generic[T]):
    """표준 응답 DTO

    BaseModel: 필드 타입 검증과 JSON 변환(model_dump)을 담당
    Generic[T]: data 필드 타입을 엔드포인트마다 다르게 지정할 수 있게 해 줌
    """

    success: bool = Field(description="처리 성공/실패 여부")
    code: str | None = Field(None, description="비즈니스 식별 코드 (성공 시 OK, 실패 시 에러 코드)")
    message: str | None = Field(None, description="성공 또는 실패 시 설명")
    # 실패 상세는 형태가 다양하다. 예: 422는 {"필드명": ["에러 메시지"]} 딕셔너리
    errors: dict[str, list[str]] | list[str] | Any | None = Field(None, description="실패 시 세부 오류 내용")
    data: T | None = Field(None, description="성공 시 응답 데이터")
    # default_factory: 객체를 만들 때마다 함수를 호출해서 그 시점의 현재 시각을 넣는다.
    # (default=datetime.now(...)로 쓰면 서버 시작 시각 하나로 고정되는 버그가 생긴다.)
    responded_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="응답 날짜시간(UTC)",
    )

    # @classmethod: 객체 없이 APIResponse.ok(...)처럼 클래스 이름으로 바로 호출하는 생성 함수
    # cls에는 APIResponse 클래스 자신이 들어온다.
    @classmethod
    def ok(
        cls,
        data: T | None = None,
        message: str = "요청이 성공적으로 처리되었습니다.",
        code: str = "OK",
    ) -> "APIResponse[T]":
        """성공 응답 생성 (라우터에서 return APIResponse.ok(data=...) 형태로 사용)"""
        return cls(success=True, code=code, message=message, errors=None, data=data)

    @classmethod
    def fail(
        cls,
        message: str,
        code: str = "BAD_REQUEST",
        errors: dict[str, list[str]] | list[str] | Any | None = None,
    ) -> "APIResponse[None]":
        """실패 응답 생성 (주로 exception_handlers.py에서 사용, data는 항상 None)"""
        return cls(success=False, code=code, message=message, errors=errors, data=None)

"""
# schemas.py
- 사내 규정 메타데이터 스키마(PolicyMetadata), REST API 요청 DTO
- LLM의 구조화된 출력(CitedAnswerOutput) 스키마를 정의
"""

from pydantic import BaseModel, Field


class PolicyMetadata(BaseModel):
    """PGVector JSONB 컬럼에 저장할 사내 규정 표준 메타데이터 스키마"""

    # 청크(문서 조각)마다 이 정보가 langchain_pg_embedding.cmetadata(JSONB)에 함께 저장된다.
    # 검색 시 부서 필터, 답변 시 출처 표기, 재적재 시 중복 판별에 쓰인다.
    doc_id: str = Field(description="원본 문서 고유 식별자 (예: hr_policy_2026)")
    department: str = Field(description="소관 부서 (예: 인사팀, 정보보안팀)")
    page: int = Field(default=1, description="원본 문서 페이지 번호")
    chunk_index: int = Field(description="문서 내 청크 순번")
    content_hash: str = Field(description="증분 인덱싱 판별을 위한 SHA-256 해시값")


# 아래 요청 DTO의 ge(이상)·le(이하)는 입력 범위 제한
# 범위를 벗어나면 FastAPI가 RequestValidationError를 발생시키고, 공통 핸들러가 422 + APIResponse.fail로 응답한다.
# default 값이 있으므로 Swagger에서 빈 body({})로 보내도 기본값으로 실행된다.

class ChunkPreviewRequest(BaseModel):
    """청킹 비교 실험 요청 (/v1/chatbot/chunks/preview)"""

    file_path: str = Field(default="data/hr_policy.txt", description="대상 문서 경로")
    small_chunk_size: int = Field(default=100, ge=50, le=1000)  # 작게 자른 전략의 청크 최대 글자 수
    large_chunk_size: int = Field(default=500, ge=100, le=2000)  # 크게 자른 전략의 청크 최대 글자 수
    chunk_overlap: int = Field(default=50, ge=0, le=500)  # 이웃 청크끼리 겹치게 둘 글자 수


class IndexDocumentRequest(BaseModel):
    """문서 증분 적재 요청 (/v1/chatbot/documents/index)"""

    file_path: str = Field(default="data/hr_policy.txt", description="인덱싱할 문서 경로")
    doc_id: str = Field(default="hr_policy_2026", description="문서 고유 식별자")
    department: str = Field(default="인사팀", description="소관 부서명")
    chunk_size: int = Field(default=500, ge=100, le=2000)
    chunk_overlap: int = Field(default=50, ge=0, le=500)


class ChatbotAskRequest(BaseModel):
    """규정 질의응답 요청 (/v1/chatbot/ask)"""

    question: str = Field(default="재택근무 코어타임은 몇 시부터 몇 시까지인가요?")
    department: str | None = Field(default="인사팀", description="부서 필터 (선택)")  # None이면 전체 부서에서 검색
    top_k: int = Field(default=4, ge=1, le=10)  # 최대 몇 개의 청크를 가져올지
    score_threshold: float = Field(default=0.35, ge=0.0, le=1.0)  # 이 점수보다 덜 비슷한 청크는 버림


class CitedAnswerOutput(BaseModel):
    """LLM 모델 Structured Output 전용 응답 스키마"""

    # with_structured_output()에 이 클래스를 넘기면 LLM이 자유 문장 대신 이 모양의 JSON으로 답한다.
    # LLM은 각 필드의 description을 읽고 무엇을 채울지 판단하므로 설명을 구체적으로 쓰는 것이 중요하다.
    answer: str = Field(description="제공된 문맥만을 근거로 작성된 답변 (문장 끝에 [1], [2] 인용 표기)")
    cited_numbers: list[int] = Field(default_factory=list, description="실제 인용된 문맥 번호 배열")

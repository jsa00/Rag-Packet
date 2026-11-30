"""
# schemas.py
- 평가 데이터셋 문항(EvalQAItem), 단일 문항 진단 결과(SampleEvaluationResult), 그리고 평가·회귀 검증 요청 DTO를 정의
"""

from typing import Literal
from pydantic import BaseModel, Field


class EvalQAItem(BaseModel):
    """Golden QA 평가셋 단일 문항 스키마"""

    # Golden QA = 사람이 정답(ground_truth)을 미리 정해 둔 시험 문제. RAGAS가 이 정답과 비교해 채점한다.
    question_id: str = Field(description="평가 문항 고유 ID (예: QA-001)")
    # Literal: 이 세 값 중 하나만 허용 (오타가 있으면 검증 에러)
    query_type: Literal["exact_keyword", "single_hop", "multi_hop"] = Field(
        description="질의 유형 (고유모델코드 / 단순조건 / 복합스펙·예산추론)"
    )
    question: str = Field(description="평가용 사용자 질문")
    ground_truth: str = Field(description="korean_products.json에 기반한 모범 정답 (Reference)")
    # 아래 3개는 hybrid_rerank 모드에서 고객 활동 로그로 바꿔 검색 필터·Query Rewrite에 사용
    category: str | None = Field(default=None, description="대상 카테고리")
    max_budget: int | None = Field(default=None, description="예산 상한선 (원)")
    activity_keywords: list[str] = Field(default_factory=list, description="고객 최근 검색어 로그")


class RunEvaluationRequest(BaseModel):
    """단일 파이프라인 평가 요청 (/v1/evaluations/run)"""

    pipeline_mode: Literal["vector_only", "hybrid_rerank"] = Field(
        default="hybrid_rerank",
        description="평가 대상 파이프라인 모드 (Baseline 벡터 검색 vs 하이브리드+리랭킹)",
    )
    # 4대 지표 중 하나라도 이 값보다 낮으면 실패 유형으로 분류
    score_threshold_for_failure: float = Field(
        default=0.7, ge=0.0, le=1.0, description="실패 케이스로 분류할 임계 점수"
    )


class RegressionCompareRequest(BaseModel):
    """회귀 검증 요청 (/v1/evaluations/regression)"""

    top_k: int = Field(default=3, ge=1, le=5, description="검색 및 추천 상위 K 개수")


class SampleEvaluationResult(BaseModel):
    """문항 1개의 지표 점수와 자동 진단 결과"""

    question_id: str
    query_type: str
    question: str
    answer: str
    context_precision: float
    context_recall: float
    faithfulness: float
    answer_relevancy: float
    failure_type: str = Field(description="PASS / RETRIEVAL_FAILURE / HALLUCINATION_FAILURE / IRRELEVANT_ANSWER")
    prescription: str = Field(description="자동 진단된 엔지니어링 처방전")

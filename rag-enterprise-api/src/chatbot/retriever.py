"""
# retriever.py
- 부서 메타데이터 필터(department)와 유사도 임계치(score_threshold)를 적용한 Retriever 모듈

검색 원리:
  질문도 임베딩 모델로 벡터로 바꾼 뒤, DB에 저장된 청크 벡터들과 코사인 유사도를 비교해
  가장 가까운(=의미가 비슷한) 청크부터 가져온다.
"""

from langchain_core.documents import Document
from shared.core.config import settings
from shared.core.logger import get_logger
from shared.core.vector_store import get_vector_store

logger = get_logger(__name__)


def retrieve_policy_chunks(
    question: str,
    department: str | None = None,
    top_k: int = 4,
    score_threshold: float = 0.35,
) -> list[Document]:
    """부서 필터링과 유사도 임계치를 적용해 규정 청크를 검색합니다."""
    vector_store = get_vector_store(settings.CHATBOT_COLLECTION)

    # k: 최대 개수, score_threshold: 최소 유사도 점수(0~1, 1에 가까울수록 비슷함)
    # 점수 = 1 - 코사인 거리. 임계치보다 낮은 청크는 k개를 못 채우더라도 버린다. (엉뚱한 근거로 답하는 것 방지)
    search_kwargs: dict = {"k": top_k, "score_threshold": score_threshold}
    if department:
        # Pre-filtering: 유사도 계산 전에 JSONB 메타데이터로 해당 부서 청크만 후보로 남긴다.
        # $eq는 "같다" 조건. 실제로는 WHERE cmetadata->>'department' = '인사팀' 같은 SQL로 바뀐다.
        search_kwargs["filter"] = {"department": {"$eq": department}}

    # as_retriever: 벡터 스토어를 "질문을 넣으면 문서 리스트를 돌려주는" Retriever 객체로 감싼다.
    # similarity_score_threshold: 유사도 순으로 가져오되 score_threshold 이상인 것만 남기는 검색 방식
    retriever = vector_store.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs=search_kwargs,
    )
    docs = retriever.invoke(question)  # 질문 임베딩(OpenAI API 호출) → DB 유사도 검색
    logger.info("질의 검색 완료: question='%s', department='%s' -> %d건", question, department or "전체", len(docs))
    return docs

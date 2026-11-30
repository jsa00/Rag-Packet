"""
# bm25_retriever.py
- PGVector에 저장된 1,000개 상품 코퍼스를 로드하여 모델 코드
  (예: 16ZD90SP-KR0193, K8P-J3-KR-KR0003) 및 스펙 토큰 매칭에 최적화된
  rank_bm25 (BM25Okapi) 검색기를 구현

BM25가 필요한 이유:
  벡터 검색은 "의미"가 비슷한 문서를 찾는 데 강하지만, 16ZD90SP-KR0193 같은 모델코드는
  파생 모델(KR0913, KR0361...)과 의미상 거의 같아서 구분하지 못한다.
  BM25는 단어(토큰)가 정확히 일치하는지로 점수를 매기므로 모델코드 핀포인트 검색에 강하다.
"""

import re
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from shared.core.config import settings
from shared.core.logger import get_logger
from shared.core.vector_store import get_raw_db_connection

logger = get_logger(__name__)


def tokenize_korean_catalog(text: str) -> list[str]:
    """한글 어절, 영문 브랜드, 하이픈/슬래시 모델코드(예: 16zd90sp-kr0193, rtx4070)를 보존하여 토큰화합니다."""
    # 1) 소문자로 통일 (RTX4070과 rtx4070을 같은 토큰으로 취급)
    # 2) 글자·숫자(\w), 공백, 하이픈(-), 슬래시(/)만 남기고 나머지 기호는 공백으로 바꾼다.
    #    하이픈을 지우면 16ZD90SP-KR0193이 두 단어로 쪼개져 "전체 모델코드 일치"를 판별할 수 없다.
    cleaned = re.sub(r"[^\w\s\-/]", " ", text.lower())
    tokens: list[str] = []
    for raw_token in cleaned.split():  # 공백 기준으로 단어 분리
        if len(raw_token) > 1:  # 한 글자 토큰은 의미가 약해 제외
            tokens.append(raw_token)
            # 하이픈 결합 모델코드(예: 16zd90sp-kr0193)는 베이스 모델명(16zd90sp)으로도 매칭되도록 보조 토큰 추가
            # 결과: ["16zd90sp-kr0193", "16zd90sp", "kr0193"]
            #   → 전체 코드로 검색하면 해당 상품이 가장 높은 점수, 베이스 모델명으로 검색하면 같은 라인업 전체가 걸린다.
            if "-" in raw_token:
                tokens.extend(part for part in raw_token.split("-") if len(part) > 1)
    return tokens


def fetch_filtered_catalog_docs(
    category: str | None = None,
    max_budget: int | None = None,
) -> list[Document]:
    """PGVector에서 카테고리 및 예산 조건을 만족하는 상품 문서들을 로드합니다."""
    # BM25는 DB 안에서 동작하지 않으므로, 저장된 상품 본문(document)과 메타데이터를 파이썬으로 모두 불러온다.
    query = """
        SELECT e.document, e.cmetadata
        FROM langchain_pg_embedding e
        JOIN langchain_pg_collection c ON e.collection_id = c.uuid
        WHERE c.name = %s
    """
    docs: list[Document] = []
    with get_raw_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (settings.RECOMMEND_COLLECTION,))
            for content, meta in cur.fetchall():
                metadata = meta or {}  # psycopg가 JSONB를 파이썬 dict로 바꿔 준다.
                # 벡터 검색과 같은 조건(카테고리·예산)으로 미리 걸러서 두 검색의 후보 범위를 맞춘다.
                if category and metadata.get("category") != category:
                    continue
                if max_budget is not None and metadata.get("price", 0) > max_budget:
                    continue
                docs.append(Document(page_content=content, metadata=metadata))
    return docs


def search_bm25_catalog(
    query: str,
    top_k: int = 8,
    category: str | None = None,
    max_budget: int | None = None,
) -> list[tuple[Document, float]]:
    """rank_bm25를 이용해 모델코드·스펙 키워드 매칭 상위 상품을 검색합니다."""
    docs = fetch_filtered_catalog_docs(category=category, max_budget=max_budget)
    if not docs:
        return []

    # 코퍼스(검색 대상 문서 전체)를 토큰 리스트로 바꿔 BM25 색인을 만든다.
    # BM25 점수: 질의 단어가 문서에 자주 나올수록(TF), 전체 문서에서 드문 단어일수록(IDF) 높다.
    #   → "kr0193"처럼 한 상품에만 있는 토큰이 일치하면 점수가 크게 오른다.
    tokenized_corpus = [tokenize_korean_catalog(doc.page_content) for doc in docs]
    bm25 = BM25Okapi(tokenized_corpus)

    query_tokens = tokenize_korean_catalog(query)  # 질의도 같은 규칙으로 토큰화해야 비교가 맞는다.
    scores = bm25.get_scores(query_tokens)  # 문서마다 점수 1개씩 (docs와 같은 순서)

    # (문서, 점수) 쌍을 점수 높은 순으로 정렬해 상위 top_k개만 반환한다.
    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [(doc, float(score)) for doc, score in ranked[:top_k]]

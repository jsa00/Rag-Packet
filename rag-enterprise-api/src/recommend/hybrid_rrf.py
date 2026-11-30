"""
# hybrid_rrf.py
- rank_bm25 검색 순위와 PGVector 코사인 유사도 검색 순위를 RRF(Reciprocal Rank Fusion) 수식으로
  결합하고 가중치(bm25_weight, vector_weight)를 튜닝

RRF를 쓰는 이유:
  BM25 점수(예: 12.7)와 코사인 유사도(예: 0.82)는 단위가 달라 그대로 더할 수 없다.
  RRF는 점수 대신 "몇 등인지(순위)"만 사용하므로 서로 다른 검색 결과를 공정하게 합칠 수 있다.
  RRF 점수 = Σ 가중치 × 1 / (k + 순위)
"""

from langchain_core.documents import Document
from shared.core.config import settings
from shared.core.vector_store import get_vector_store
from recommend.bm25_retriever import search_bm25_catalog


def search_vector_catalog(
    query: str,
    top_k: int = 8,
    category: str | None = None,
    max_budget: int | None = None,
) -> list[tuple[Document, float]]:
    """PGVector에서 JSONB Pre-filtering(카테고리·예산)과 코사인 유사도 검색을 수행합니다."""
    store = get_vector_store(settings.RECOMMEND_COLLECTION)
    # Pre-filtering 조건 만들기
    # $eq: 같다 (카테고리 = 노트북), $lte: 이하 (가격 <= 예산)
    conditions: list[dict] = []
    if category:
        conditions.append({"category": {"$eq": category}})
    if max_budget is not None:
        conditions.append({"price": {"$lte": max_budget}})

    # 조건이 1개면 그대로, 2개 이상이면 $and로 묶는다. 없으면 필터 없이 전체 검색
    if len(conditions) == 1:
        filter_dict = conditions[0]
    elif len(conditions) > 1:
        filter_dict = {"$and": conditions}
    else:
        filter_dict = None

    # 질의를 임베딩한 뒤 필터를 통과한 상품 중 코사인 유사도 상위 top_k개를 (문서, 0~1 점수)로 반환한다.
    return store.similarity_search_with_relevance_scores(query, k=top_k, filter=filter_dict)


def hybrid_rrf_search(
    keyword_query: str,
    semantic_query: str,
    bm25_weight: float = 0.5,
    vector_weight: float = 0.5,
    rrf_k: int = 60,
    top_k: int = 5,
    category: str | None = None,
    max_budget: int | None = None,
) -> list[dict]:
    """BM25 순위와 PGVector 순위를 가중치 기반 RRF 수식으로 결합합니다."""
    # 최종 top_k보다 넉넉하게(3배) 후보를 가져온다.
    # 한쪽 검색에서만 상위인 상품도 합산 과정에서 역전할 기회를 주기 위함이다.
    pool_size = top_k * 3
    # keyword_query → BM25(정확한 단어 일치), semantic_query → 벡터(의미 유사). 질의를 각각에 맞게 따로 쓴다.
    bm25_hits = search_bm25_catalog(keyword_query, top_k=pool_size, category=category, max_budget=max_budget)
    vector_hits = search_vector_catalog(semantic_query, top_k=pool_size, category=category, max_budget=max_budget)

    # product_id를 키로 두 검색 결과를 한곳에 모으는 장부
    registry: dict[str, dict] = {}

    # BM25 결과 등록: 1위면 0.6 × 1/(60+1), 2위면 0.6 × 1/(60+2) ... (순위가 높을수록 큰 점수)
    for rank, (doc, raw_score) in enumerate(bm25_hits, start=1):
        pid = doc.metadata.get("product_id")
        registry[pid] = {
            "document": doc,
            "bm25_rank": rank,
            "bm25_raw_score": round(raw_score, 4),
            "vector_rank": None,  # 벡터 검색에 안 나오면 None으로 남는다.
            "vector_raw_score": 0.0,
            "rrf_score": bm25_weight * (1.0 / (rrf_k + rank)),
        }

    # 벡터 결과 합산: 이미 BM25에 있던 상품이면 점수를 더하고, 처음 보는 상품이면 새로 등록한다.
    # → 양쪽 검색에서 모두 상위에 오른 상품이 최종 1위가 되기 쉽다.
    for rank, (doc, raw_score) in enumerate(vector_hits, start=1):
        pid = doc.metadata.get("product_id")
        addition = vector_weight * (1.0 / (rrf_k + rank))
        if pid in registry:
            registry[pid]["vector_rank"] = rank
            registry[pid]["vector_raw_score"] = round(float(raw_score), 4)
            registry[pid]["rrf_score"] += addition
        else:
            registry[pid] = {
                "document": doc,
                "bm25_rank": None,
                "bm25_raw_score": 0.0,
                "vector_rank": rank,
                "vector_raw_score": round(float(raw_score), 4),
                "rrf_score": addition,
            }

    # 합산된 RRF 점수 높은 순으로 정렬해 상위 top_k개만 반환한다.
    ranked_items = sorted(registry.values(), key=lambda x: x["rrf_score"], reverse=True)
    for item in ranked_items:
        item["rrf_score"] = round(item["rrf_score"], 6)  # 응답에서 보기 좋게 소수 6자리로 반올림

    return ranked_items[:top_k]

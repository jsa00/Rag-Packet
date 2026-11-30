"""
# router.py
- /v1/recommend/... 프리픽스를 사용하는 1,000개 상품 카탈로그 동기화,
  하이브리드 가중치 실험, 개인화 추천 REST API 라우터
"""

from fastapi import APIRouter
from shared.core.schemas import APIResponse
from recommend.catalog_loader import sync_korean_products
from recommend.hybrid_rrf import hybrid_rrf_search
from recommend.query_rewriter import rewrite_query_from_activity
from recommend.reranker import rerank_and_compress_candidates
from recommend.schemas import (
    CatalogSyncRequest,
    HybridSearchRequest,
    PersonalizedRecommendRequest,
)

router = APIRouter(prefix="/v1/recommend", tags=["[과제 3] 고객 활동 로그 기반 하이브리드 상품 추천"])


@router.post("/catalog/sync", response_model=APIResponse[dict])
def sync_catalog_endpoint(req: CatalogSyncRequest):
    """data/korean_products.json(1,000건)을 배치 단위로 PGVector에 증분 적재합니다."""
    # 1차 호출은 임베딩 1,000건(100건 × 10회)이라 수십 초 걸릴 수 있다.
    data = sync_korean_products(file_path=req.file_path, batch_size=req.batch_size)
    return APIResponse.ok(data=data, message="한국어 상품 카탈로그(1,000건) 동기화가 완료되었습니다.")


@router.post("/search/hybrid", response_model=APIResponse[dict])
def hybrid_search_endpoint(req: HybridSearchRequest):
    """rank_bm25와 PGVector의 가중치 튜닝 및 RRF 결합 순위를 비교합니다."""
    # 가중치 실험용 엔드포인트라 LLM 변환 없이 같은 질의를 BM25와 벡터 검색에 그대로 넣는다.
    results = hybrid_rrf_search(
        keyword_query=req.query,
        semantic_query=req.query,
        bm25_weight=req.bm25_weight,
        vector_weight=req.vector_weight,
        rrf_k=req.rrf_k,
        top_k=req.top_k,
        category=req.category,
    )
    # Document 객체는 JSON으로 바로 보낼 수 없어 필요한 값만 dict로 꺼낸다.
    # bm25_rank·vector_rank를 함께 보여 줘 각 검색에서 몇 등이었는지 비교할 수 있다.
    formatted = [
        {
            "product_id": r["document"].metadata.get("product_id"),
            "model_code": r["document"].metadata.get("model_code"),
            "title": r["document"].metadata.get("title"),
            "price": r["document"].metadata.get("price"),
            "bm25_rank": r["bm25_rank"],
            "vector_rank": r["vector_rank"],
            "rrf_score": r["rrf_score"],
        }
        for r in results
    ]
    return APIResponse.ok(data={"query": req.query, "results": formatted})


@router.post("/personalized", response_model=APIResponse[dict])
def personalized_recommend_endpoint(req: PersonalizedRecommendRequest):
    """고객 활동 로그 기반 Query 변환 -> 하이브리드 RRF -> Re-ranking 추천을 수행합니다."""
    # 1단계: 활동 로그를 보고 BM25용·벡터용 질의를 따로 만든다. (LLM 호출 1회)
    rewritten = rewrite_query_from_activity(req.user_request, req.activity_log)

    # 2단계: 두 질의로 하이브리드 검색. 재정렬할 여유를 두려고 최종 개수의 2배를 후보로 가져온다.
    #        활동 로그의 관심 카테고리·예산으로 Pre-filtering한다.
    candidates = hybrid_rrf_search(
        keyword_query=rewritten.keyword_query,
        semantic_query=rewritten.semantic_query,
        top_k=req.top_k * 2,
        category=req.activity_log.preferred_category,
        max_budget=req.activity_log.max_budget,
    )

    # 3단계: 후보를 고객 요청과 세부 대조해 재정렬하고, 스펙 요약·추천 사유를 붙인다. (LLM 호출 1회)
    recommendations = rerank_and_compress_candidates(
        user_request=req.user_request,
        intent_summary=rewritten.intent_summary,
        hybrid_candidates=candidates,
        top_k=req.top_k,
    )

    return APIResponse.ok(
        data={
            "rewritten_queries": rewritten.model_dump(),  # 변환된 질의도 응답에 담아 과정을 확인할 수 있게 한다.
            "recommendations": recommendations,
        },
        message="고객 활동 로그 기반 하이브리드 상품 추천이 완료되었습니다.",
    )

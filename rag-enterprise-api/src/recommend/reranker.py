"""
# reranker.py
- 1차 하이브리드 검색 후보를 LLM으로 다시 평가해 고객 요청에 맞는 순서로 재정렬(Re-ranking)
- 상품마다 핵심 스펙 1줄 요약(맥락 압축)과 활동 로그·리뷰를 근거로 한 추천 사유 생성

Re-ranking이 필요한 이유:
  1차 검색은 단어 일치·의미 유사도만 보므로 "64GB 램인지, 무게가 가벼운지" 같은 세부 조건까지 따지지 못한다.
  LLM이 후보의 스펙·리뷰를 고객 요청과 하나씩 대조해 순위를 다시 매긴다.
"""

from langchain_core.prompts import ChatPromptTemplate
from shared.core.vector_store import get_llm
from recommend.schemas import RerankOutput

RERANK_PROMPT = """당신은 초개인화 IT·가전 상품 리랭커(Re-ranker) 및 맥락 압축기입니다.
1차 하이브리드 검색으로 추출된 [후보 상품 목록]을 검토하여, [고객 요청 및 구매 의도]에 가장 부합하는 순서로 재정렬하세요.

[수행 규칙]
1. 후보 상품들의 세부 스펙(무게, RAM 용량, GPU, 가격)과 구매자 리뷰가 고객의 요청 조건과 일치하는지 엄격히 대조하세요.
2. compressed_spec에는 해당 상품의 핵심 하드웨어 스펙(무게/CPU/GPU/RAM/저장장치)만 1줄로 깔끔하게 요약하세요.
3. recommend_reason에는 고객의 최근 활동 로그(클릭/검색 이력) 및 실제 구매자 리뷰 내용을 인용하여 왜 이 모델코드 상품이 최적의 선택인지 설득력 있게 작성하세요.
"""


def rerank_and_compress_candidates(
    user_request: str,
    intent_summary: str,
    hybrid_candidates: list[dict],
    top_k: int = 3,
) -> list[dict]:
    """후보 상품을 리랭킹하고 스펙 압축 및 개인화 추천 사유를 생성합니다."""
    if not hybrid_candidates:
        return []  # 후보가 없으면 LLM을 호출하지 않는다.

    # 후보마다 [1], [2]... 번호를 붙여 LLM에게 보여 준다.
    # LLM은 이 번호(doc_index)로 순위를 답하고, 아래에서 번호를 다시 실제 상품으로 되돌린다.
    formatted = []
    for idx, item in enumerate(hybrid_candidates, start=1):
        doc = item["document"]
        meta = doc.metadata
        formatted.append(
            f"[{idx}] 상품명: {meta.get('title')} | 모델코드: {meta.get('model_code')} | "
            f"가격: {meta.get('price'):,}원\n{doc.page_content}"
        )

    prompt = ChatPromptTemplate.from_messages([
        ("system", RERANK_PROMPT),
        (
            "human",
            "[고객 요청]: {user_request}\n"
            "[활동 로그 기반 구매 의도]: {intent_summary}\n\n"  # Query Rewrite 단계에서 만든 의도 요약
            "[후보 상품 목록]\n{candidates_text}",
        ),
    ])
    chain = prompt | get_llm().with_structured_output(RerankOutput)
    reranked: RerankOutput = chain.invoke({
        "user_request": user_request,
        "intent_summary": intent_summary,
        "candidates_text": "\n\n".join(formatted),
    })

    final_items: list[dict] = []
    for sel in reranked.selected_items[:top_k]:  # LLM이 더 많이 골라도 top_k개까지만 사용
        idx = sel.doc_index - 1  # 번호는 1부터, 리스트 인덱스는 0부터
        # LLM이 없는 번호를 낼 수 있어 범위를 검사한다. (엉뚱한 상품이 추천에 섞이는 것 방지)
        if 0 <= idx < len(hybrid_candidates):
            cand = hybrid_candidates[idx]
            meta = cand["document"].metadata
            # 상품 정보는 LLM 답변이 아닌 원래 후보(DB 값)에서 가져온다. LLM이 가격·모델코드를 지어내지 못하게 한다.
            final_items.append({
                "product_id": meta.get("product_id"),
                "model_code": meta.get("model_code"),
                "title": meta.get("title"),
                "brand": meta.get("brand"),
                "category": meta.get("category"),
                "price": meta.get("price"),
                "relevance_score": sel.relevance_score,
                "rrf_score": cand["rrf_score"],  # 1차 검색 점수도 함께 보여 줘 재정렬 전후를 비교할 수 있다.
                "compressed_spec": sel.compressed_spec,
                "recommend_reason": sel.recommend_reason,
            })
    return final_items

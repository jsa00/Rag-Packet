"""
# dataset_builder.py
- Golden QA 평가셋 로드(없으면 기본 문항으로 생성)
- 평가셋 질문을 Baseline(vector_only) / Improved(hybrid_rerank) 파이프라인에 통과시켜
  RAGAS 채점에 필요한 검색 문맥(contexts)과 답변(answer) 수집

두 파이프라인의 차이는 "검색 방식"뿐이고, 답변은 같은 프롬프트로 생성한다.
그래야 지표 차이가 검색 개선 효과를 그대로 보여 준다. (공정한 비교)
"""

import json
from pathlib import Path
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from shared.core.vector_store import get_llm
from evaluation.schemas import EvalQAItem
from recommend.hybrid_rrf import hybrid_rrf_search, search_vector_catalog
from recommend.query_rewriter import rewrite_query_from_activity
from recommend.reranker import rerank_and_compress_candidates
from recommend.schemas import UserActivityLog

EVAL_DATASET_PATH = Path("data/eval_golden_dataset.json")

# korean_products.json 실데이터와 매칭되는 Golden QA 평가셋 (질의 유형별 1문항)
# - exact_keyword: 특정 모델코드를 정확히 찾아야 하는 질문
# - single_hop   : 조건 몇 개(카테고리·스펙·예산)를 한 번에 만족하는 상품 찾기
# - multi_hop    : 사용 상황(케이블 하나로 듀얼 모니터)을 스펙(듀얼 4K 출력)으로 추론해야 하는 질문
# ground_truth는 실제 데이터에서 조건을 모두 만족하는 상품 기준으로 작성한다.
#   QA-002: 50만원 이하 27UQ850V 중 27인치 4K + KVM + 피벗을 모두 갖춘 모델은 KR0002 하나뿐
#           (튜터 원본의 KR0058은 KVM 스위치가 없는 모델이라 정답에서 제외)
DEFAULT_GOLDEN_QA: list[dict] = [
    {
        "question_id": "QA-001",
        "query_type": "exact_keyword",
        "question": "모델코드 16ZD90SP-KR0193 노트북의 정확한 무게, GPU, RAM 용량과 가격을 알려줘",
        "ground_truth": "LG전자 그램 프로 16 (모델코드 16ZD90SP-KR0193, 상품코드 SKU-0193-16ZD90SP)은 무게 1.19kg, 코어 울트라7, RTX4070 8GB, 64GB RAM, 512GB NVMe 스펙을 갖추고 있으며 가격은 1,500,000원이다.",
        "category": "노트북",
        "max_budget": 1800000,
        "activity_keywords": ["16ZD90SP-KR0193", "그램 프로 16 64GB"],
    },
    {
        "question_id": "QA-002",
        "query_type": "single_hop",
        "question": "50만원 이하 예산으로 맥북 연결 및 KVM 스위치, 피벗 스탠드가 지원되는 LG 27인치 4K 모니터 추천해줘",
        "ground_truth": "LG전자 울트라파인 4K UHD (모델코드 27UQ850V-KR0002, 가격 460,000원)는 27인치 4K IPS Black 패널, KVM 스위치 내장, 피벗/엘리베이션 스탠드를 모두 지원하여 50만원 이하 조건에 적합하다.",
        "category": "모니터",
        "max_budget": 500000,
        "activity_keywords": ["27UQ850V-KR0002", "27인치 4K 피벗 모니터"],
    },
    {
        "question_id": "QA-003",
        "query_type": "multi_hop",
        "question": "노트북에 케이블 하나만 꽂아서 듀얼 모니터와 유선랜을 연결할 18포트 확장 칼디짓 TS4 도킹스테이션 추천해줘",
        "ground_truth": "칼디짓 TS4 썬더볼트4 독 라인업(예: TS4-US-AMZ-KR0032, TS4-US-AMZ-KR0064 등)은 18포트 확장, 썬더볼트4/USB4 40Gbps, 90W~98W PD 충전 및 듀얼 4K 60Hz 출력을 지원하여 케이블 하나로 모든 주변기기를 연결할 수 있다.",
        "category": "도킹스테이션",
        "max_budget": 450000,
        "activity_keywords": ["TS4-US-AMZ", "칼디짓 TS4 18포트"],
    },
]

# 두 파이프라인이 공통으로 쓰는 답변 생성 프롬프트
# 문맥에 있는 정보만 쓰게 해서, 답변 품질 차이가 "어떤 문맥을 검색했는가"에서만 나오게 한다.
ANSWER_PROMPT = ChatPromptTemplate.from_template(
    "아래 [상품 문맥]에 있는 정보만 사용하여 질문에 답변하세요. 문맥에 없는 내용은 추측하지 마세요.\n\n"
    "[상품 문맥]\n{context}\n\n[질문]: {question}"
)


def load_or_create_golden_dataset() -> list[EvalQAItem]:
    """Golden QA 데이터셋 JSON 파일을 로드하거나 초기 생성합니다."""
    EVAL_DATASET_PATH.parent.mkdir(exist_ok=True)
    # 파일이 없을 때만 기본 문항으로 만든다. 이미 있으면 파일 내용을 우선한다. (문항을 파일에서 직접 수정 가능)
    if not EVAL_DATASET_PATH.exists():
        EVAL_DATASET_PATH.write_text(
            json.dumps(DEFAULT_GOLDEN_QA, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    raw_list = json.loads(EVAL_DATASET_PATH.read_text(encoding="utf-8"))
    # EvalQAItem으로 검증해서 query_type 오타 같은 잘못된 문항을 미리 걸러 낸다.
    return [EvalQAItem(**item) for item in raw_list]


def _retrieve_hybrid_rerank(item: EvalQAItem, top_k: int) -> list[str]:
    """[Improved] Query Rewrite → 하이브리드 RRF(필터 포함) → Re-ranking 순서로 문맥 검색"""
    # 평가 문항의 검색어·카테고리·예산을 고객 활동 로그 형태로 만들어 3단계 추천 파이프라인을 그대로 재사용한다.
    log = UserActivityLog(
        recent_searches=item.activity_keywords,
        clicked_products=[],
        preferred_category=item.category,
        max_budget=item.max_budget,
    )
    rewritten = rewrite_query_from_activity(item.question, log)
    candidates = hybrid_rrf_search(
        keyword_query=rewritten.keyword_query,
        semantic_query=rewritten.semantic_query,
        bm25_weight=0.6,
        vector_weight=0.4,
        top_k=top_k * 2,  # 재정렬할 여유를 두고 2배수 후보
        category=log.preferred_category,
        max_budget=log.max_budget,
    )
    reranked = rerank_and_compress_candidates(
        user_request=item.question,
        intent_summary=rewritten.intent_summary,
        hybrid_candidates=candidates,
        top_k=top_k,
    )
    # 재정렬 결과(product_id 순서)대로 원래 후보의 본문을 꺼내 문맥으로 쓴다.
    # (RRF 순서의 candidates[:top_k]를 그대로 쓰면 Re-ranking 효과가 지표에 반영되지 않는다.)
    by_id = {c["document"].metadata.get("product_id"): c["document"] for c in candidates}
    contexts = [by_id[r["product_id"]].page_content for r in reranked if r["product_id"] in by_id]
    # 재정렬이 비어 있으면 1차 검색 상위 결과로 대신한다.
    return contexts or [c["document"].page_content for c in candidates[:top_k]]


def collect_pipeline_outputs(pipeline_mode: str, top_k: int = 3) -> list[dict]:
    """평가셋의 각 질문을 지정된 파이프라인에 통과시켜 검색 문맥(contexts)과 생성 답변(answer)을 수집합니다."""
    qa_items = load_or_create_golden_dataset()
    collected: list[dict] = []
    answer_chain = ANSWER_PROMPT | get_llm() | StrOutputParser()  # 응답을 순수 문자열로 받는 답변 생성 체인

    for item in qa_items:
        if pipeline_mode == "vector_only":
            # [Baseline] 활동 로그 변환·BM25·필터 없이 질문 그대로 순수 벡터 검색만 수행
            # 1,000개 중 같은 라인업 파생 모델이 많아 모델코드·조건 구분에 약하다.
            vec_hits = search_vector_catalog(item.question, top_k=top_k)
            contexts = [doc.page_content for doc, _ in vec_hits]
        else:
            contexts = _retrieve_hybrid_rerank(item, top_k)

        answer = answer_chain.invoke({
            "context": "\n\n".join(contexts) if contexts else "검색 결과 없음",
            "question": item.question,
        })

        # RAGAS 채점 입력 1행 (question_id·query_type은 결과 표시용)
        collected.append({
            "question_id": item.question_id,
            "query_type": item.query_type,
            "question": item.question,
            # 문맥이 빈 리스트면 RAGAS가 에러를 내므로 자리표시 문장을 넣는다.
            "contexts": contexts if contexts else ["검색된 문맥 없음"],
            "answer": answer,
            "ground_truth": item.ground_truth,
        })

    return collected

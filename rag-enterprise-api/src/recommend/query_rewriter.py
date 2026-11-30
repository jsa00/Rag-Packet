"""
# query_rewriter.py
- 고객의 현재 요청과 쇼핑 활동 로그를 LLM으로 분석해 하이브리드 검색용 이원화 질의 생성
  (BM25용 keyword_query + 벡터 검색용 semantic_query + 구매 의도 요약)

Query Rewrite가 필요한 이유:
  "출장 잦은데 도커 돌릴 노트북 추천해줘" 같은 자연어 요청에는 모델코드나 스펙이 없어 BM25가 약하다.
  활동 로그(최근 검색·클릭)를 함께 보면 고객이 실제로 보던 모델·스펙을 알 수 있으므로,
  LLM이 이를 검색기마다 알맞은 질의로 다시 써 준다.
"""

from langchain_core.prompts import ChatPromptTemplate
from shared.core.vector_store import get_llm
from recommend.schemas import RewrittenQueryOutput, UserActivityLog

# 검색기 특성에 맞춰 두 질의를 다르게 쓰도록 지시하는 시스템 프롬프트
# - keyword_query: 정확히 일치해야 점수가 나는 BM25용 → 모델코드·스펙 명사만
# - semantic_query: 의미를 비교하는 벡터 검색용 → 사용 상황을 설명하는 문장
REWRITE_PROMPT = """당신은 한국어 IT·가전 이커머스 검색 최적화 AI입니다.
고객의 [현재 요청]과 [최근 쇼핑 활동 로그]를 종합 분석하여 하이브리드 검색기에 투입할 최적의 이원화 질의를 생성하세요.

[작성 규칙]
1. keyword_query: BM25 검색기가 상품명과 스펙에서 정확히 매칭할 수 있도록 활동 로그에 등장한 모델코드(예: 16ZD90SP, GU605MV), 브랜드, 하드웨어 스펙(RTX4060, RTX4070, 32GB, 64GB, 1.19kg 등) 핵심 명사만 공백으로 구분해 작성하세요.
2. semantic_query: PGVector가 상품 설명 및 구매자 리뷰와 의미적으로 매칭할 수 있도록 고객이 원하는 사용 시나리오(예: 외부 미팅 백팩 휴대, 도커 컨테이너 구동, 저소음 코딩 등)를 서술형 문장으로 작성하세요.
"""


def rewrite_query_from_activity(user_request: str, activity_log: UserActivityLog) -> RewrittenQueryOutput:
    """고객 활동 로그를 반영해 검색 질의를 이원화 변환합니다."""
    # human 메시지에 현재 요청과 활동 로그를 항목별로 나눠 넣어 LLM이 각 정보를 구분해 읽게 한다.
    prompt = ChatPromptTemplate.from_messages([
        ("system", REWRITE_PROMPT),
        (
            "human",
            "[현재 요청]: {user_request}\n"
            "[최근 검색어]: {recent_searches}\n"
            "[최근 클릭 상품]: {clicked_products}\n"
            "[관심 카테고리]: {preferred_category}\n"
            "[최대 예산]: {max_budget}원",
        ),
    ])
    # with_structured_output: 응답을 RewrittenQueryOutput 객체(keyword/semantic/intent 3필드)로 받는다.
    chain = prompt | get_llm().with_structured_output(RewrittenQueryOutput)
    return chain.invoke({
        "user_request": user_request,
        # 리스트는 쉼표로 이어 한 줄 문자열로 만든다. 비어 있으면 "" or "없음" → "없음"
        "recent_searches": ", ".join(activity_log.recent_searches) or "없음",
        "clicked_products": ", ".join(activity_log.clicked_products) or "없음",
        "preferred_category": activity_log.preferred_category or "전체",
        "max_budget": activity_log.max_budget or "제한 없음",
    })

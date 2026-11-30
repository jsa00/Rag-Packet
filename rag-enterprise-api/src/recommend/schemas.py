"""
# schemas.py
- data/korean_products.json의 필드 규격
  (product_id, model_code, title, brand, category, price, specs, description, reviews)에
  맞춘 표준 메타데이터 스키마와 요청/응답 DTO를 정의
"""

from pydantic import BaseModel, Field


class KoreanProductMetadata(BaseModel):
    """PGVector JSONB 컬럼에 저장할 korean_products.json 표준 메타데이터 스키마"""

    # 필터 검색(category $eq, price $lte)과 결과 표시에 쓰는 값만 메타데이터로 둔다.
    # specs·description·reviews 같은 긴 텍스트는 page_content(검색 본문)에 넣는다.
    product_id: str = Field(description="상품 고유 SKU (예: SKU-0193-16ZD90SP)")
    model_code: str = Field(description="제조사 세부 모델코드 (예: 16ZD90SP-KR0193)")
    title: str = Field(description="한국어 상품명 전체")
    brand: str = Field(description="브랜드명 (예: LG전자, ASUS, Apple, DELL)")
    category: str = Field(description="카테고리 (예: 노트북, 모니터, 키보드, 마우스, 오디오, 태블릿, 외장SSD, 도킹스테이션)")
    price: int = Field(description="판매 가격 (원)")  # 정수로 저장해야 $lte(이하) 숫자 비교가 동작한다.


class CatalogSyncRequest(BaseModel):
    """카탈로그 동기화 요청 (/v1/recommend/catalog/sync)"""

    file_path: str = Field(default="data/korean_products.json", description="적재할 상품 JSON 파일 경로")
    # 한 번에 임베딩 API로 보낼 문서 수. 1,000건을 한꺼번에 보내면 요청이 너무 커져 타임아웃·한도 초과 위험이 있다.
    batch_size: int = Field(default=100, ge=10, le=500, description="임베딩 API 배치 처리 단위")


class UserActivityLog(BaseModel):
    """고객의 최근 쇼핑 활동 로그"""

    # Query Rewrite 단계에서 LLM이 이 기록을 보고 고객이 실제로 찾는 모델·스펙을 추론한다.
    recent_searches: list[str] = Field(
        default=["16ZD90SP-KR0193", "RTX4070 가벼운 노트북", "64GB 램 랩탑"],
        description="최근 검색 키워드 목록",
    )
    clicked_products: list[str] = Field(
        default=[
            "LG전자 그램 프로 16 [16ZD90SP-KR0193]",
            "ASUS ROG 제피러스 G16 [GU605MV-KR0057]",
        ],
        description="최근 클릭하여 상세페이지를 조회한 상품명 목록",
    )
    preferred_category: str | None = Field(default="노트북", description="관심 카테고리 필터 (선택)")
    max_budget: int | None = Field(default=1800000, description="고객 선호 최대 예산 (원)")


class HybridSearchRequest(BaseModel):
    """하이브리드 검색 가중치 실험 요청 (/v1/recommend/search/hybrid)"""

    query: str = Field(default="16ZD90SP-KR0193 코어 울트라7 64GB 노트북", description="검색 질의")
    category: str | None = Field(default="노트북", description="카테고리 필터 (선택)")
    # 두 가중치로 BM25(키워드 일치)와 벡터(의미 유사)의 영향력을 조절한다. 모델코드 검색은 BM25 쪽을 높게 둔다.
    bm25_weight: float = Field(default=0.6, ge=0.0, le=1.0, description="BM25 가중치")
    vector_weight: float = Field(default=0.4, ge=0.0, le=1.0, description="Vector 가중치")
    # k가 클수록 1위와 10위의 점수 차이가 완만해진다. (한쪽 검색의 1위가 결과를 독식하지 않게 하는 완충값)
    rrf_k: int = Field(default=60, ge=1, le=100, description="RRF 완충 상수 k")
    top_k: int = Field(default=5, ge=1, le=10)


class PersonalizedRecommendRequest(BaseModel):
    """개인화 추천 요청 (/v1/recommend/personalized)"""

    user_request: str = Field(
        default="외부 미팅과 출장이 잦은데 백팩에 넣고 다니면서 도커 컨테이너 여러 개랑 로컬 LLM 돌릴 노트북 추천해줘",
        description="고객의 현재 자연어 요청",
    )
    # default_factory: 요청마다 새 UserActivityLog 객체를 만들어 기본값으로 쓴다.
    activity_log: UserActivityLog = Field(default_factory=UserActivityLog)
    top_k: int = Field(default=3, ge=1, le=5)


# 아래 3개는 LLM의 with_structured_output()에 넘기는 출력 스키마
# LLM은 각 필드의 description을 읽고 무엇을 채울지 판단한다.

class RewrittenQueryOutput(BaseModel):
    """LLM 모델 이원화 Query 변환 스키마"""

    keyword_query: str = Field(description="BM25 검색에 최적화된 모델코드/브랜드/스펙 중심 공백 구분 키워드")
    semantic_query: str = Field(description="PGVector 검색에 최적화된 사용 목적/리뷰 감성 중심 서술형 질의")
    intent_summary: str = Field(description="활동 로그와 현재 요청을 통합한 핵심 구매 의도 1줄 요약")


class RerankedItem(BaseModel):
    """재정렬된 추천 상품 1개"""

    # LLM에게는 상품 전체가 아닌 후보 번호만 받는다. 실제 상품 정보는 번호로 원래 후보에서 다시 꺼낸다.
    doc_index: int = Field(description="후보 상품 번호 (1부터 시작)")
    relevance_score: float = Field(description="고객 구매 의도와의 적합도 점수 (0.0 ~ 1.0)")
    compressed_spec: str = Field(description="원본 스펙과 설명에서 추출한 핵심 요약 (1문장)")
    recommend_reason: str = Field(description="고객 활동 로그 및 리뷰와 연결된 맞춤형 추천 사유")


class RerankOutput(BaseModel):
    """LLM 모델 Re-ranking 및 맥락 압축 출력 스키마"""

    selected_items: list[RerankedItem] = Field(description="적합도 순으로 재정렬된 최종 추천 상품 목록")

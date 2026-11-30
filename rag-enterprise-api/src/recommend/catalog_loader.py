"""
# catalog_loader.py
- 1,000건 규모의 data/korean_products.json 파일을 읽어들여 이미 적재된 product_id는 건너뛰고,
  신규 상품만 100건씩 배치(Batch) 분할하여 PGVector에 적재

증분 적재 흐름:
  1) DB에 이미 저장된 product_id 목록 조회
  2) JSON 상품 중 처음 보는 product_id만 Document로 변환
  3) 100건씩 나눠 임베딩 후 저장 → 같은 파일로 다시 호출하면 1,000건 전부 스킵
"""

import json
from pathlib import Path
from langchain_core.documents import Document
from shared.core.config import settings
from shared.core.exceptions import NotFoundException
from shared.core.logger import get_logger
from shared.core.vector_store import get_raw_db_connection, get_vector_store
from recommend.schemas import KoreanProductMetadata

logger = get_logger(__name__)


def _fetch_existing_product_ids() -> set[str]:
    """PGVector 컬렉션에 이미 저장된 상품 ID(product_id) 집합을 조회합니다."""
    # cmetadata->>'product_id': JSONB 메타데이터에서 product_id 값을 문자열로 꺼낸다.
    query = """
        SELECT e.cmetadata->>'product_id'
        FROM langchain_pg_embedding e
        JOIN langchain_pg_collection c ON e.collection_id = c.uuid
        WHERE c.name = %s
    """
    existing: set[str] = set()
    try:
        # 튜터 코드는 정의되지 않은 get_raw_pg_connection을 호출한다.
        # 그 NameError를 아래 except가 삼켜서 existing이 항상 비고, 재호출해도 스킵이 0건이 되는 버그가 있어 수정했다.
        with get_raw_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (settings.RECOMMEND_COLLECTION,))
                existing = {row[0] for row in cur.fetchall() if row[0]}
    except Exception as exc:
        # 조회 실패 시 "저장된 상품 없음"으로 보고 전체 적재를 진행한다.
        logger.debug("기존 상품 ID 조회 스킵: %s", exc)
    return existing


def _item_to_document(item: dict) -> Document:
    """korean_products.json의 단일 객체를 LangChain Document로 변환합니다."""
    # page_content = 검색 대상 본문
    # BM25는 이 텍스트에서 모델코드·스펙 단어를 찾고, 벡터 검색은 이 텍스트의 의미(설명·리뷰)를 비교한다.
    # 그래서 모델코드부터 리뷰까지 검색에 필요한 정보를 한 덩어리로 모아 둔다.
    page_content = (
        f"[상품코드: {item['product_id']} | 모델코드: {item['model_code']}] {item['title']}\n"
        f"브랜드: {item['brand']} | 카테고리: {item['category']} | 가격: {item['price']:,}원\n"  # :, → 1,500,000 형식
        f"상세스펙: {item['specs']}\n"
        f"상품설명: {item['description']}\n"
        f"구매자리뷰: {item['reviews']}"
    )
    # 메타데이터 = 필터·결과 표시용 구조화 정보 (JSONB로 저장)
    meta = KoreanProductMetadata(
        product_id=item["product_id"],
        model_code=item["model_code"],
        title=item["title"],
        brand=item["brand"],
        category=item["category"],
        price=int(item["price"]),
    )
    return Document(page_content=page_content, metadata=meta.model_dump())


def sync_korean_products(
    file_path: str = "data/korean_products.json",
    batch_size: int = 100,
) -> dict:
    """1,000건의 상품 JSON을 읽어 배치 단위로 PGVector에 증분 적재합니다."""
    path = Path(file_path)
    if not path.exists():
        raise NotFoundException(f"상품 데이터셋 파일을 찾을 수 없습니다: {file_path}")

    raw_items: list[dict] = json.loads(path.read_text(encoding="utf-8"))
    existing_ids = _fetch_existing_product_ids()

    # 이미 저장된 product_id는 건너뛰고 새 상품만 Document로 만든다. (임베딩 API 비용 절약)
    new_docs = [
        _item_to_document(item)
        for item in raw_items
        if item["product_id"] not in existing_ids
    ]
    skipped_count = len(raw_items) - len(new_docs)

    if new_docs:
        store = get_vector_store(settings.RECOMMEND_COLLECTION)
        # range(0, 1000, 100) → 0, 100, 200, ... 900: 100건씩 잘라서 차례로 적재한다.
        for start in range(0, len(new_docs), batch_size):
            batch = new_docs[start : start + batch_size]  # 마지막 배치는 100건보다 적을 수 있다.
            # product_id를 행 ID로 쓰면 같은 상품이 다시 들어와도 새 행이 생기지 않고 덮어써진다. (중복 방지)
            batch_ids = [d.metadata["product_id"] for d in batch]
            # 배치 단위로 임베딩 API를 호출하고 DB에 저장한다.
            store.add_documents(batch, ids=batch_ids)
            logger.info(
                "상품 카탈로그 배치 적재 진행: %d / %d건 완료",
                start + len(batch),
                len(new_docs),
            )

    return {
        "file_path": file_path,
        "total_in_json": len(raw_items),
        "newly_inserted_count": len(new_docs),
        "skipped_existing_count": skipped_count,  # 재호출 시 total_in_json과 같아지면 증분 적재가 정상 동작한 것
    }

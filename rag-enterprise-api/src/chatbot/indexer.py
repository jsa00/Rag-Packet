"""
# indexer.py
- PGVector에 저장된 기존 content_hash를 조회하여 신규 또는 수정된 청크만 임베딩 및 적재(증분 갱신)

증분 적재 흐름:
  1) 문서를 청킹하고 청크마다 SHA-256 해시 계산
  2) DB에 이미 저장된 같은 문서(doc_id)의 해시 목록 조회
  3) 처음 보는 해시를 가진 청크만 골라 임베딩 후 저장 → 같은 문서를 다시 넣으면 전부 스킵
  임베딩은 OpenAI API 호출(=비용)이므로, 바뀌지 않은 청크를 다시 임베딩하지 않는 것이 핵심이다.
"""

from shared.core.config import settings
from shared.core.logger import get_logger
from shared.core.vector_store import get_raw_db_connection, get_vector_store
from chatbot.chunker import split_and_enrich

logger = get_logger(__name__)


def _fetch_existing_hashes(doc_id: str) -> set[str]:
    # langchain_pg_embedding: 청크 본문·벡터·메타데이터(cmetadata)가 저장된 테이블
    # langchain_pg_collection: 컬렉션 이름 목록 (company_policies, product_catalog)
    # cmetadata->>'키': JSONB 컬럼에서 해당 키의 값을 문자열로 꺼내는 PostgreSQL 연산자
    # %s 자리표시자에 값을 따로 넘기면 psycopg가 안전하게 채워 준다. (SQL 인젝션 방지)
    query = """
        SELECT e.cmetadata->>'content_hash'
        FROM langchain_pg_embedding e
        JOIN langchain_pg_collection c ON e.collection_id = c.uuid
        WHERE c.name = %s AND e.cmetadata->>'doc_id' = %s
    """
    existing: set[str] = set()  # set은 "있는지 확인(in)"이 리스트보다 훨씬 빠르다.
    try:
        # with 블록을 벗어나면 커서와 커넥션이 자동으로 닫힌다.
        with get_raw_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (settings.CHATBOT_COLLECTION, doc_id))
                existing = {row[0] for row in cur.fetchall() if row[0]}  # row는 (해시,) 형태의 튜플
    except Exception as exc:
        # 최초 실행 등으로 조회가 실패하면 "저장된 것 없음"으로 보고 전체 적재를 진행한다.
        # 주의: 여기서 에러를 삼키기 때문에 함수 이름 오타 같은 버그도 조용히 묻힐 수 있다.
        logger.debug("기존 해시 조회 스킵: %s", exc)
    return existing


def index_policy_document(
    file_path: str,
    doc_id: str,
    department: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> dict:
    """SHA-256 해시 대조를 통한 PGVector 증분 인덱싱을 수행합니다."""
    chunks = split_and_enrich(file_path, doc_id, department, chunk_size, chunk_overlap)
    existing_hashes = _fetch_existing_hashes(doc_id)

    # 이미 저장된 해시와 겹치지 않는 청크만 남긴다. (신규 문서이거나 내용이 바뀐 청크)
    new_chunks = [c for c in chunks if c.metadata["content_hash"] not in existing_hashes]
    skipped_count = len(chunks) - len(new_chunks)

    if new_chunks:  # 새 청크가 하나도 없으면 임베딩 API를 아예 호출하지 않는다.
        vector_store = get_vector_store(settings.CHATBOT_COLLECTION)
        # 커스텀 ID: 문서ID_청크순번_해시앞8자리 (예: hr_policy_2026_0_3f2a9c1b)
        # 같은 청크는 항상 같은 ID가 되므로, 혹시 다시 들어와도 새 행이 생기지 않고 덮어써진다. (중복 적재 방지)
        custom_ids = [f"{doc_id}_{c.metadata['chunk_index']}_{c.metadata['content_hash'][:8]}" for c in new_chunks]
        # add_documents: 청크 본문을 임베딩 모델로 벡터화한 뒤 본문·벡터·메타데이터를 한 행씩 저장한다.
        vector_store.add_documents(new_chunks, ids=custom_ids)
        logger.info("[%s] 신규 청크 %d건 적재 완료 (스킵: %d건)", doc_id, len(new_chunks), skipped_count)

    return {
        "doc_id": doc_id,
        "department": department,
        "total_chunks": len(chunks),
        "inserted_chunks": len(new_chunks),
        "skipped_chunks": skipped_count,  # 재호출 시 total_chunks와 같아지면 증분 적재가 정상 동작한 것
    }

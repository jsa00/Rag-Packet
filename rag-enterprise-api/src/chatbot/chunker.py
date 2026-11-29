"""
# chunker.py
- 문서를 로딩하고 청킹 파라미터(chunk_size, chunk_overlap)에 따른 분할 결과 비교
- 각 청크에 메타데이터와 SHA-256 해시 부여

청킹이 필요한 이유:
  문서 전체를 통째로 임베딩하면 여러 주제가 한 벡터에 섞여 검색 정확도가 떨어진다.
  적당한 크기로 잘라 두면 질문과 관련된 조각만 정확히 찾아 LLM에게 넘길 수 있다.
"""

import hashlib
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from shared.core.exceptions import NotFoundException
from shared.core.logger import get_logger
from chatbot.schemas import PolicyMetadata

logger = get_logger(__name__)


def compute_sha256(text: str) -> str:
    # 같은 텍스트는 항상 같은 64자리 해시가 나오고, 한 글자만 달라도 완전히 다른 해시가 나온다.
    # 그래서 해시만 비교해도 "이 청크가 이미 저장돼 있는지, 내용이 바뀌었는지" 판별할 수 있다.
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_document(file_path: str) -> list[Document]:
    path = Path(file_path)  # 상대 경로는 서버 실행 위치(rag-enterprise-api) 기준
    if not path.exists():
        # 공통 예외 핸들러가 잡아서 404 + APIResponse.fail로 응답한다.
        raise NotFoundException(f"지정한 문서 파일을 찾을 수 없습니다: {file_path}")
    # PDF는 페이지마다 Document 1개(metadata에 page 번호 포함), txt는 파일 전체가 Document 1개로 로드된다.
    loader = PyPDFLoader(str(path)) if path.suffix.lower() == ".pdf" else TextLoader(str(path), encoding="utf-8")
    return loader.load()


def preview_chunking(file_path: str, small_size: int, large_size: int, overlap: int) -> dict:
    """청킹 사이즈에 따른 분할 품질 차이를 비교합니다."""
    raw_docs = load_document(file_path)
    # 계층적 구분자: 앞에서부터 차례로 시도한다.
    # 문단(\n\n)으로 잘라 보고, 그래도 chunk_size보다 크면 줄(\n) → 문장(". ") → 단어(" ") → 글자("") 순으로 더 잘게 자른다.
    # 덕분에 가능한 한 의미 단위(조항, 문장)가 깨지지 않게 잘린다.
    seps = ["\n\n", "\n", ". ", " ", ""]

    # 작은 청크: 내용이 촘촘해 검색이 정밀하지만 문맥이 끊길 수 있다.
    # overlap이 청크 크기에 비해 너무 크면 중복이 심해지므로 최대 20자로 제한한다.
    small_chunks = RecursiveCharacterTextSplitter(
        chunk_size=small_size, chunk_overlap=min(20, overlap), separators=seps
    ).split_documents(raw_docs)

    # 큰 청크: 문맥은 풍부하지만 질문과 무관한 내용이 함께 섞일 수 있다.
    large_chunks = RecursiveCharacterTextSplitter(
        chunk_size=large_size, chunk_overlap=overlap, separators=seps
    ).split_documents(raw_docs)

    # 두 전략의 청크 수와 첫 번째 청크 내용을 나란히 보여 준다. (청크가 없으면 빈 문자열)
    return {
        "small_strategy": {"chunk_size": small_size, "count": len(small_chunks), "sample": small_chunks[0].page_content if small_chunks else ""},
        "large_strategy": {"chunk_size": large_size, "count": len(large_chunks), "sample": large_chunks[0].page_content if large_chunks else ""},
    }


def split_and_enrich(file_path: str, doc_id: str, department: str, chunk_size: int, chunk_overlap: int) -> list[Document]:
    """문서를 재귀적으로 청킹하고 표준 메타데이터를 주입합니다."""
    raw_docs = load_document(file_path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)
    enriched: list[Document] = []

    for idx, chunk in enumerate(chunks):
        text = chunk.page_content.strip()  # 앞뒤 공백·줄바꿈 제거 (공백 차이로 해시가 달라지는 것 방지)
        if not text:
            continue  # 공백만 남은 청크는 저장할 가치가 없어 건너뛴다.
        # Pydantic 스키마로 한 번 만들어서 필드 누락·타입 오류를 미리 걸러 낸다.
        meta = PolicyMetadata(
            doc_id=doc_id,
            department=department,
            # PyPDFLoader의 page는 0부터 시작하므로 사람이 읽는 페이지 번호로 +1, txt는 page가 없어 1페이지
            page=chunk.metadata.get("page", 0) + 1,
            chunk_index=idx,
            content_hash=compute_sha256(text),
        )
        # model_dump()로 딕셔너리로 바꿔서 Document 메타데이터에 넣는다. (PGVector가 JSONB로 저장)
        enriched.append(Document(page_content=text, metadata=meta.model_dump()))

    return enriched

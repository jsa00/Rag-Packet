"""
# router.py
- /v1/chatbot/... 프리픽스를 사용하는 사내 규정 챗봇 REST API 라우터
- 라우터는 요청을 받아 서비스 함수(chunker·indexer·generator)를 호출하고 APIResponse.ok로 감싸 응답하는 역할만 한다.
"""

from fastapi import APIRouter
from shared.core.schemas import APIResponse
from chatbot.chunker import preview_chunking
from chatbot.generator import ask_policy_chatbot
from chatbot.indexer import index_policy_document
from chatbot.schemas import (
    ChatbotAskRequest,
    ChunkPreviewRequest,
    IndexDocumentRequest,
)

# prefix: 이 라우터의 모든 경로 앞에 /v1/chatbot이 붙는다. (예: /chunks/preview → /v1/chatbot/chunks/preview)
# tags: Swagger(/docs) 화면에서 엔드포인트를 묶어 보여 줄 그룹 이름
router = APIRouter(prefix="/v1/chatbot", tags=["[과제 2] 사내 규정 챗봇"])

# response_model=APIResponse[dict]: 응답이 APIResponse 형식이고 data가 dict임을 FastAPI에 알려 준다.
# Swagger 문서에 응답 예시가 표시되고, 반환값도 이 형식으로 검증된다.
# 요청 body는 함수 인자의 타입(Pydantic 모델)을 보고 FastAPI가 자동으로 검증·변환해서 넘겨 준다.
# async가 아닌 일반 def라서 FastAPI가 별도 스레드에서 실행한다. (LangChain 동기 호출이 서버 전체를 멈추지 않게 함)


@router.post("/chunks/preview", response_model=APIResponse[dict])
def preview_chunks_endpoint(req: ChunkPreviewRequest):
    """청킹 사이즈 전략별 분할 결과를 비교합니다."""
    data = preview_chunking(req.file_path, req.small_chunk_size, req.large_chunk_size, req.chunk_overlap)
    return APIResponse.ok(data=data, message="청킹 전략 비교 실험이 완료되었습니다.")


@router.post("/documents/index", response_model=APIResponse[dict])
def index_document_endpoint(req: IndexDocumentRequest):
    """문서를 청킹하고 SHA-256 해시 기반으로 PGVector에 증분 적재합니다."""
    data = index_policy_document(req.file_path, req.doc_id, req.department, req.chunk_size, req.chunk_overlap)
    return APIResponse.ok(data=data, message="사내 규정 문서 증분 인덱싱이 완료되었습니다.")


@router.post("/ask", response_model=APIResponse[dict])
def ask_chatbot_endpoint(req: ChatbotAskRequest):
    """부서 필터링 검색 및 출처 표기 기반 답변을 생성합니다."""
    data = ask_policy_chatbot(req.question, req.department, req.top_k, req.score_threshold)
    return APIResponse.ok(data=data, message="사내 규정 질의응답 생성이 완료되었습니다.")

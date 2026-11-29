"""
# generator.py
- 검색된 문맥에 번호([1], [2])를 부여하고, get_llm()의 with_structured_output(CitedAnswerOutput)을 통해 인라인 인용 및 검증된 출처 목록 생성

RAG(Retrieval-Augmented Generation) 흐름:
  1) 검색(Retrieval): 질문과 관련된 규정 청크를 DB에서 찾는다.
  2) 증강(Augmented): 찾은 청크를 번호를 붙여 프롬프트에 끼워 넣는다.
  3) 생성(Generation): LLM이 그 문맥만 근거로 답변과 인용 번호를 만든다.
  LLM이 원래 모르는 사내 규정도, 근거 문서를 함께 주면 정확하게 답할 수 있다.
"""

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from shared.core.logger import get_logger
from shared.core.vector_store import get_llm
from chatbot.retriever import retrieve_policy_chunks
from chatbot.schemas import CitedAnswerOutput

logger = get_logger(__name__)

# 시스템 프롬프트: LLM의 역할과 지켜야 할 규칙
# {context} 자리에는 실행 시 번호 붙인 검색 결과가 채워진다.
# "문맥에 있는 사실만" + "근거 없으면 모른다고 답하기" 규칙으로 환각(지어낸 답변)을 막는다.
SYSTEM_PROMPT = """당신은 사내 규정을 안내하는 AI 어시스턴트입니다.
반드시 아래 제공된 [참고 규정 문맥]에 포함된 사실만을 근거로 답변하세요.

[작성 규칙]
1. 문맥에 근거가 전혀 없다면 추측하지 말고 answer에 "제공된 사내 규정에서 관련 내용을 찾을 수 없습니다."라고 작성하고 cited_numbers는 빈 리스트([])로 반환하세요.
2. 답변 문장 끝에는 반드시 근거가 된 문맥 번호(예: [1], [2])를 표기하세요.
3. 실제 인용한 문맥 번호만 cited_numbers에 정수로 포함하세요.

[참고 규정 문맥]
{context}
"""


def _format_numbered_context(docs: list[Document]) -> str:
    # 검색된 청크마다 [1], [2]... 번호와 출처 정보를 머리말로 붙인다.
    # LLM은 이 번호로 인용하고, 아래 후처리에서 번호를 다시 문서로 되돌려 출처를 만든다.
    # 출력 예:
    #   [1] 문서ID: hr_policy_2026 | 부서: 인사팀 | 페이지: 1p
    #   제2조(재택근무) ...
    blocks = []
    for idx, doc in enumerate(docs, start=1):  # start=1: 사람이 읽기 쉽게 번호를 1부터 시작
        meta = doc.metadata
        header = f"[{idx}] 문서ID: {meta.get('doc_id')} | 부서: {meta.get('department')} | 페이지: {meta.get('page')}p"
        blocks.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)  # 청크 사이를 구분선으로 나눠 LLM이 경계를 헷갈리지 않게 한다.


def ask_policy_chatbot(
    question: str,
    department: str | None = None,
    top_k: int = 4,
    score_threshold: float = 0.35,
) -> dict:
    """검색 -> 문맥 주입 -> LLM 모델 구조화 생성 -> 출처 후처리를 수행합니다."""
    docs = retrieve_policy_chunks(question, department, top_k, score_threshold)
    if not docs:
        # 근거가 하나도 없으면 LLM을 부르지 않고 바로 고정 문구를 돌려준다.
        # API 비용을 아끼고, 근거 없이 LLM이 답을 지어낼 가능성 자체를 없앤다.
        return {
            "question": question,
            "answer": "제공된 사내 규정에서 관련 내용을 찾을 수 없습니다.",
            "citations": [],
            "retrieved_count": 0,
        }

    # system 메시지(규칙 + 문맥)와 human 메시지(사용자 질문)로 구성된 프롬프트 틀
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])
    # with_structured_output: LLM 응답을 문자열이 아닌 CitedAnswerOutput 객체로 받는다.
    # 직접 JSON 문자열을 파싱할 필요가 없고, 필드 타입도 자동으로 검증된다.
    structured_llm = get_llm().with_structured_output(CitedAnswerOutput)
    # | (파이프): 왼쪽 결과를 오른쪽 입력으로 넘기는 LangChain 체인 문법 (프롬프트 완성 → LLM 호출)
    chain = prompt | structured_llm

    # invoke에 넘긴 딕셔너리의 키가 프롬프트의 {context}, {question} 자리에 채워진다.
    result: CitedAnswerOutput = chain.invoke({
        "context": _format_numbered_context(docs),
        "question": question,
    })

    # 후처리 - LLM이 실제 인용했다고 밝힌 번호(cited_numbers)에 해당하는 문서 메타데이터만 매핑
    # 검색된 문서를 전부 출처로 내보내지 않고, 답변에 실제로 쓰인 것만 보여 준다.
    citations = []
    for num in result.cited_numbers:
        # LLM이 존재하지 않는 번호(예: 문서 3개인데 [5])를 낼 수도 있어 범위를 검사한다.
        if 1 <= num <= len(docs):
            meta = docs[num - 1].metadata  # 번호는 1부터, 리스트 인덱스는 0부터라 -1
            citations.append({
                "ref_number": num,
                "doc_id": meta.get("doc_id"),
                "department": meta.get("department"),
                "page": meta.get("page"),
            })

    return {
        "question": question,
        "answer": result.answer,
        "citations": citations,
        "retrieved_count": len(docs),
    }

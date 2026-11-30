"""
# metrics_runner.py
- get_llm()과 임베딩 모델을 RAGAS 래퍼(LangchainLLMWrapper, LangchainEmbeddingsWrapper)로 연결하여 4대 핵심 지표를 측정

RAGAS 4대 지표 (모두 0~1, 1에 가까울수록 좋음, LLM이 채점하는 LLM-as-a-Judge 방식):
  - context_precision : 검색된 문맥 중 정답에 필요한 문맥이 위쪽 순위에 있는가 (검색 정밀도)
  - context_recall    : 정답(ground_truth)에 필요한 정보가 검색된 문맥에 빠짐없이 들어 있는가 (검색 재현율)
  - faithfulness      : 답변의 주장들이 검색된 문맥으로 뒷받침되는가 (환각 여부)
  - answer_relevancy  : 답변이 질문에 얼마나 직접적으로 답하는가 (질문 적합도)
"""

import math
import sys
import types

# [호환성 패치] langchain-community 1.x에서 제거된 vertexai 모듈을 ragas가 참조할 때 발생하는 에러 방지
# 현재 설치 버전(ragas 0.4.4 + langchain-community 0.4.2)에서는 없어도 import되지만, 버전이 바뀌어도 안전하도록 둔다.
if "langchain_community.chat_models.vertexai" not in sys.modules:
    _vertexai_stub = types.ModuleType("langchain_community.chat_models.vertexai")
    _vertexai_stub.ChatVertexAI = type("ChatVertexAI", (), {})  # type: ignore[attr-defined]
    sys.modules["langchain_community.chat_models.vertexai"] = _vertexai_stub

from datasets import Dataset
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from shared.core.vector_store import get_embeddings, get_llm

METRIC_NAMES = ["context_precision", "context_recall", "faithfulness", "answer_relevancy"]


def _safe_score(value) -> float:
    """지표 값을 0~1 float로 정리 (측정 실패로 생긴 None·NaN은 0.0)

    raise_exceptions=False라서 채점 중 에러가 나면 RAGAS는 예외 대신 NaN을 넣는다.
    NaN은 `NaN or 0.0`으로 걸러지지 않고(NaN은 참으로 판정됨), 비교 연산(NaN < 0.7)도 항상 False라서
    그대로 두면 응답에는 null이 나가고 실패 진단은 PASS로 잘못 판정된다. 그래서 0.0으로 바꿔 "측정 실패 = 최저점"으로 다룬다.
    """
    if value is None:
        return 0.0
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if math.isnan(score) else round(score, 4)


def run_ragas_metrics(collected_samples: list[dict]) -> list[dict]:
    """RAGAS 4대 핵심 지표를 측정하여 샘플별 점수를 반환합니다."""
    # RAGAS가 읽는 HuggingFace Dataset. 컬럼 이름이 정확히 이 4개여야 RAGAS가 각 지표에 맞게 꺼내 쓴다.
    # contexts는 문항마다 "문자열 리스트"(검색된 문서 여러 개)여야 한다.
    ragas_dataset = Dataset.from_dict({
        "question": [s["question"] for s in collected_samples],
        "contexts": [s["contexts"] for s in collected_samples],
        "answer": [s["answer"] for s in collected_samples],
        "ground_truth": [s["ground_truth"] for s in collected_samples],
    })

    # 채점관 LLM·임베딩: LangChain 모델을 RAGAS가 쓸 수 있는 형태로 감싼다.
    # bypass_temperature=True: RAGAS는 채점 시 temperature를 0.01·0.3으로 바꿔 호출하는데,
    #   추론 모델(gpt-6-luna)은 기본값(1)만 허용해 400 에러가 나고 지표가 전부 NaN이 된다. 그래서 temperature 변경을 건너뛴다.
    #   대신 채점이 temperature 1로 돌아 실행할 때마다 점수가 조금씩 흔들릴 수 있다.
    evaluator_llm = LangchainLLMWrapper(get_llm(), bypass_temperature=True)
    evaluator_embeddings = LangchainEmbeddingsWrapper(get_embeddings())  # answer_relevancy 계산에 사용

    metrics = [
        context_precision,
        context_recall,
        faithfulness,
        answer_relevancy,
    ]

    # 문항 수 × 지표 수만큼 LLM 채점이 병렬로 실행된다. (3문항이면 12개 작업)
    # raise_exceptions=False: 일부 채점이 실패해도 전체를 멈추지 않고 해당 칸만 NaN으로 남긴다.
    eval_result = evaluate(
        dataset=ragas_dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        raise_exceptions=False,
    )

    # 결과를 표(pandas DataFrame)로 바꾸면 행 = 문항, 열 = 지표 이름이 된다.
    scores_df = eval_result.to_pandas()
    enriched_results: list[dict] = []

    for idx, sample in enumerate(collected_samples):
        row = scores_df.iloc[idx]  # 입력 순서와 같은 순서의 행
        enriched_results.append({
            **sample,  # 원래 수집 정보(질문·문맥·답변 등)에 지표 점수를 덧붙인다.
            **{name: _safe_score(row.get(name)) for name in METRIC_NAMES},
        })

    return enriched_results

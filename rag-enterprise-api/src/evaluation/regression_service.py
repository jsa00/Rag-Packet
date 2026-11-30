"""
# regression_service.py
- 단일 파이프라인 평가(수집 → RAGAS 측정 → 실패 진단)와
  Baseline(vector_only) 대비 Improved(hybrid_rerank) 회귀 검증 리포트 생성

회귀 검증(Regression Test):
  파이프라인을 바꾼 뒤 품질이 "이전보다 나빠지지 않았는지" 숫자로 확인하는 절차
  지표별 개선 폭(delta)이 허용 오차(-0.02) 이상이면 통과로 본다.
"""

from evaluation.dataset_builder import collect_pipeline_outputs
from evaluation.failure_analyzer import diagnose_sample_failure
from evaluation.metrics_runner import METRIC_NAMES, run_ragas_metrics

# 채점 LLM의 미세한 흔들림까지 실패로 보지 않도록 허용하는 하락 폭
REGRESSION_TOLERANCE = -0.02


def _summarize_averages(results: list[dict]) -> dict[str, float]:
    # 문항별 지표를 평균 내 파이프라인 전체 점수 하나로 요약한다.
    count = len(results) or 1  # 문항이 0개일 때 0으로 나누는 에러 방지
    return {name: round(sum(r[name] for r in results) / count, 4) for name in METRIC_NAMES}


def evaluate_single_pipeline(pipeline_mode: str, threshold: float = 0.7) -> dict:
    """단일 파이프라인의 RAGAS 평가 및 실패 원인 진단을 수행합니다."""
    samples = collect_pipeline_outputs(pipeline_mode=pipeline_mode)  # 1) 문맥·답변 수집
    scored = run_ragas_metrics(samples)  # 2) 4대 지표 채점
    diagnosed = [diagnose_sample_failure(s, threshold=threshold).model_dump() for s in scored]  # 3) 문항별 진단

    return {
        "pipeline_mode": pipeline_mode,
        "average_metrics": _summarize_averages(scored),
        "sample_details": diagnosed,
    }


def run_regression_comparison(top_k: int = 3) -> dict:
    """Baseline(vector_only) 대비 Improved(hybrid_rerank)의 성능 향상을 비교 검증합니다."""
    # 같은 평가셋으로 두 파이프라인을 각각 실행하고 채점한다. (LLM 호출이 많아 수 분 걸릴 수 있다.)
    base_samples = collect_pipeline_outputs("vector_only", top_k=top_k)
    hybrid_samples = collect_pipeline_outputs("hybrid_rerank", top_k=top_k)

    base_scored = run_ragas_metrics(base_samples)
    hybrid_scored = run_ragas_metrics(hybrid_samples)

    base_avg = _summarize_averages(base_scored)
    hybrid_avg = _summarize_averages(hybrid_scored)

    # 개선 폭 = Improved - Baseline (양수면 좋아짐, 음수면 나빠짐)
    improvement_delta = {
        metric: round(hybrid_avg[metric] - base_avg[metric], 4)
        for metric in base_avg
    }

    return {
        "baseline_vector_only": base_avg,
        "improved_hybrid_rerank": hybrid_avg,
        "improvement_delta": improvement_delta,
        # 4개 지표 모두 허용 오차 이상이어야 통과 (하나라도 크게 떨어지면 회귀 발생)
        "regression_passed": all(delta >= REGRESSION_TOLERANCE for delta in improvement_delta.values()),
    }

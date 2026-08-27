"""
Run FinQ-AI evaluation dataset and record results in MLflow.

Usage:

    PYTHONPATH=. python evals/run_evals.py

Optional:

    MLFLOW_TRACKING_URI=sqlite:///./mlflow.db \
    PYTHONPATH=. python evals/run_evals.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any


# =============================================================================
# Project imports
# =============================================================================

from ai_core.orchestration.langgraph_workflow import run_analysis
from ai_core.observability.mlflow_tracing import (
    initialize as initialize_mlflow,
)

try:
    import mlflow
except Exception:
    mlflow = None


from evaluators import evaluate_case


# =============================================================================
# Paths
# =============================================================================

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = Path(__file__).resolve().parent / "dataset.json"


# =============================================================================
# Configuration
# =============================================================================

EXPERIMENT_NAME = os.getenv(
    "MLFLOW_EXPERIMENT",
    "FinQ-AI",
)


# =============================================================================
# Dataset
# =============================================================================


def load_dataset() -> list[dict[str, Any]]:
    with DATASET_PATH.open(
        "r",
        encoding="utf-8",
    ) as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(
            "Evaluation dataset must contain a JSON list."
        )

    return data


# =============================================================================
# MLflow helpers
# =============================================================================


def initialize_evaluation_mlflow() -> bool:
    if mlflow is None:
        print(
            "MLflow is not available. "
            "Evaluation will continue without MLflow."
        )
        return False

    if not initialize_mlflow():
        print(
            "MLflow initialization failed. "
            "Evaluation will continue without MLflow."
        )
        return False

    return True


def log_evaluation_to_mlflow(
    case: dict[str, Any],
    result: dict[str, Any],
    evaluation: dict[str, Any],
    elapsed: float,
) -> None:
    """
    Store one evaluation as an MLflow trace.

    The production workflow already creates its own traces. This creates a
    separate evaluation span containing the evaluation metadata and scores.
    """

    if mlflow is None:
        return

    try:
        with mlflow.start_span(
            name=f"eval.{case.get('id', 'unknown')}",
            span_type="EVALUATOR",
        ) as span:

            span.set_inputs(
                {
                    "case_id": case.get("id"),
                    "query": case.get("query"),
                    "expected_ticker": case.get(
                        "expected_ticker"
                    ),
                }
            )

            span.set_outputs(
                {
                    "actual_ticker": result.get("ticker"),
                    "overall_score": evaluation.get(
                        "overall_score"
                    ),
                    "passed": evaluation.get("passed"),
                    "evaluation": evaluation,
                }
            )

            span.set_attribute(
                "eval.case_id",
                str(case.get("id", "")),
            )

            span.set_attribute(
                "eval.expected_ticker",
                str(case.get("expected_ticker", "")),
            )

            span.set_attribute(
                "eval.actual_ticker",
                str(result.get("ticker", "")),
            )

            span.set_attribute(
                "eval.score",
                float(
                    evaluation.get(
                        "overall_score",
                        0.0,
                    )
                ),
            )

            span.set_attribute(
                "eval.passed",
                bool(
                    evaluation.get(
                        "passed",
                        False,
                    )
                ),
            )

            span.set_attribute(
                "eval.elapsed_seconds",
                round(elapsed, 3),
            )

            for item in evaluation.get(
                "evaluations",
                [],
            ):
                name = item.get("name")

                if not name:
                    continue

                score = item.get("score")

                if isinstance(
                    score,
                    (int, float),
                ):
                    span.set_attribute(
                        f"eval.{name}.score",
                        float(score),
                    )

                span.set_attribute(
                    f"eval.{name}.passed",
                    bool(
                        item.get(
                            "passed",
                            False,
                        )
                    ),
                )

    except Exception as exc:
        print(
            f"[MLFLOW] Could not log evaluation: {exc}"
        )


# =============================================================================
# Result snapshot
# =============================================================================


def build_result_snapshot(
    result: dict[str, Any],
) -> dict[str, Any]:
    """
    Preserve the important FinQ-AI workflow state in results.json.

    This is intentionally a local evaluation artifact. It allows failed
    evaluation cases to be diagnosed without rerunning the LLM workflow.
    """

    return {
        "ticker": result.get("ticker"),
        "ticker_resolution": result.get(
            "ticker_resolution"
        ),
        "completed_agents": result.get(
            "completed_agents",
            [],
        ),
        "data_quality_score": result.get(
            "data_quality_score"
        ),
        "research_findings": result.get(
            "research_findings",
            {},
        ),
        "sentiment_analysis": result.get(
            "sentiment_analysis",
            {},
        ),
        "anomaly_results": result.get(
            "anomaly_results",
            {},
        ),
        "final_report": result.get(
            "final_report",
            {},
        ),
        "error_log": result.get(
            "error_log",
            [],
        ),
    }


# =============================================================================
# Pretty printing
# =============================================================================


def print_case_result(
    evaluation: dict[str, Any],
) -> None:

    print()
    print("=" * 80)

    print(
        f"CASE: {evaluation.get('case_id')}"
    )

    print(
        f"QUERY: {evaluation.get('query')}"
    )

    print(
        f"EXPECTED TICKER: "
        f"{evaluation.get('expected_ticker')}"
    )

    print(
        f"ACTUAL TICKER: "
        f"{evaluation.get('actual_ticker')}"
    )

    print(
        f"SCORE: "
        f"{evaluation.get('overall_score'):.4f}"
    )

    print(
        f"PASSED: "
        f"{evaluation.get('passed')}"
    )

    print("-" * 80)

    for item in evaluation.get(
        "evaluations",
        [],
    ):

        print(
            f"{item.get('name'):35} "
            f"score={item.get('score'):.2f} "
            f"passed={item.get('passed')}"
        )

        if item.get("missing"):
            print(
                f"  missing: {item.get('missing')}"
            )

        if item.get("unexpected"):
            print(
                f"  unexpected: "
                f"{item.get('unexpected')}"
            )

        if item.get("flags"):
            print(
                f"  flags: {item.get('flags')}"
            )

        if item.get("errors"):
            print(
                f"  errors: {item.get('errors')}"
            )

        if item.get("matches"):
            print(
                f"  matches: {item.get('matches')}"
            )


# =============================================================================
# Main
# =============================================================================


def main() -> int:

    print("=" * 80)
    print("FINQ-AI EVALUATION")
    print("=" * 80)

    print(
        f"Dataset: {DATASET_PATH}"
    )

    print(
        f"MLflow tracking URI: "
        f"{os.getenv('MLFLOW_TRACKING_URI', 'sqlite:///./mlflow.db')}"
    )

    dataset = load_dataset()

    print(
        f"Loaded {len(dataset)} evaluation cases."
    )

    mlflow_enabled = (
        initialize_evaluation_mlflow()
    )

    all_results: list[dict[str, Any]] = []

    # =========================================================================
    # Run evaluation cases
    # =========================================================================

    for index, case in enumerate(
        dataset,
        start=1,
    ):

        case_id = case.get(
            "id",
            f"case_{index}",
        )

        print()
        print(
            f"[{index}/{len(dataset)}] "
            f"Running {case_id}..."
        )

        query = case.get(
            "query",
            "",
        )

        symbols = case.get(
            "symbols",
            [],
        )

        started = time.monotonic()

        try:

            result = run_analysis(
                query=query,
                symbols=symbols,
                thread_id=f"eval-{case_id}",
            )

            elapsed = (
                time.monotonic()
                - started
            )

            evaluation = evaluate_case(
                case,
                result,
            )

            evaluation["elapsed_seconds"] = round(
                elapsed,
                3,
            )

            # Keep the complete state that was evaluated.
            evaluation["actual_state"] = (
                build_result_snapshot(result)
            )

            all_results.append(
                evaluation
            )

            print_case_result(
                evaluation
            )

            if mlflow_enabled:
                log_evaluation_to_mlflow(
                    case=case,
                    result=result,
                    evaluation=evaluation,
                    elapsed=elapsed,
                )

        except Exception as exc:

            elapsed = (
                time.monotonic()
                - started
            )

            print(
                f"ERROR running {case_id}: {exc}"
            )

            failure = {
                "case_id": case_id,
                "query": query,
                "expected_ticker": case.get(
                    "expected_ticker"
                ),
                "actual_ticker": "",
                "overall_score": 0.0,
                "passed": False,
                "elapsed_seconds": round(
                    elapsed,
                    3,
                ),
                "evaluations": [
                    {
                        "name": "execution",
                        "score": 0.0,
                        "passed": False,
                        "error": str(exc),
                    }
                ],
                "actual_state": {},
            }

            all_results.append(
                failure
            )

    # =========================================================================
    # Aggregate results
    # =========================================================================

    scores = [
        float(
            result.get(
                "overall_score",
                0.0,
            )
        )
        for result in all_results
    ]

    passed_count = sum(
        1
        for result in all_results
        if result.get("passed")
    )

    average_score = (
        sum(scores) / len(scores)
        if scores
        else 0.0
    )

    print()
    print("=" * 80)
    print("EVALUATION SUMMARY")
    print("=" * 80)

    print(
        f"Cases:          {len(all_results)}"
    )

    print(
        f"Passed:         {passed_count}"
    )

    print(
        f"Failed:         "
        f"{len(all_results) - passed_count}"
    )

    print(
        f"Pass rate:      "
        f"{(passed_count / len(all_results) * 100):.2f}%"
        if all_results
        else "Pass rate:      0.00%"
    )

    print(
        f"Average score:  "
        f"{average_score:.4f}"
    )

    print(
        f"MLflow logging: "
        f"{'enabled' if mlflow_enabled else 'disabled'}"
    )

    print("=" * 80)

    # =========================================================================
    # Save local JSON result
    # =========================================================================

    output_path = (
        Path(__file__).resolve().parent
        / "results.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            {
                "experiment": EXPERIMENT_NAME,
                "cases": all_results,
                "summary": {
                    "total": len(all_results),
                    "passed": passed_count,
                    "failed": (
                        len(all_results)
                        - passed_count
                    ),
                    "pass_rate": (
                        passed_count / len(all_results)
                        if all_results
                        else 0.0
                    ),
                    "average_score": average_score,
                },
            },
            f,
            indent=2,
            default=str,
        )

    print(
        f"\nResults written to: {output_path}"
    )

    return (
        0
        if passed_count == len(all_results)
        else 1
    )


if __name__ == "__main__":
    sys.exit(main())
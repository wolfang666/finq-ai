"""FinQ-AI V2 evaluation: agentic trajectory + 120B LLM judge.

This file intentionally lives beside the stable V1 evaluator. It does not
modify evals/run_evals.py or evals/evaluators.py.

Usage:
    PYTHONPATH=. python evals/run_v2_evals.py

V2 adds:
    1. Deterministic agentic trajectory checks.
    2. One 120B-parameter LLM-as-a-judge assessment of the trajectory/final task completion.
    3. MLflow logging for each V2 evaluation case.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(".env")

from ai_core.config.agent_config import get_llm
from ai_core.orchestration.langgraph_workflow import run_analysis
from ai_core.observability.mlflow_tracing import initialize as initialize_mlflow

try:
    import mlflow
except Exception:
    mlflow = None


ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = Path(__file__).resolve().parent / "dataset.json"
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT", "FinQ-AI")


# -----------------------------------------------------------------------------
# Agent/tool expectations
# -----------------------------------------------------------------------------

EXPECTED_TOOLS = {
    "research": {"web_search_financial_news"},
    "sentiment": {"get_sentiment_context", "get_current_market_signal"},
    "anomaly": {"get_market_analysis", "get_current_market_signal"},
    "report": set(),
}


# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------


def as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def as_list(value: Any) -> list:
    return value if isinstance(value, list) else []


def compact_json(value: Any, limit: int = 6000) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        text = str(value)
    return text[:limit]


def parse_json_object(text: str) -> dict:
    if not text:
        return {}

    text = str(text).strip()

    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else {}
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            value = json.loads(match.group(0))
            return value if isinstance(value, dict) else {}
        except Exception:
            return {}

    return {}


# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------


def load_dataset() -> list[dict[str, Any]]:
    with DATASET_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Evaluation dataset must contain a JSON list.")

    return data


# -----------------------------------------------------------------------------
# LangGraph trajectory extraction
# -----------------------------------------------------------------------------


def extract_tool_calls(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract tool calls from LangGraph message history without depending on
    concrete LangChain message classes.
    """

    calls: list[dict[str, Any]] = []

    for message in as_list(result.get("messages")):
        tool_calls = getattr(message, "tool_calls", None)
        if not isinstance(tool_calls, list):
            continue

        for call in tool_calls:
            if not isinstance(call, dict):
                continue

            name = call.get("name") or call.get("tool") or ""
            args = call.get("args") or call.get("arguments") or {}

            calls.append(
                {
                    "name": str(name),
                    "args": args,
                }
            )

    return calls


def extract_trajectory(result: dict[str, Any]) -> dict[str, Any]:
    completed = [
        str(x)
        for x in as_list(result.get("completed_agents"))
        if x
    ]

    tool_calls = extract_tool_calls(result)
    tool_names = [x["name"] for x in tool_calls if x.get("name")]

    return {
        "completed_agents": completed,
        "tool_calls": tool_calls,
        "tool_names": tool_names,
        "error_count": len(as_list(result.get("error_log"))),
        "has_final_report": bool(as_dict(result.get("final_report"))),
    }


# -----------------------------------------------------------------------------
# Deterministic agentic evaluation
# -----------------------------------------------------------------------------


def ordered_subsequence(expected: list[str], actual: list[str]) -> bool:
    if not expected:
        return True

    position = 0
    for item in actual:
        if position < len(expected) and item == expected[position]:
            position += 1

    return position == len(expected)


def evaluate_agent_selection(case: dict[str, Any], trajectory: dict[str, Any]) -> dict[str, Any]:
    expected = [str(x) for x in case.get("expected_agents", [])]
    actual = trajectory["completed_agents"]

    matched = sum(1 for agent in expected if agent in actual)
    score = matched / len(expected) if expected else 1.0

    return {
        "name": "agent_selection",
        "score": round(score, 4),
        "passed": score == 1.0,
        "expected_agents": expected,
        "actual_agents": actual,
        "missing_agents": [x for x in expected if x not in actual],
    }


def evaluate_trajectory_order(case: dict[str, Any], trajectory: dict[str, Any]) -> dict[str, Any]:
    expected = [str(x) for x in case.get("expected_agents", [])]
    actual = trajectory["completed_agents"]
    passed = ordered_subsequence(expected, actual)

    return {
        "name": "trajectory_order",
        "score": 1.0 if passed else 0.0,
        "passed": passed,
        "expected_order": expected,
        "actual_order": actual,
    }


def evaluate_tool_usage(case: dict[str, Any], trajectory: dict[str, Any]) -> dict[str, Any]:
    expected_agents = set(str(x) for x in case.get("expected_agents", []))
    expected_tools: set[str] = set()

    for agent in expected_agents:
        expected_tools.update(EXPECTED_TOOLS.get(agent, set()))

    actual_tools = set(trajectory["tool_names"])
    matched = expected_tools & actual_tools
    missing = sorted(expected_tools - actual_tools)

    # Tool expectations are diagnostic: not every valid execution path must
    # use every possible tool, but a completely tool-less specialist workflow
    # is suspicious.
    score = len(matched) / len(expected_tools) if expected_tools else 1.0

    return {
        "name": "tool_usage",
        "score": round(score, 4),
        "passed": score >= 0.5 if expected_tools else True,
        "expected_tools": sorted(expected_tools),
        "actual_tools": sorted(actual_tools),
        "missing_tools": missing,
    }


def evaluate_task_completion(result: dict[str, Any], trajectory: dict[str, Any]) -> dict[str, Any]:
    report = as_dict(result.get("final_report"))
    errors = as_list(result.get("error_log"))

    required = [
        bool(result.get("ticker")),
        bool(report.get("executive_summary")),
        bool(report.get("key_findings")),
        trajectory["has_final_report"],
        not errors,
    ]

    score = sum(required) / len(required)
    passed = all(required)

    return {
        "name": "task_completion",
        "score": round(score, 4),
        "passed": passed,
        "ticker_present": bool(result.get("ticker")),
        "final_report_present": trajectory["has_final_report"],
        "errors": errors,
    }


# -----------------------------------------------------------------------------
# LLM-as-a-Judge for agentic quality
# -----------------------------------------------------------------------------


def judge_agentic_quality(case: dict[str, Any], result: dict[str, Any], trajectory: dict[str, Any]) -> dict[str, Any]:
    """One compact judge call evaluates whether the trajectory and final
    result were appropriate for the user's request.

    The same configured Groq LLM may be used as the judge. It is a separate
    invocation/context from the application agents.
    """

    prompt = f"""
You are evaluating an agentic financial-analysis workflow.

Evaluate the workflow execution, not whether the stock is a good investment.
Do not predict future prices.

USER QUERY:
{case.get('query', '')}

EXPECTED AGENTS:
{json.dumps(case.get('expected_agents', []))}

ACTUAL AGENTS:
{json.dumps(trajectory.get('completed_agents', []))}

TOOL CALLS:
{compact_json(trajectory.get('tool_calls', []), 5000)}

ERRORS:
{compact_json(result.get('error_log', []), 2000)}

FINAL REPORT:
{compact_json(result.get('final_report', {}), 5000)}

SPECIALIST EVIDENCE:
Research: {compact_json(result.get('research_findings', {}), 3500)}
Sentiment: {compact_json(result.get('sentiment_analysis', {}), 3500)}
Market: {compact_json(result.get('anomaly_results', {}), 3500)}

Return ONLY JSON with exactly these fields:
score (number 0 to 1),
passed (boolean),
reason (string under 60 words),
issues (array of strings, maximum 4).

Score the workflow on:
1. appropriate agent selection,
2. sensible tool use,
3. completion of the requested task,
4. consistency between specialist evidence and final report,
5. absence of unsupported claims or future-price prediction.
"""

    try:
        judge_api_key = os.getenv("GROQ_API_KEY")
        if not judge_api_key:
            raise RuntimeError("GROQ_API_KEY is not set.")

        judge_model = os.getenv("GROQ_JUDGE_MODEL", "openai/gpt-oss-120b")

        judge_client = OpenAI(
            api_key=judge_api_key,
            base_url="https://api.groq.com/openai/v1",
        )

        response = judge_client.chat.completions.create(
            model=judge_model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a rigorous evaluator of an agentic financial-analysis "
                        "workflow. Return valid JSON only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )

        content = response.choices[0].message.content or "{}"
        parsed = parse_json_object(content)

        score = float(parsed.get("score", 0.0))
        score = max(0.0, min(1.0, score))

        return {
            "name": "agentic_llm_judge",
            "score": round(score, 4),
            "passed": bool(parsed.get("passed", score >= 0.7)),
            "reason": str(parsed.get("reason", "")),
            "issues": parsed.get("issues", []) if isinstance(parsed.get("issues", []), list) else [],
        }
    except Exception as exc:
        return {
            "name": "agentic_llm_judge",
            "score": 0.0,
            "passed": False,
            "reason": "Judge execution failed.",
            "issues": [str(exc)],
            "error": str(exc),
        }


# -----------------------------------------------------------------------------
# MLflow
# -----------------------------------------------------------------------------


def log_v2_mlflow(case: dict[str, Any], result: dict[str, Any], evaluation: dict[str, Any], elapsed: float) -> None:
    if mlflow is None:
        return

    try:
        with mlflow.start_span(
            name=f"eval_v2.{case.get('id', 'unknown')}",
            span_type="EVALUATOR",
        ) as span:
            span.set_inputs(
                {
                    "case_id": case.get("id"),
                    "query": case.get("query"),
                    "expected_agents": case.get("expected_agents", []),
                }
            )
            span.set_outputs(evaluation)
            span.set_attribute("eval_v2.case_id", str(case.get("id", "")))
            span.set_attribute("eval_v2.overall_score", float(evaluation["overall_score"]))
            span.set_attribute("eval_v2.passed", bool(evaluation["passed"]))
            span.set_attribute("eval_v2.elapsed_seconds", round(elapsed, 3))

            for item in evaluation.get("evaluations", []):
                name = item.get("name")
                if not name:
                    continue
                score = item.get("score")
                if isinstance(score, (int, float)):
                    span.set_attribute(f"eval_v2.{name}.score", float(score))
                span.set_attribute(f"eval_v2.{name}.passed", bool(item.get("passed", False)))

    except Exception as exc:
        print(f"[MLFLOW] V2 logging failed: {exc}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main() -> int:
    print("=" * 80)
    print("FINQ-AI V2 AGENTIC + 120B LLM-JUDGE EVALUATION")
    print("=" * 80)
    print(f"Dataset: {DATASET_PATH}")

    dataset = load_dataset()

    mlflow_enabled = False
    if mlflow is not None:
        try:
            mlflow_enabled = bool(initialize_mlflow())
        except Exception as exc:
            print(f"[MLFLOW] Initialization failed: {exc}")

    results: list[dict[str, Any]] = []

    for index, case in enumerate(dataset, start=1):
        case_id = case.get("id", f"case_{index}")
        print(f"\n[{index}/{len(dataset)}] Running {case_id}...")

        started = time.monotonic()

        try:
            result = run_analysis(
                query=case.get("query", ""),
                symbols=case.get("symbols", []),
                thread_id=f"eval-v2-{case_id}",
            )

            trajectory = extract_trajectory(result)

            evaluations = [
                evaluate_agent_selection(case, trajectory),
                evaluate_trajectory_order(case, trajectory),
                evaluate_tool_usage(case, trajectory),
                evaluate_task_completion(result, trajectory),
                judge_agentic_quality(case, result, trajectory),
            ]

            scoring = [
                x for x in evaluations
                if x.get("applicable", True)
            ]
            overall_score = (
                sum(float(x.get("score", 0.0)) for x in scoring) / len(scoring)
                if scoring else 0.0
            )
            passed = all(bool(x.get("passed", False)) for x in scoring)

            elapsed = time.monotonic() - started

            evaluation = {
                "case_id": case_id,
                "query": case.get("query"),
                "expected_ticker": case.get("expected_ticker"),
                "actual_ticker": result.get("ticker"),
                "overall_score": round(overall_score, 4),
                "passed": passed,
                "elapsed_seconds": round(elapsed, 3),
                "evaluations": evaluations,
                "trajectory": trajectory,
            }

            results.append(evaluation)

            print(f"SCORE: {overall_score:.4f}")
            print(f"PASSED: {passed}")
            for item in evaluations:
                print(
                    f"{item['name']:35} "
                    f"score={item.get('score', 0.0):.2f} "
                    f"passed={item.get('passed')}"
                )
                if item.get("error"):
                    print(f"  error: {item['error']}")

            if mlflow_enabled:
                log_v2_mlflow(case, result, evaluation, elapsed)

        except Exception as exc:
            elapsed = time.monotonic() - started
            print(f"ERROR running {case_id}: {exc}")
            results.append(
                {
                    "case_id": case_id,
                    "query": case.get("query"),
                    "overall_score": 0.0,
                    "passed": False,
                    "elapsed_seconds": round(elapsed, 3),
                    "evaluations": [
                        {
                            "name": "execution",
                            "score": 0.0,
                            "passed": False,
                            "error": str(exc),
                        }
                    ],
                }
            )

    passed_count = sum(1 for x in results if x.get("passed"))
    average = (
        sum(float(x.get("overall_score", 0.0)) for x in results) / len(results)
        if results else 0.0
    )

    output_path = Path(__file__).resolve().parent / "results_v2.json"
    output_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    print("\n" + "=" * 80)
    print("V2 EVALUATION SUMMARY")
    print("=" * 80)
    print(f"Cases:          {len(results)}")
    print(f"Passed:         {passed_count}")
    print(f"Failed:         {len(results) - passed_count}")
    print(f"Pass rate:      {(passed_count / len(results) * 100) if results else 0:.2f}%")
    print(f"Average score:  {average:.4f}")
    print(f"MLflow logging: {'enabled' if mlflow_enabled else 'disabled'}")
    print("=" * 80)
    print(f"Results written to: {output_path}")

    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

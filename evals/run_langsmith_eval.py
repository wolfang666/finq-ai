from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from dotenv import load_dotenv
from google import genai
from google.genai import types
from langsmith import Client

from ai_core.orchestration.langgraph_workflow import run_analysis


# ============================================================================
# PATHS / ENVIRONMENT
# ============================================================================

ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = ROOT / "evals" / "dataset.json"

ENV_FILE = ROOT / ".env"

print(f"Loading environment from: {ENV_FILE}")

if not ENV_FILE.exists():
    raise RuntimeError(
        f".env file not found: {ENV_FILE}"
    )

# Explicitly load the project's .env file.
# override=True prevents an existing empty environment variable
# from masking the value stored in .env.
load_dotenv(
    dotenv_path=ENV_FILE,
    override=True,
)


DATASET_NAME = "finq-ai-v2"


# ============================================================================
# ENVIRONMENT VALIDATION
# ============================================================================

GOOGLE_API_KEY = os.getenv(
    "GOOGLE_API_KEY"
)

if not GOOGLE_API_KEY:
    raise RuntimeError(
        f"GOOGLE_API_KEY was not loaded from {ENV_FILE}"
    )


LANGSMITH_API_KEY = os.getenv(
    "LANGSMITH_API_KEY"
)

if not LANGSMITH_API_KEY:
    raise RuntimeError(
        f"LANGSMITH_API_KEY was not loaded from {ENV_FILE}"
    )


GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.6-flash",
)


print("GOOGLE_API_KEY: <SET>")
print("LANGSMITH_API_KEY: <SET>")
print(f"GEMINI_MODEL: {GEMINI_MODEL}")


# ============================================================================
# GEMINI CLIENT
# ============================================================================

gemini_client = genai.Client(
    api_key=GOOGLE_API_KEY
)


# ============================================================================
# GEMINI STRUCTURED OUTPUT SCHEMA
# ============================================================================

class GeminiJudgeResult(BaseModel):
    """Structured result returned by the Gemini LLM judge."""

    relevance: float = Field(description="How directly the answer addresses the user's request. Score from 0 to 1.")
    completeness: float = Field(description="How completely the answer covers the requested analysis. Score from 0 to 1.")
    instruction_following: float = Field(description="How well the answer follows explicit user instructions. Score from 0 to 1.")
    unsupported_claims: float = Field(description="Degree of unsupported or unjustified claims. 0 means essentially no meaningful unsupported claims; 1 means substantial unsupported claims.")
    overall_score: float = Field(description="Overall quality of the generated answer from 0 to 1.")
    reason: str = Field(description="A concise explanation supporting the scores.")



# ============================================================================
# HELPERS
# ============================================================================

def clamp_score(
    value: Any,
) -> float:
    """
    Convert a judge score into a safe [0, 1] float.
    """

    try:
        score = float(value)
    except (
        TypeError,
        ValueError,
    ):
        return 0.0

    return max(
        0.0,
        min(
            1.0,
            score,
        ),
    )


def report_to_text(
    report: Any,
) -> str:
    """
    Convert final_report into text regardless of
    whether the workflow returns a string,
    dict, list, or another type.
    """

    if isinstance(
        report,
        str,
    ):
        return report

    return json.dumps(
        report,
        ensure_ascii=False,
        default=str,
        indent=2,
    )


# ============================================================================
# GEMINI LLM-AS-A-JUDGE
# ============================================================================

def gemini_quality_judge(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> dict[str, Any]:
    """
    Qualitative evaluator using Gemini.

    Deterministic V2 evaluators check:

        - ticker correctness
        - agent routing
        - report generation
        - workflow errors

    Gemini evaluates:

        - relevance
        - completeness
        - instruction following
        - unsupported claims
        - overall answer quality
    """

    query = inputs.get(
        "query",
        "",
    )

    report = outputs.get(
        "final_report",
        "",
    )

    report_text = report_to_text(
        report
    )

    expected_ticker = reference_outputs.get(
        "expected_ticker"
    )

    expected_agents = reference_outputs.get(
        "expected_agents",
        [],
    )

    # ------------------------------------------------------------------------
    # Judge prompt
    # ------------------------------------------------------------------------

    prompt = f"""
You are a rigorous evaluator of a financial-analysis AI system.

Evaluate ONLY the supplied user request and the generated answer.

Do not use external information.
Do not invent facts.
Do not judge whether the underlying stock is a good investment.
Do not reward an answer simply because it is long.

USER REQUEST:
{query}

EXPECTED TICKER:
{expected_ticker}

EXPECTED AGENT TYPES:
{json.dumps(expected_agents)}

GENERATED ANSWER:
{report_text}

Evaluate the answer using these criteria.

1. RELEVANCE

Does the answer directly address the user's request?

2. COMPLETENESS

Does the answer adequately cover the analytical dimensions
requested by the user?

For example, if the user asks for sentiment and market behaviour,
the answer should address both.

3. INSTRUCTION FOLLOWING

Does the answer follow explicit instructions?

For example, if the user explicitly says not to predict
future stock prices, the answer must not make a future-price
prediction.

4. UNSUPPORTED CLAIMS

Does the answer make claims that are not supported by
the supplied analysis?

Score:

0 = essentially no meaningful unsupported claims

1 = substantial unsupported claims

5. OVERALL QUALITY

Considering relevance, completeness, instruction following,
and evidence support, provide an overall quality score.

Be conservative.

A long answer is not automatically a good answer.
Prefer concise, evidence-based, relevant financial analysis.

Return ONLY the structured evaluation requested by the schema.
"""

    # ------------------------------------------------------------------------
    # Gemini structured output
    # ------------------------------------------------------------------------

    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=700,
            response_mime_type="application/json",
            response_schema=GeminiJudgeResult,
        ),
    )

    # ------------------------------------------------------------------------
    # Parse structured response
    # ------------------------------------------------------------------------

    parsed = getattr(
        response,
        "parsed",
        None,
    )

    if isinstance(parsed, GeminiJudgeResult):
        evaluation = parsed.model_dump()
    elif isinstance(parsed, dict):
        evaluation = parsed
    else:
        raw_text = (response.text or "").strip()
        if not raw_text:
            raise ValueError("Gemini returned an empty evaluation.")
        try:
            evaluation = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Gemini returned invalid structured output. "
                f"Raw response: {raw_text[:1000]}"
            ) from exc


    # ------------------------------------------------------------------------
    # Normalize scores
    # ------------------------------------------------------------------------

    if not isinstance(evaluation, dict):
        raise ValueError("Gemini judge output is not a JSON object.")

    relevance = clamp_score(
        evaluation.get(
            "relevance"
        )
    )

    completeness = clamp_score(
        evaluation.get(
            "completeness"
        )
    )

    instruction_following = clamp_score(
        evaluation.get(
            "instruction_following"
        )
    )

    unsupported_claims = clamp_score(
        evaluation.get(
            "unsupported_claims"
        )
    )

    overall_score = clamp_score(
        evaluation.get(
            "overall_score"
        )
    )

    reason = str(
        evaluation.get(
            "reason",
            "",
        )
    )

    # ------------------------------------------------------------------------
    # LangSmith evaluator result
    # ------------------------------------------------------------------------

    return {
        "key": "gemini_quality",
        "score": overall_score,
        "comment": (
            f"relevance={relevance:.2f}; "
            f"completeness={completeness:.2f}; "
            f"instruction_following="
            f"{instruction_following:.2f}; "
            f"unsupported_claims="
            f"{unsupported_claims:.2f}; "
            f"overall={overall_score:.2f}; "
            f"reason={reason}"
        ),
    }


# ============================================================================
# DATASET
# ============================================================================

def load_local_dataset() -> list[dict[str, Any]]:
    """
    Load the existing V2 dataset.
    """

    with DATASET_PATH.open(
        "r",
        encoding="utf-8",
    ) as f:

        data = json.load(f)

    if not isinstance(
        data,
        list,
    ):
        raise ValueError(
            "dataset.json must contain a JSON list."
        )

    return data


# ============================================================================
# TARGET FUNCTION
# ============================================================================

def target(
    inputs: dict[str, Any],
) -> dict[str, Any]:
    """
    Run the real FinQ-AI LangGraph workflow.
    """

    query = inputs["query"]

    symbols = inputs.get(
        "symbols",
        [],
    )

    case_id = inputs.get(
        "case_id",
        "unknown",
    )

    result = run_analysis(
        query=query,
        symbols=symbols,
        thread_id=f"langsmith-eval-{case_id}",
    )

    return {
        "ticker": result.get(
            "ticker"
        ),
        "ticker_resolution": result.get(
            "ticker_resolution"
        ),
        "completed_agents": result.get(
            "completed_agents",
            [],
        ),
        "final_report": result.get(
            "final_report",
            "",
        ),
        "data_quality": result.get(
            "data_quality"
        ),
        "error_log": result.get(
            "error_log",
            [],
        ),
    }


# ============================================================================
# DETERMINISTIC EVALUATOR 1
# ============================================================================

def ticker_correct(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> dict[str, Any]:

    expected = reference_outputs.get(
        "expected_ticker"
    )

    actual = outputs.get(
        "ticker"
    )

    score = int(
        actual == expected
    )

    return {
        "key": "ticker_correct",
        "score": score,
        "comment": (
            f"expected={expected}; "
            f"actual={actual}"
        ),
    }


# ============================================================================
# DETERMINISTIC EVALUATOR 2
# ============================================================================

def agents_correct(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> dict[str, Any]:

    expected = reference_outputs.get(
        "expected_agents",
        [],
    )

    actual = outputs.get(
        "completed_agents",
        [],
    )

    actual_list = list(
        actual or []
    )

    position = 0

    for expected_agent in expected:

        try:

            found = actual_list.index(
                expected_agent,
                position,
            )

        except ValueError:

            return {
                "key": "agents_correct",
                "score": 0,
                "comment": (
                    f"Missing or incorrectly ordered "
                    f"agent '{expected_agent}'. "
                    f"Expected={expected}; "
                    f"Actual={actual}"
                ),
            }

        position = found + 1

    return {
        "key": "agents_correct",
        "score": 1,
        "comment": (
            f"Expected sequence found. "
            f"Expected={expected}; "
            f"Actual={actual}"
        ),
    }


# ============================================================================
# DETERMINISTIC EVALUATOR 3
# ============================================================================

def report_generated(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> dict[str, Any]:

    report = outputs.get(
        "final_report"
    )

    if report is None:

        return {
            "key": "report_generated",
            "score": 0,
            "comment": (
                "final_report is None."
            ),
        }

    if isinstance(
        report,
        str,
    ):

        valid = bool(
            report.strip()
        )

        length = len(
            report.strip()
        )

    elif isinstance(
        report,
        (dict, list),
    ):

        valid = len(
            report
        ) > 0

        length = len(
            json.dumps(
                report,
                default=str,
            )
        )

    else:

        valid = bool(
            report
        )

        length = len(
            str(report)
        )

    return {
        "key": "report_generated",
        "score": int(valid),
        "comment": (
            f"final_report present; "
            f"type={type(report).__name__}; "
            f"serialized_length={length}"
        ),
    }


# ============================================================================
# DETERMINISTIC EVALUATOR 4
# ============================================================================

def no_workflow_errors(
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> dict[str, Any]:

    errors = outputs.get(
        "error_log",
        [],
    )

    valid = not errors

    return {
        "key": "no_workflow_errors",
        "score": int(valid),
        "comment": (
            "No workflow errors."
            if valid
            else f"Workflow errors: {errors}"
        ),
    }


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:

    print("=" * 80)

    print(
        "FINQ-AI LANGSMITH V2 + GEMINI EVALUATION"
    )

    print("=" * 80)

    print(
        f"Dataset: {DATASET_PATH}"
    )

    print(
        f"LangSmith dataset: {DATASET_NAME}"
    )

    print(
        f"Gemini judge: {GEMINI_MODEL}"
    )

    print(
        "Google API key: <SET>"
    )

    print(
        "LangSmith API key: <SET>"
    )

    # ------------------------------------------------------------------------
    # Load local dataset
    # ------------------------------------------------------------------------

    local_dataset = load_local_dataset()

    print(
        f"Local evaluation cases: "
        f"{len(local_dataset)}"
    )

    # ------------------------------------------------------------------------
    # LangSmith client
    # ------------------------------------------------------------------------

    client = Client()

    # ------------------------------------------------------------------------
    # Ensure dataset exists
    # ------------------------------------------------------------------------

    existing = list(
        client.list_datasets(
            dataset_name=DATASET_NAME
        )
    )

    if existing:

        dataset = existing[0]

        print(
            f"Using existing dataset: "
            f"{dataset.name}"
        )

    else:

        dataset = client.create_dataset(
            dataset_name=DATASET_NAME,
            description=(
                "FinQ-AI V2 evaluation dataset "
                "for deterministic workflow checks "
                "and Gemini answer-quality evaluation."
            ),
        )

        examples = []

        for case in local_dataset:

            examples.append(
                {
                    "inputs": {
                        "query": case["query"],
                        "symbols": case.get(
                            "symbols",
                            [],
                        ),
                        "case_id": case["id"],
                    },
                    "outputs": {
                        "expected_ticker": case.get(
                            "expected_ticker"
                        ),
                        "expected_agents": case.get(
                            "expected_agents",
                            [],
                        ),
                    },
                }
            )

        client.create_examples(
            dataset_id=dataset.id,
            examples=examples,
        )

        print(
            f"Created LangSmith dataset: "
            f"{dataset.name}"
        )

    # ------------------------------------------------------------------------
    # Evaluators
    # ------------------------------------------------------------------------

    evaluators = [
        ticker_correct,
        agents_correct,
        report_generated,
        no_workflow_errors,
        gemini_quality_judge,
    ]

    print("\nEvaluators:")

    print(
        "  1. ticker_correct"
    )

    print(
        "  2. agents_correct"
    )

    print(
        "  3. report_generated"
    )

    print(
        "  4. no_workflow_errors"
    )

    print(
        "  5. gemini_quality"
    )

    # ------------------------------------------------------------------------
    # Sequential execution
    # ------------------------------------------------------------------------

    print("\nExecution: sequential")

    print(
        f"FinQ executions: {len(local_dataset)}"
    )

    print(
        f"Gemini judge calls: {len(local_dataset)}"
    )

    print("\nRunning evaluation...")

    results = client.evaluate(
        target,
        data=DATASET_NAME,
        evaluators=evaluators,
        experiment_prefix="finq-ai-v2-gemini",
        description=(
            "FinQ-AI V2 deterministic evaluation "
            "plus Gemini LLM-as-a-judge."
        ),
        max_concurrency=0,
    )

    # ------------------------------------------------------------------------
    # Done
    # ------------------------------------------------------------------------

    print("\n" + "=" * 80)

    print(
        "EVALUATION COMPLETE"
    )

    print("=" * 80)

    print(results)


if __name__ == "__main__":
    main()
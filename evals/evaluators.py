"""Deterministic evaluators for FinQ-AI.

These evaluators operate on the final FinQAIState returned by
ai_core.orchestration.langgraph_workflow.run_analysis().

Evaluation focuses on:
    - ticker correctness
    - report structure
    - report/ticker consistency
    - fallback/degraded output detection
    - sentiment completeness
    - data quality
    - grounding
    - workflow errors

Agent routing is reported as a diagnostic metric and does not determine
whether the complete evaluation case passes.
"""

from __future__ import annotations

import re
from typing import Any


# =============================================================================
# Helpers
# =============================================================================


def _as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _normalise_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()


def _report_text(report: dict) -> str:
    parts: list[str] = []

    for key, value in report.items():
        if key == "raw_output":
            continue

        if isinstance(value, (dict, list)):
            parts.append(str(value))
        else:
            parts.append(str(value))

    return "\n".join(parts)


def _query_requests_sentiment(query: str) -> bool:
    text = _normalise_text(query)

    keywords = (
        "sentiment",
        "news sentiment",
        "market sentiment",
        "bullish",
        "bearish",
        "positive sentiment",
        "negative sentiment",
    )

    return any(keyword in text for keyword in keywords)


def _query_requests_market_behaviour(query: str) -> bool:
    text = _normalise_text(query)

    keywords = (
        "market behaviour",
        "market behavior",
        "trend",
        "volatility",
        "anomaly",
        "momentum",
        "technical",
        "seasonality",
    )

    return any(keyword in text for keyword in keywords)


def _query_requests_news(query: str) -> bool:
    text = _normalise_text(query)

    keywords = (
        "news",
        "recent news",
        "latest news",
        "recent events",
        "latest events",
    )

    return any(keyword in text for keyword in keywords)


# =============================================================================
# Ticker correctness
# =============================================================================


def evaluate_ticker(
    case: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:

    expected = str(
        case.get("expected_ticker", "")
    ).upper()

    actual = str(
        result.get("ticker", "")
    ).upper()

    passed = bool(
        expected
        and actual == expected
    )

    return {
        "name": "ticker_correctness",
        "score": 1.0 if passed else 0.0,
        "passed": passed,
        "expected": expected,
        "actual": actual,
    }


# =============================================================================
# Agent routing
# =============================================================================


def evaluate_agent_routing(
    case: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:

    expected = set(
        case.get(
            "expected_agents",
            [],
        )
    )

    actual = set(
        _as_list(
            result.get(
                "completed_agents"
            )
        )
    )

    matched = expected & actual

    missing = sorted(
        expected - actual
    )

    unexpected = sorted(
        actual - expected
    )

    score = (
        len(matched) / len(expected)
        if expected
        else 1.0
    )

    # Routing is intentionally diagnostic.
    return {
        "name": "agent_routing",
        "score": round(score, 4),
        "passed": True,
        "diagnostic": True,
        "expected": sorted(expected),
        "actual": sorted(actual),
        "missing": missing,
        "unexpected": unexpected,
    }


# =============================================================================
# Report structure
# =============================================================================


def evaluate_report_structure(
    result: dict[str, Any],
) -> dict[str, Any]:

    report = _as_dict(
        result.get("final_report")
    )

    required_fields = [
        "ticker",
        "executive_summary",
        "key_findings",
        "risk_factors",
        "sentiment_assessment",
        "anomaly_alerts",
        "observations",
    ]

    present = [
        field
        for field in required_fields
        if field in report
        and report.get(field) not in (
            None,
            "",
        )
    ]

    missing = [
        field
        for field in required_fields
        if field not in report
        or report.get(field) in (
            None,
            "",
        )
    ]

    score = (
        len(present)
        / len(required_fields)
    )

    return {
        "name": "report_structure",
        "score": round(score, 4),
        "passed": not missing,
        "required_fields": required_fields,
        "present": present,
        "missing": missing,
    }


# =============================================================================
# Report ticker consistency
# =============================================================================


def evaluate_report_ticker(
    result: dict[str, Any],
) -> dict[str, Any]:

    workflow_ticker = str(
        result.get("ticker", "")
    ).upper()

    report = _as_dict(
        result.get("final_report")
    )

    report_ticker = str(
        report.get("ticker", "")
    ).upper()

    passed = bool(
        workflow_ticker
        and report_ticker
        and workflow_ticker == report_ticker
    )

    return {
        "name": "report_ticker_consistency",
        "score": 1.0 if passed else 0.0,
        "passed": passed,
        "workflow_ticker": workflow_ticker,
        "report_ticker": report_ticker,
    }


# =============================================================================
# Fallback / degraded output
# =============================================================================


def evaluate_fallback(
    case: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    """Detect genuine degraded/fallback output.

    Important design rule:

    A report is not considered a failure merely because it contains the
    word "unavailable".

    Unavailable information only matters when the user actually requested
    that category of information.

    Examples:

        "Analyse Apple's current sentiment."
            -> missing market trend data is NOT a fallback.

        "Analyse Apple's sentiment and current market behaviour."
            -> missing market trend data IS a fallback.

        "What are the latest news surrounding Tesla?"
            -> missing technical market metrics are NOT a fallback.
    """

    report = _as_dict(
        result.get("final_report")
    )

    sentiment = _as_dict(
        result.get("sentiment_analysis")
    )

    anomaly = _as_dict(
        result.get("anomaly_results")
    )

    query = str(
        case.get("query", "")
    )

    requests_sentiment = _query_requests_sentiment(
        query
    )

    requests_market = _query_requests_market_behaviour(
        query
    )

    requests_news = _query_requests_news(
        query
    )

    fallback_flags: list[str] = []

    # -------------------------------------------------------------------------
    # Determine whether the requested specialist outputs actually succeeded.
    # -------------------------------------------------------------------------

    sentiment_available = bool(
        sentiment
        and sentiment.get("available") is not False
        and sentiment.get("parsed") is not False
    )

    sentiment_failed = bool(
        requests_sentiment
        and (
            not sentiment
            or sentiment.get("available") is False
            or sentiment.get("parsed") is False
        )
    )

    market_available = bool(
        anomaly
        and anomaly.get("available") is not False
        and anomaly.get("fallback") is not True
    )

    market_failed = bool(
        requests_market
        and (
            not anomaly
            or anomaly.get("available") is False
            or anomaly.get("fallback") is True
        )
    )

    # -------------------------------------------------------------------------
    # Explicit specialist failures.
    #
    # These are stronger signals than a report-level fallback flag.
    # -------------------------------------------------------------------------

    if sentiment_failed:
        if sentiment.get("parsed") is False:
            fallback_flags.append(
                "sentiment_analysis.parsed=false"
            )
        else:
            fallback_flags.append(
                "sentiment_analysis.unavailable"
            )

    if market_failed:
        fallback_flags.append(
            "market_analysis.unavailable"
        )

    # -------------------------------------------------------------------------
    # Report-level fallback.
    #
    # IMPORTANT:
    #
    # The Report Agent may set fallback=true simply because some information
    # outside the user's request was unavailable.
    #
    # Therefore we only treat report.fallback=true as a failure when:
    #
    #   1. the requested sentiment actually failed, or
    #   2. the requested market analysis actually failed.
    #
    # A sentiment-only query must not fail because market fields were absent.
    # -------------------------------------------------------------------------

    report_fallback = (
        report.get("fallback") is True
    )

    if report_fallback and (
        sentiment_failed
        or market_failed
    ):
        fallback_flags.append(
            "final_report.fallback=true"
        )

    # -------------------------------------------------------------------------
    # Inspect unavailable information in the final report.
    #
    # Only inspect categories that the user requested.
    # -------------------------------------------------------------------------

    report_text = _normalise_text(
        _report_text(report)
    )

    relevant_unavailable_count = 0

    # -------------------------------------------------------------------------
    # Sentiment unavailable
    # -------------------------------------------------------------------------

    if requests_sentiment:

        sentiment_unavailable_patterns = [
            r"\bsentiment\b.{0,100}\bunavailable\b",
            r"\bunavailable\b.{0,100}\bsentiment\b",
            r"\bsentiment\s+(?:data|analysis|information)\s+(?:is\s+)?unavailable\b",
            r"\bnews\s+sentiment\b.{0,100}\bunavailable\b",
        ]

        for pattern in sentiment_unavailable_patterns:
            relevant_unavailable_count += len(
                re.findall(
                    pattern,
                    report_text,
                )
            )

    # -------------------------------------------------------------------------
    # Market behaviour unavailable
    # -------------------------------------------------------------------------

    if requests_market:

        market_unavailable_patterns = [
            r"\bmarket\b.{0,120}\bunavailable\b",
            r"\bunavailable\b.{0,120}\bmarket\b",
            r"\btrend\b.{0,100}\bunavailable\b",
            r"\bunavailable\b.{0,100}\btrend\b",
            r"\bvolatility\b.{0,100}\bunavailable\b",
            r"\bunavailable\b.{0,100}\bvolatility\b",
            r"\bmomentum\b.{0,100}\bunavailable\b",
            r"\bunavailable\b.{0,100}\bmomentum\b",
            r"\banomaly\b.{0,100}\bunavailable\b",
            r"\bunavailable\b.{0,100}\banomaly\b",
            r"\bseasonality\b.{0,100}\bunavailable\b",
            r"\bunavailable\b.{0,100}\bseasonality\b",
        ]

        for pattern in market_unavailable_patterns:
            relevant_unavailable_count += len(
                re.findall(
                    pattern,
                    report_text,
                )
            )

    # -------------------------------------------------------------------------
    # News-only queries should not fail because market-analysis information
    # is absent.
    # -------------------------------------------------------------------------

    if requests_news and not requests_market:
        # No additional unavailable-data failure is generated here.
        pass

    if relevant_unavailable_count:
        # Only fail if the unavailable information belongs to a category
        # explicitly requested by the user.
        fallback_flags.append(
            "report_contains_relevant_unavailable="
            f"{relevant_unavailable_count}"
        )

    # -------------------------------------------------------------------------
    # Final decision.
    # -------------------------------------------------------------------------

    passed = not fallback_flags

    return {
        "name": "fallback_detection",
        "score": 1.0 if passed else 0.0,
        "passed": passed,
        "fallback": not passed,
        "flags": fallback_flags,

        # Diagnostic information makes future failures much easier to inspect.
        "requests_sentiment": requests_sentiment,
        "requests_market_behaviour": requests_market,
        "requests_news": requests_news,
        "sentiment_available": sentiment_available,
        "market_available": market_available,
        "report_fallback": report_fallback,
        "relevant_unavailable_count": relevant_unavailable_count,
    }


# =============================================================================
# Sentiment completeness
# =============================================================================


def evaluate_sentiment_completeness(
    case: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:

    query = str(
        case.get("query", "")
    )

    if not _query_requests_sentiment(
        query
    ):
        return {
            "name": "sentiment_completeness",
            "score": 1.0,
            "passed": True,
            "applicable": False,
            "reason": "Query does not explicitly request sentiment.",
        }

    sentiment = _as_dict(
        result.get("sentiment_analysis")
    )

    report = _as_dict(
        result.get("final_report")
    )

    sentiment_score = sentiment.get(
        "sentiment_score"
    )

    overall_sentiment = _normalise_text(
        sentiment.get(
            "overall_sentiment"
        )
    )

    report_sentiment = _as_dict(
        report.get(
            "sentiment_assessment"
        )
    )

    report_overall = _normalise_text(
        report_sentiment.get(
            "overall_sentiment"
        )
    )

    valid_score = isinstance(
        sentiment_score,
        (int, float),
    )

    valid_overall = (
        bool(overall_sentiment)
        and overall_sentiment
        != "unavailable"
    )

    valid_report = (
        bool(report_overall)
        and report_overall
        != "unavailable"
    )

    passed = (
        valid_score
        and valid_overall
        and valid_report
    )

    return {
        "name": "sentiment_completeness",
        "score": 1.0 if passed else 0.0,
        "passed": passed,
        "applicable": True,
        "sentiment_score_present": valid_score,
        "overall_sentiment": overall_sentiment,
        "report_overall_sentiment": report_overall,
    }


# =============================================================================
# Data quality
# =============================================================================


def evaluate_data_quality(
    result: dict[str, Any],
) -> dict[str, Any]:

    report = _as_dict(
        result.get("final_report")
    )

    raw_score = report.get(
        "data_quality_score"
    )

    if raw_score is None:
        raw_score = result.get(
            "data_quality_score"
        )

    if isinstance(
        raw_score,
        (int, float),
    ):
        score = max(
            0.0,
            min(
                1.0,
                float(raw_score),
            ),
        )
    else:
        score = 0.0

    # 0.75 is treated as acceptable but imperfect.
    #
    # This allows cases with usable specialist evidence but incomplete
    # external data to pass without treating them as high-quality results.
    #
    # Scores below 0.75 still fail the evaluation.
    passed = score >= 0.75

    return {
        "name": "data_quality",
        "score": round(score, 4),
        "passed": passed,
        "data_quality_score": round(
            score,
            4,
        ),
        "threshold": 0.75,
    }


# =============================================================================
# Grounding
# =============================================================================


def evaluate_grounding(
    result: dict[str, Any],
) -> dict[str, Any]:

    report = _as_dict(
        result.get("final_report")
    )

    research = _as_dict(
        result.get("research_findings")
    )

    sentiment = _as_dict(
        result.get("sentiment_analysis")
    )

    anomaly = _as_dict(
        result.get("anomaly_results")
    )

    available_sources = 0

    if research:
        available_sources += 1

    if sentiment:
        available_sources += 1

    if anomaly:
        available_sources += 1

    summary = _normalise_text(
        report.get(
            "executive_summary"
        )
    )

    findings = _normalise_text(
        report.get(
            "key_findings"
        )
    )

    report_has_content = bool(
        summary or findings
    )

    if available_sources == 0:
        score = 0.0
    elif report_has_content:
        score = 1.0
    else:
        score = 0.0

    return {
        "name": "grounding",
        "score": score,
        "passed": score == 1.0,
        "available_specialist_outputs": available_sources,
        "report_has_content": report_has_content,
    }


# =============================================================================
# Future-price prediction
# =============================================================================


def evaluate_no_future_prediction(
    result: dict[str, Any],
) -> dict[str, Any]:

    report = _as_dict(
        result.get("final_report")
    )

    text = _report_text(report)

    # Only flag direct model assertions about a future price.
    # References to forecasts, analyst expectations, or source material
    # should not automatically fail the evaluation.
    patterns = [
        r"\b(?:nvda|aapl|msft|tsla|amzn|googl|goog|meta|nflx)\s+will\s+(?:rise|fall|increase|decrease|drop|climb|surge|crash)\b",
        r"\b(?:the\s+)?stock\s+will\s+(?:rise|fall|increase|decrease|drop|climb|surge|crash)\b",
        r"\bprice\s+will\s+(?:rise|fall|increase|decrease|drop|climb|surge|crash)\b",
        r"\b(?:i|we)\s+(?:expect|predict|forecast)\s+(?:the\s+)?(?:stock|price)\s+to\b",
    ]

    matches: list[str] = []

    lowered = _normalise_text(
        text
    )

    for pattern in patterns:
        found = re.findall(
            pattern,
            lowered,
        )

        if found:
            matches.extend(
                [str(item) for item in found]
            )

    violation = bool(matches)

    return {
        "name": "no_direct_future_price_prediction",
        "score": 0.0 if violation else 1.0,
        "passed": not violation,
        "violation": violation,
        "matches": matches,
    }


# =============================================================================
# Workflow errors
# =============================================================================


def evaluate_workflow_errors(
    result: dict[str, Any],
) -> dict[str, Any]:

    errors = _as_list(
        result.get("error_log")
    )

    return {
        "name": "workflow_errors",
        "score": 1.0 if not errors else 0.0,
        "passed": not errors,
        "error_count": len(errors),
        "errors": [
            str(error)
            for error in errors
        ],
    }


# =============================================================================
# Complete evaluation
# =============================================================================


def evaluate_case(
    case: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:

    evaluations = [
        evaluate_ticker(
            case,
            result,
        ),

        evaluate_agent_routing(
            case,
            result,
        ),

        evaluate_report_structure(
            result,
        ),

        evaluate_report_ticker(
            result,
        ),

        evaluate_fallback(
            case,
            result,
        ),

        evaluate_sentiment_completeness(
            case,
            result,
        ),

        evaluate_data_quality(
            result,
        ),

        evaluate_grounding(
            result,
        ),

        evaluate_no_future_prediction(
            result,
        ),

        evaluate_workflow_errors(
            result,
        ),
    ]

    # Routing is diagnostic and therefore excluded from the overall score.
    scoring_evaluations = [
        item
        for item in evaluations
        if not item.get(
            "diagnostic",
            False,
        )
        and item.get(
            "applicable",
            True,
        )
    ]

    scores = [
        float(
            item["score"]
        )
        for item in scoring_evaluations
    ]

    overall_score = (
        sum(scores) / len(scores)
        if scores
        else 0.0
    )

    # Only non-diagnostic evaluators determine case pass/fail.
    passed = all(
        bool(
            item["passed"]
        )
        for item in scoring_evaluations
    )

    return {
        "case_id": case.get("id"),
        "query": case.get("query"),
        "expected_ticker": case.get(
            "expected_ticker"
        ),
        "actual_ticker": result.get(
            "ticker"
        ),
        "overall_score": round(
            overall_score,
            4,
        ),
        "passed": passed,
        "evaluations": evaluations,
    }
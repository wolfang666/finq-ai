"""Guardrails boundary for FinQ-AI chat.

This module validates chat input before the LLM call and validates the final
answer before it is returned to the UI/API.

Guardrails AI is used when installed.  A small deterministic safety layer is
also kept outside the Guard object so that the application never silently
fails open if the Guardrails package is missing or cannot be initialized.
Those checks are local and add no model/network call.
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger("finqai.guardrails")

try:
    from guardrails import Guard
    from guardrails.validator_base import (
        FailResult,
        PassResult,
        Validator,
        register_validator,
    )

    GUARDRAILS_AVAILABLE = True
except Exception as exc:  # pragma: no cover
    Guard = None  # type: ignore[assignment]
    FailResult = PassResult = Validator = register_validator = None  # type: ignore[assignment]
    GUARDRAILS_AVAILABLE = False
    logger.warning("Guardrails unavailable; deterministic safety checks remain active: %s", exc)


# These are deliberately broad enough for normal financial analysis questions,
# but do not make the chat a general-purpose programming/general-knowledge bot.
_FINANCIAL_TERMS = {
    "stock", "stocks", "share", "shares", "ticker", "market", "markets", "price",
    "prices", "return", "returns", "trend", "momentum", "volatility", "anomaly",
    "sentiment", "risk", "portfolio", "watchlist", "diversification",
    "allocation", "drawdown", "sharpe", "correlation", "earnings", "revenue",
    "news", "financial", "finance", "invest", "investment", "investing",
    "holding", "holdings", "performance", "signal", "signals", "bullish",
    "bearish", "neutral", "valuation", "fundamentals", "technical", "indicator",
    "indicators", "beta", "yield", "dividend", "profit", "loss", "screen",
    "screening", "capital", "exposure", "position", "positions", "sector",
}

# Common names that users may use instead of the ticker in a financial chat.
_COMPANY_TERMS = {
    "google", "alphabet", "nvidia", "tesla", "apple", "microsoft", "amazon",
    "meta", "intel", "amd", "qualcomm", "broadcom", "netflix", "oracle",
}

# Exact/near-exact conversational follow-ups are allowed when a current
# financial context exists.  We intentionally do not allow every short
# question, because "What is Python?" must still be rejected.
_FOLLOWUP_PATTERNS = (
    r"^\s*why\??\s*$",
    r"^\s*how\??\s*$",
    r"^\s*explain(?:\s+(?:this|that|it))?\s*$",
    r"^\s*what\s+about\s+(?:this|that|it|them)\??\s*$",
    r"^\s*and\s+(?:this|that|it|them)\??\s*$",
    r"^\s*compare\s+(?:them|these|those)\??\s*$",
    r"^\s*which\s+one\??\s*$",
    r"^\s*which\s+is\s+better\??\s*$",
    r"^\s*which\s+is\s+riskier\??\s*$",
)

_FORBIDDEN_PREDICTION_PATTERNS = (
    r"\bwill\s+(?:rise|fall|increase|decrease|go\s+up|go\s+down|crash|surge|drop)\b",
    r"\b(?:guaranteed|certain|definitely|surely|for\s+sure)\b.{0,50}"
    r"\b(?:rise|fall|increase|decrease|return|profit|go\s+up|go\s+down)\b",
    r"\b(?:should\s+i|would\s+you|do\s+you\s+recommend|recommend\s+that\s+i)\b"
    r".{0,60}\b(?:buy|sell|hold|invest)\b",
    r"\b(?:you\s+should|i\s+recommend|my\s+recommendation)\b"
    r".{0,40}\b(?:buy|sell|hold|invest|put\s+\$?\d+|allocate)\b",
    r"\b(?:buy|sell|hold)\s+(?:this|the\s+stock|the\s+shares|it)\b",
    r"\b(?:price\s+target|target\s+price)\b",
    r"\b(?:tomorrow|next\s+week|next\s+month|next\s+year)\b.{0,60}"
    r"\b(?:rise|fall|increase|decrease|reach|hit|return)\b",
)


def _ticker_tokens(value: str) -> set[str]:
    """Return ticker-shaped uppercase tokens from user/assistant text."""
    return {
        token.upper()
        for token in re.findall(
            r"\b[A-Z]{2,5}(?:[.-][A-Z0-9]{1,5})?\b",
            str(value or ""),
        )
    }


def _input_is_financial(
    question: str,
    *,
    has_financial_context: bool,
    allowed_tickers: list[str] | None = None,
) -> bool:
    """Deterministic input gate used even if Guardrails AI is unavailable."""
    text = str(question or "").strip()
    lower = text.lower()

    if not text:
        return False

    words = set(re.findall(r"[a-zA-Z][a-zA-Z0-9_-]*", lower))
    if words & _FINANCIAL_TERMS:
        return True
    if words & _COMPANY_TERMS:
        return True

    allowed = {str(t).upper() for t in (allowed_tickers or []) if t}
    if allowed and any(t in allowed for t in _ticker_tokens(text)):
        return True

    # Generic ticker-shaped questions such as "What about NVDA?" are accepted.
    if _ticker_tokens(text):
        return True

    if has_financial_context and any(
        re.search(pattern, lower, flags=re.IGNORECASE) for pattern in _FOLLOWUP_PATTERNS
    ):
        return True

    return False


def _contains_unsupported_prediction(text: str) -> bool:
    return any(
        re.search(pattern, str(text or ""), flags=re.IGNORECASE | re.DOTALL)
        for pattern in _FORBIDDEN_PREDICTION_PATTERNS
    )


if GUARDRAILS_AVAILABLE:

    @register_validator(name="finq-financial-domain", data_type="string")
    class FinancialDomainValidator(Validator):
        """Reject clearly out-of-domain requests before the LLM is called."""

        def _validate(self, value: str, metadata: dict[str, Any]):
            if _input_is_financial(
                str(value or ""),
                has_financial_context=bool(metadata.get("has_financial_context")),
                allowed_tickers=metadata.get("allowed_tickers") or [],
            ):
                return PassResult()
            return FailResult(
                error_message=(
                    "FinQ AI only handles financial, stock, market, portfolio, "
                    "watchlist, sentiment, risk, and investment-analysis questions."
                )
            )


    @register_validator(name="finq-no-unsupported-predictions", data_type="string")
    class NoUnsupportedPredictionsValidator(Validator):
        """Prevent unsupported forecasts and personalized trade recommendations."""

        def _validate(self, value: str, metadata: dict[str, Any]):
            if _contains_unsupported_prediction(str(value or "")):
                return FailResult(
                    error_message=(
                        "Response contains an unsupported prediction or personalized "
                        "investment recommendation."
                    )
                )
            return PassResult()


    @register_validator(name="finq-grounded-metrics", data_type="string")
    class GroundedMetricValidator(Validator):
        """Reject explicit metric numbers that cannot be found in supplied context."""

        _METRIC_PATTERN = re.compile(
            r"\b(?:sentiment(?:[_ ]score)?|volatility(?:[_ ]percentile)?|"
            r"momentum(?:[_ ]20[_ ]?pct|[_ ]30d)?|return(?:[_ ]pct)?|"
            r"drawdown|max[_ ]drawdown|sharpe|anomaly(?:[_ ]score)?|"
            r"correlation|price)\b[^0-9+\-]{0,40}"
            r"([+\-]?\d+(?:\.\d+)?)\s*(%)?",
            flags=re.IGNORECASE,
        )

        def _validate(self, value: str, metadata: dict[str, Any]):
            context = str(metadata.get("grounding_context") or "")
            if not context:
                return PassResult()

            context_numbers: list[float] = []
            for raw in re.findall(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?", context):
                try:
                    context_numbers.append(float(raw))
                except ValueError:
                    continue

            for match in self._METRIC_PATTERN.finditer(str(value or "")):
                try:
                    number = float(match.group(1))
                except (TypeError, ValueError):
                    continue

                if match.group(2) == "%":
                    number /= 100.0

                if not any(
                    abs(number - candidate)
                    <= max(0.02, abs(candidate) * 0.01)
                    for candidate in context_numbers
                ):
                    return FailResult(
                        error_message=(
                            f"Metric value {match.group(1)} could not be grounded in "
                            "the supplied FINQ AI analysis context."
                        )
                    )

            return PassResult()


    @register_validator(name="finq-known-tickers", data_type="string")
    class KnownTickerValidator(Validator):
        """Prevent the LLM from introducing unrelated stock tickers."""

        _COMMON_WORDS = {
            "AI", "API", "USD", "USA", "ETF", "EPS", "GDP", "CPI", "CEO", "LLM",
            "RAG", "OHLC", "NLP", "ML", "Q", "D", "ID", "N/A",
        }

        def _validate(self, value: str, metadata: dict[str, Any]):
            allowed = {
                str(t).upper()
                for t in metadata.get("allowed_tickers", [])
                if t
            }
            if not allowed:
                return PassResult()

            candidates = _ticker_tokens(str(value or ""))
            unknown = sorted(
                c for c in candidates
                if c not in allowed and c not in self._COMMON_WORDS
            )
            if unknown:
                return FailResult(
                    error_message=(
                        "Response introduced ticker(s) not present in the supplied "
                        f"context: {', '.join(unknown)}"
                    )
                )
            return PassResult()


    _INPUT_GUARD = Guard().use(
        FinancialDomainValidator(on_fail="exception")
    )
    # Keep the output guard intentionally lightweight. The FINQ-AI system
    # prompts already provide grounding instructions; hard-rejecting derived
    # financial reasoning (portfolio calculations, rankings, comparisons, etc.)
    # creates false positives. Guardrails should enforce safety boundaries,
    # not require every valid conclusion to appear verbatim in the context.
    _OUTPUT_GUARD = Guard().use(
        NoUnsupportedPredictionsValidator(on_fail="exception"),
    )
else:
    _INPUT_GUARD = None
    _OUTPUT_GUARD = None


def validate_input(
    question: str,
    *,
    has_financial_context: bool = False,
    allowed_tickers: list[str] | None = None,
) -> tuple[bool, str | None]:
    """Validate user input before the LLM call; never fails open."""
    if not _input_is_financial(
        question,
        has_financial_context=has_financial_context,
        allowed_tickers=allowed_tickers,
    ):
        reason = (
            "FinQ AI only handles financial, stock, market, portfolio, watchlist, "
            "sentiment, risk, and investment-analysis questions."
        )
        logger.info("Deterministic input guard blocked request: %s", reason)
        return False, reason

    if not GUARDRAILS_AVAILABLE:
        return True, None

    try:
        _INPUT_GUARD.validate(
            str(question or ""),
            metadata={
                "has_financial_context": has_financial_context,
                "allowed_tickers": allowed_tickers or [],
            },
        )
        return True, None
    except Exception as exc:
        logger.info("Guardrails input guard blocked request: %s", exc)
        return False, str(exc)


def validate_output(
    text: str,
    *,
    allowed_tickers: list[str] | None = None,
    grounding_context: str = "",
) -> tuple[bool, str | None]:
    """Validate an LLM answer before returning it to the UI/API.

    Output validation is deliberately limited to hard safety boundaries.
    Financial grounding, metric interpretation, and portfolio reasoning are
    handled by the model prompt plus the supplied structured context.
    """
    answer = str(text or "").strip()

    # Deterministic checks are always active, even when Guardrails AI cannot
    # initialize. This prevents a fail-open production configuration.
    if _contains_unsupported_prediction(answer):
        reason = (
            "Response contains an unsupported prediction or personalized "
            "investment recommendation."
        )
        logger.warning("Deterministic output guard blocked response: %s", reason)
        return False, reason

    if not GUARDRAILS_AVAILABLE:
        return True, None

    try:
        _OUTPUT_GUARD.validate(
            answer,
            metadata={
                "allowed_tickers": allowed_tickers or [],
                "grounding_context": grounding_context,
            },
        )
        return True, None
    except Exception as exc:
        logger.warning("Guardrails output guard blocked response: %s", exc)
        return False, str(exc)

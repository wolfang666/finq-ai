"""
ai_core/orchestration/langgraph_workflow.py

FinQ-AI LangGraph orchestration.

Flow:

    START
      ↓
    ticker_resolver
      ↓
    supervisor
      ↓
    selected specialist
      ↓
    supervisor
      ↓
    ...
      ↓
    report
      ↓
    supervisor
      ↓
    END

Natural-language ticker resolution:

    "Analyse Nvidia current market behaviour"
                ↓
              NVDA

    "Analyse Palantir sentiment"
                ↓
              PLTR

    "What's happening with Apple?"
                ↓
              AAPL

Ticker resolution is delegated to the dynamic Yahoo Finance resolver in agent_tools.py.
"""

import json
import logging
import re
import time

from datetime import datetime, timezone
from typing import Annotated, Any, TypedDict


# =============================================================================
# LangChain
# =============================================================================

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    BaseMessage,
)

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from langgraph.graph.message import add_messages

from langgraph.prebuilt import create_react_agent

from langgraph.checkpoint.memory import MemorySaver


# =============================================================================
# FinQ-AI configuration
# =============================================================================

from ai_core.config.agent_config import (
    get_llm,
    AGENT_CONFIGS,
    SENTIMENT_LLM_MODEL,
)


# =============================================================================
# FinQ-AI tools
# =============================================================================

from ai_core.tools.agent_tools import (
    resolve_ticker,
    get_market_analysis,
    get_sentiment_context,
    RESEARCH_TOOLS,
    SENTIMENT_TOOLS,
    ANOMALY_TOOLS,
    REPORT_TOOLS,
)


# =============================================================================
# Logging
# =============================================================================

logger = logging.getLogger(
    "finqai.workflow"
)

from ai_core.guardrails_layer import validate_output
from ai_core.observability.mlflow_tracing import (
    initialize as initialize_mlflow,
    trace_run,
    set_span_output,
)


# =============================================================================
# State
# =============================================================================

class FinQAIState(TypedDict):

    # -------------------------------------------------------------------------
    # User request
    # -------------------------------------------------------------------------

    query: str

    # Canonical symbols only.
    symbols: list[str]

    # Primary resolved ticker (backward compatibility).
    ticker: str

    # All resolved tickers for multi-security analysis.
    tickers: list[str]

    # Resolver metadata.
    ticker_resolution: dict

    # Current analysis date.
    analysis_date: str

    # -------------------------------------------------------------------------
    # Message history
    # -------------------------------------------------------------------------

    messages: Annotated[
        list[BaseMessage],
        add_messages,
    ]

    # -------------------------------------------------------------------------
    # Agent outputs
    # -------------------------------------------------------------------------

    research_findings: dict

    sentiment_analysis: dict

    anomaly_results: dict

    final_report: dict

    # -------------------------------------------------------------------------
    # Workflow control
    # -------------------------------------------------------------------------

    next_agent: str

    completed_agents: list[str]

    data_quality: dict

    error_log: list[str]

    # -------------------------------------------------------------------------
    # Metadata
    # -------------------------------------------------------------------------

    workflow_started_at: str

    workflow_version: str


# =============================================================================
# Ticker validation
# =============================================================================

def _looks_like_ticker(
    value: str,
) -> bool:
    """
    Determine whether a value looks like an actual ticker.

    Valid examples:

        NVDA
        AAPL
        AMD
        TSLA
        BRK-B
        RELIANCE.NS

    Invalid examples:

        Nvidia
        Palantir
        Analyse Nvidia
        Analyse Nvidia current market behaviour...
    """

    if not isinstance(
        value,
        str,
    ):
        return False

    value = value.strip().upper()

    if not value:
        return False

    # Yahoo Finance supports symbols longer than the common 1-5 character
    # US tickers, especially for international exchanges. Keep validation
    # permissive enough for direct user input while still rejecting natural
    # language. Examples: AAPL, NVDA, BRK-B, RELIANCE.NS, TATAMOTORS.NS.
    pattern = (
        r"[A-Z0-9]{1,15}"
        r"(?:[.-][A-Z0-9]{1,6})?"
    )

    return bool(
        re.fullmatch(
            pattern,
            value,
        )
    )


# =============================================================================
# Initial state
# =============================================================================

def make_initial_state(
    query: str,
    symbols=None,
) -> FinQAIState:
    """
    Create initial workflow state.

    IMPORTANT:

    Natural-language queries must NOT be copied into `symbols`.

    Only values that actually look like ticker symbols are accepted.

    Therefore:

        symbols=None

    is the normal mode for the FinQ AI UI.

    Example:

        query =
            "Analyse Nvidia current market behaviour"

        symbols =
            None

    becomes:

        query =
            "Analyse Nvidia current market behaviour"

        symbols =
            []

    The ticker resolver then converts the query to:

        NVDA
    """

    clean_symbols = []

    # -------------------------------------------------------------------------
    # Only accept actual ticker-like values.
    # -------------------------------------------------------------------------

    if symbols:

        # Handle accidental single-string input safely.
        if isinstance(
            symbols,
            str,
        ):
            candidate_symbols = [
                symbols
            ]

        else:
            candidate_symbols = symbols

        for symbol in candidate_symbols:

            if not isinstance(
                symbol,
                str,
            ):
                continue

            symbol = (
                symbol
                .strip()
                .upper()
            )

            if _looks_like_ticker(
                symbol
            ):

                clean_symbols.append(
                    symbol
                )

    # Remove duplicates while preserving order.
    clean_symbols = list(
        dict.fromkeys(
            clean_symbols
        )
    )

    # -------------------------------------------------------------------------
    # Message
    # -------------------------------------------------------------------------

    if clean_symbols:

        message_text = (
            f"Analyse: {query}\n"
            f"Explicit symbols: "
            f"{', '.join(clean_symbols)}"
        )

    else:

        message_text = (
            f"Analyse: {query}"
        )

    return FinQAIState(

        query=query,

        symbols=clean_symbols,

        ticker="",

        tickers=clean_symbols,

        ticker_resolution={},

        analysis_date=(
            datetime.now(
                timezone.utc
            )
            .date()
            .isoformat()
        ),

        messages=[
            HumanMessage(
                content=message_text
            )
        ],

        research_findings={},

        sentiment_analysis={},

        anomaly_results={},

        final_report={},

        next_agent="ticker_resolver",

        completed_agents=[],

        data_quality={},

        error_log=[],

        workflow_started_at=(
            datetime.now(
                timezone.utc
            ).isoformat()
        ),

        workflow_version="1.2",

    )


# =============================================================================
# Ticker Resolver Node
# =============================================================================

def ticker_resolver_node(
    state: FinQAIState,
) -> dict:
    """
    Resolve the primary ticker.

    Priority:

        1. Explicit valid ticker supplied by caller
        2. Natural-language query

    Example:

        symbols=["NVDA"]
            -> NVDA

        symbols=None
        query="Analyse Nvidia"
            -> NVDA
    """

    query = (
        state.get(
            "query",
            "",
        )
        or ""
    ).strip()

    # Normalize common English possessives so inputs such as
    # "Nvidia's sentiment" become "Nvidia sentiment" before the
    # ticker resolver sees them. This also handles curly apostrophes.
    resolver_query = re.sub(
        r"(?i)([A-Za-z0-9.-]+)[’']s\b",
        r"\1",
        query,
    )

    supplied_symbols = (
        state.get(
            "symbols",
            [],
        )
        or []
    )

    # =========================================================================
    # STEP 1 — Explicit ticker
    # =========================================================================

    valid_symbols = []

    for symbol in supplied_symbols:

        if not isinstance(
            symbol,
            str,
        ):
            continue

        symbol = (
            symbol
            .strip()
            .upper()
        )

        if _looks_like_ticker(
            symbol
        ):

            valid_symbols.append(
                symbol
            )

    if valid_symbols:

        ticker = valid_symbols[0]

        logger.info(
            "TickerResolver: explicit ticker=%s",
            ticker,
        )

        return {

            "ticker": ticker,

            "symbols": valid_symbols,

            "ticker_resolution": {
                "success": True,
                "ticker": ticker,
                "method": "explicit",
                "query": query,
            },

            "completed_agents": (
                state.get(
                    "completed_agents",
                    [],
                )
                + [
                    "ticker_resolver"
                ]
            ),

        }

    # =========================================================================
    # STEP 2 — Natural-language resolution
    # =========================================================================

    logger.info(
        "TickerResolver: natural-language query=%s",
        query,
    )

    if not query:

        return {

            "ticker": "",

            "symbols": [],

            "ticker_resolution": {
                "success": False,
                "error": (
                    "Empty query."
                ),
            },

            "completed_agents": (
                state.get(
                    "completed_agents",
                    [],
                )
                + [
                    "ticker_resolver"
                ]
            ),

            "error_log": (
                state.get(
                    "error_log",
                    [],
                )
                + [
                    (
                        "TickerResolver: "
                        "Empty query."
                    )
                ]
            ),

        }

    try:

        # ---------------------------------------------------------------------
        # Call dynamic Yahoo Finance resolver.
        # ---------------------------------------------------------------------

        raw_result = resolve_ticker.invoke(
            {
                "query": resolver_query,
            }
        )

        # ---------------------------------------------------------------------
        # Normalize result.
        # ---------------------------------------------------------------------

        if isinstance(
            raw_result,
            str,
        ):

            try:

                resolution = json.loads(
                    raw_result
                )

            except json.JSONDecodeError:

                resolution = {
                    "success": False,
                    "error": raw_result,
                }

        elif isinstance(
            raw_result,
            dict,
        ):

            resolution = raw_result

        else:

            resolution = {
                "success": False,
                "error": (
                    "Unexpected ticker "
                    "resolver output."
                ),
            }

        # ---------------------------------------------------------------------
        # Check success.
        # ---------------------------------------------------------------------

        if not resolution.get(
            "success",
            False,
        ):

            error_message = resolution.get(
                "error",
                "Unable to resolve ticker.",
            )

            logger.error(
                "TickerResolver failed: %s",
                error_message,
            )

            return {

                "ticker": "",

                "symbols": [],

                "ticker_resolution":
                    resolution,

                "completed_agents": (
                    state.get(
                        "completed_agents",
                        [],
                    )
                    + [
                        "ticker_resolver"
                    ]
                ),

                "error_log": (
                    state.get(
                        "error_log",
                        [],
                    )
                    + [
                        (
                            "TickerResolver: "
                            f"{error_message}"
                        )
                    ]
                ),

            }

        # ---------------------------------------------------------------------
        # Extract all resolved tickers.
        # ---------------------------------------------------------------------

        resolved_tickers = resolution.get("tickers")
        if not isinstance(resolved_tickers, list):
            resolved_tickers = []

        resolved_tickers = [
            str(value).strip().upper()
            for value in resolved_tickers
            if _looks_like_ticker(str(value).strip().upper())
        ]
        resolved_tickers = list(dict.fromkeys(resolved_tickers))

        ticker = str(
            resolution.get(
                "ticker",
                resolved_tickers[0] if resolved_tickers else "",
            )
        ).strip().upper()

        if ticker and ticker not in resolved_tickers and _looks_like_ticker(ticker):
            resolved_tickers.insert(0, ticker)

        # The primary ticker is always the first resolved ticker.
        if resolved_tickers:
            ticker = resolved_tickers[0]

        # ---------------------------------------------------------------------
        # Never allow natural language to become a ticker.
        # ---------------------------------------------------------------------

        if not _looks_like_ticker(
            ticker
        ):

            logger.error(
                (
                    "TickerResolver returned "
                    "invalid ticker: %r"
                ),
                ticker,
            )

            return {

                "ticker": "",

                "symbols": [],

                "ticker_resolution": {
                    **resolution,
                    "success": False,
                    "error": (
                        "Resolver returned "
                        "an invalid ticker."
                    ),
                },

                "completed_agents": (
                    state.get(
                        "completed_agents",
                        [],
                    )
                    + [
                        "ticker_resolver"
                    ]
                ),

                "error_log": (
                    state.get(
                        "error_log",
                        [],
                    )
                    + [
                        (
                            "TickerResolver: "
                            "Invalid ticker returned."
                        )
                    ]
                ),

            }

        # ---------------------------------------------------------------------
        # Successful resolution.
        # ---------------------------------------------------------------------

        logger.info(
            "TickerResolver: %s -> %s",
            query,
            ticker,
        )

        return {

            "ticker": ticker,

            "tickers": resolved_tickers,

            "symbols": resolved_tickers,

            "ticker_resolution": {
                **resolution,
                "success": True,
                "ticker": ticker,
                "tickers": resolved_tickers,
                "method": (
                    "natural_language"
                ),
            },

            "completed_agents": (
                state.get(
                    "completed_agents",
                    [],
                )
                + [
                    "ticker_resolver"
                ]
            ),

        }

    except Exception as exc:

        logger.exception(
            "TickerResolver crashed."
        )

        return {

            "ticker": "",

            "symbols": [],

            "ticker_resolution": {
                "success": False,
                "error": str(exc),
            },

            "completed_agents": (
                state.get(
                    "completed_agents",
                    [],
                )
                + [
                    "ticker_resolver"
                ]
            ),

            "error_log": (
                state.get(
                    "error_log",
                    [],
                )
                + [
                    (
                        "TickerResolver: "
                        f"{str(exc)}"
                    )
                ]
            ),

        }


# =============================================================================
# Supervisor
# =============================================================================

def supervisor_node(
    state: FinQAIState,
) -> dict:
    """
    Query-aware Supervisor.

    Market questions:
        anomaly -> report

    News questions:
        research -> report

    Sentiment questions:
        sentiment -> report

    Ambiguous questions:
        research -> sentiment -> anomaly -> report
    """

    completed = set(
        state.get(
            "completed_agents",
            [],
        )
    )

    query = (
        state.get(
            "query",
            "",
        )
        or ""
    ).lower()

    ticker = state.get(
        "ticker",
        "",
    )
    tickers = state.get("tickers") or state.get("symbols") or ([ticker] if ticker else [])

    # =========================================================================
    # Do not continue without ticker.
    # =========================================================================

    if not ticker:

        logger.error(
            "Supervisor: no ticker was resolved."
        )

        return {

            "next_agent": "FINISH",

            "error_log": (
                state.get(
                    "error_log",
                    [],
                )
                + [
                    (
                        "Supervisor: "
                        "No ticker was resolved."
                    )
                ]
            ),

        }

    # =========================================================================
    # Already finished
    # =========================================================================

    if "report" in completed:

        return {
            "next_agent": "FINISH"
        }

    # =========================================================================
    # Detect query intent
    # =========================================================================

    market_keywords = [
        "market",
        "trend",
        "volatility",
        "anomaly",
        "momentum",
        "price behaviour",
        "price behavior",
        "seasonality",
        "technical",
        "technical analysis",
        "market behavior",
        "market behaviour",
    ]

    news_keywords = [
        "news",
        "headline",
        "headlines",
        "recent events",
        "latest events",
        "what happened",
        "press",
        "announcement",
    ]

    sentiment_keywords = [
        "sentiment",
        "mood",
        "bullish sentiment",
        "bearish sentiment",
        "market mood",
    ]



    has_market = any(
        keyword in query
        for keyword in market_keywords
    )

    has_sentiment = any(
        keyword in query
        for keyword in sentiment_keywords
    )

    # Combined queries must execute both specialists. The previous
    # market-first routing caused queries such as
    # "Analyse Nvidia's sentiment and current market behavior"
    # to skip SentimentAgent entirely.
    if has_market and has_sentiment:
        plan = [
            "sentiment",
            "anomaly",
            "report",
        ]

    elif has_market:
        plan = [
            "anomaly",
            "report",
        ]

    elif has_sentiment:
        # An explicit sentiment request remains a sentiment task even when
        # the query mentions news/headlines/recent events. The sentiment
        # specialist is responsible for deriving sentiment from the
        # available evidence; generic research is only selected when news
        # is requested without an explicit sentiment intent.
        plan = [
            "sentiment",
            "report",
        ]

    elif any(
        keyword in query
        for keyword in news_keywords
    ):
        plan = [
            "research",
            "report",
        ]

    elif any(keyword in query for keyword in news_keywords):
        plan = ["research", "report"]

    else:
        plan = [
            "research",
            "sentiment",
            "anomaly",
            "report",
        ]

    # =========================================================================
    # Find next unfinished agent.
    # =========================================================================

    for agent_name in plan:

        if agent_name not in completed:

            logger.info(
                (
                    "Supervisor -> %s "
                    "| ticker=%s | tickers=%s"
                ),
                agent_name,
                ticker,
                tickers,
            )

            return {
                "next_agent":
                    agent_name
            }

    return {
        "next_agent": "FINISH"
    }


# =============================================================================
# Supervisor routing
# =============================================================================

def route_after_supervisor(
    state: FinQAIState,
) -> str:

    next_agent = state.get(
        "next_agent",
        "FINISH",
    )

    if next_agent == "FINISH":

        return END

    return next_agent


# =============================================================================
# Agent output parsing
# =============================================================================

def _fallback_report(state: FinQAIState, ticker: str) -> dict:
    """Build a deterministic report when the report LLM is unavailable or malformed.

    The fallback uses only specialist outputs already present in state. It is
    deliberately descriptive and never predicts prices or invents evidence.
    """
    sentiment = state.get("sentiment_analysis") or {}
    market = state.get("anomaly_results") or {}
    if not isinstance(sentiment, dict):
        sentiment = {}
    if not isinstance(market, dict):
        market = {}

    overall = sentiment.get("overall_sentiment") or "unavailable"
    score = sentiment.get("sentiment_score", sentiment.get("sentiment_index"))
    confidence = sentiment.get("confidence") or "low"
    trend = market.get("trend")
    if isinstance(trend, dict):
        trend_name = trend.get("trend") or "unavailable"
        momentum = trend.get("momentum_20_pct")
    else:
        trend_name = trend or "unavailable"
        momentum = market.get("momentum_20_pct")
    volatility = market.get("volatility") or {}
    if not isinstance(volatility, dict):
        volatility = {}
    regime = volatility.get("regime") or market.get("volatility_regime") or "unavailable"
    anomaly = market.get("anomaly") or market.get("anomaly_results") or {}
    if not isinstance(anomaly, dict):
        anomaly = {}

    positive = sentiment.get("positive_signals") if isinstance(sentiment.get("positive_signals"), list) else []
    negative = sentiment.get("negative_signals") if isinstance(sentiment.get("negative_signals"), list) else []
    themes = sentiment.get("key_themes") if isinstance(sentiment.get("key_themes"), list) else []

    if not positive and sentiment.get("positive_count") is not None:
        positive = [f"{sentiment.get('positive_count')} positive article(s) among {sentiment.get('article_count', 'available')} analysed"]
    if not negative and sentiment.get("negative_count") is not None:
        negative = [f"{sentiment.get('negative_count')} negative article(s) among {sentiment.get('article_count', 'available')} analysed"]

    momentum_text = ""
    try:
        momentum_text = f" 20-day momentum is {float(momentum):+.2f}%." if momentum is not None else ""
    except (TypeError, ValueError):
        pass

    executive = (
        f"{ticker} currently shows {str(trend_name).replace('_', ' ')} market behaviour "
        f"with {str(regime).replace('_', ' ')} volatility. Sentiment is {overall}."
        f"{momentum_text}"
    )

    return {
        "ticker": ticker,
        "executive_summary": executive,
        "key_findings": [
            f"Trend: {str(trend_name).replace('_', ' ')}.",
            f"Volatility regime: {str(regime).replace('_', ' ')}.",
            f"Sentiment: {overall}" + (f" ({float(score):+.3f})" if isinstance(score, (int, float)) else "."),
        ],
        "risk_factors": [
            f"Anomaly status: {'detected' if anomaly.get('is_anomaly') else 'clear'}."
        ],
        "sentiment_assessment": {
            **sentiment,
            "overall_sentiment": overall,
            "sentiment_score": score,
            "confidence": confidence,
            "positive_signals": positive,
            "negative_signals": negative,
            "key_themes": themes,
        },
        "anomaly_alerts": ["Current anomaly signal requires attention."] if anomaly.get("is_anomaly") else [],
        "observations": [],
        "data_quality_score": 0.5 if not sentiment.get("available", True) else 0.8,
        "fallback": True,
    }



def _parse_agent_json(
    output_text: str,
    ticker: str,
) -> dict:
    """Parse agent JSON robustly, including structured content and truncation."""

    # LangChain providers may return content as a string or as a list of
    # content blocks. Normalize both forms before parsing.
    if isinstance(output_text, list):
        parts = []
        for block in output_text:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text_value = block.get("text") or block.get("content")
                if isinstance(text_value, str):
                    parts.append(text_value)
        text = "".join(parts).strip()
    else:
        text = str(output_text or "").strip()

    if not text:
        return {
            "ticker": ticker,
            "parsed": False,
        }

    def _accept(value: Any) -> dict | None:
        if not isinstance(value, dict):
            return None
        value.setdefault("ticker", ticker)
        value["parsed"] = True
        return value

    # 1. Plain JSON.
    try:
        value = _accept(json.loads(text))
        if value is not None:
            return value
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    # 2. Markdown JSON code fence.
    fenced = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fenced:
        try:
            value = _accept(json.loads(fenced.group(1)))
            if value is not None:
                return value
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    # 3. JSON object embedded in surrounding text. Try each opening brace
    # rather than relying on the final closing brace, which can belong to a
    # later non-JSON object or be absent when the model output is truncated.
    starts = [m.start() for m in re.finditer(r"\{", text)]
    for start_pos in starts:
        candidate = text[start_pos:]
        end = candidate.rfind("}")
        if end <= 0:
            continue
        try:
            value = _accept(json.loads(candidate[:end + 1]))
            if value is not None:
                return value
        except (json.JSONDecodeError, TypeError, ValueError):
            continue

    # 4. Best-effort extraction from truncated JSON. This is intentionally
    # limited to fields in the sentiment schema; it never invents values.
    partial: dict[str, Any] = {"ticker": ticker}

    def _extract_string(key: str):
        pattern = (
            r'"' + re.escape(key) +
            r'"\s*:\s*"((?:\\.|[^"\\])*)(?:"|$)'
        )
        match = re.search(pattern, text, flags=re.DOTALL)
        if not match:
            return None
        raw = match.group(1)
        try:
            return json.loads('"' + raw + '"')
        except (json.JSONDecodeError, TypeError, ValueError):
            return raw

    def _extract_number(key: str):
        match = re.search(
            r'"' + re.escape(key) + r'"\s*:\s*(-?\d+(?:\.\d+)?)',
            text,
        )
        if not match:
            return None
        try:
            return float(match.group(1))
        except ValueError:
            return None

    def _extract_array(key: str):
        match = re.search(
            r'"' + re.escape(key) + r'"\s*:\s*(\[[^\]]*\])',
            text,
            flags=re.DOTALL,
        )
        if not match:
            return None
        try:
            value = json.loads(match.group(1))
            return value if isinstance(value, list) else None
        except (json.JSONDecodeError, TypeError, ValueError):
            return None

    for key in (
        "ticker",
        "overall_sentiment",
        "market_bias",
        "signal_relationship",
        "confidence",
        "data_source",
        "evidence_summary",
    ):
        value = _extract_string(key)
        if value is not None:
            partial[key] = value

    score = _extract_number("sentiment_score")
    if score is not None:
        partial["sentiment_score"] = score

    for key in (
        "positive_signals",
        "negative_signals",
        "key_themes",
        "sources",
    ):
        value = _extract_array(key)
        if value is not None:
            partial[key] = value

    meaningful = {
        "overall_sentiment",
        "sentiment_score",
        "market_bias",
        "signal_relationship",
        "confidence",
        "evidence_summary",
        "positive_signals",
        "negative_signals",
        "key_themes",
        "sources",
        "data_source",
    }

    if any(key in partial for key in meaningful):
        partial["parsed"] = True
        partial["partial_parse"] = True
        partial["raw_output"] = text
        return partial

    return {
        "raw_output": text,
        "parsed": False,
        "ticker": ticker,
    }


# =============================================================================
# Authoritative Sentiment Recovery
# =============================================================================

def _recover_sentiment_from_tool(
    ticker: str,
    existing: dict | None = None,
) -> dict:
    """
    Recover/complete sentiment output directly from the authoritative
    FinBERT sentiment tool when the SentimentAgent LLM response is malformed,
    truncated, or incomplete.

    The LLM is still used for orchestration/interpretation, but the numerical
    sentiment evidence comes from get_sentiment_context(). This prevents an
    intermittent malformed LLM response from turning a valid sentiment
    analysis into `parsed=False` or `unavailable`.
    """
    base = dict(existing) if isinstance(existing, dict) else {}

    if not ticker:
        return base

    try:
        raw = get_sentiment_context.invoke({"symbol": ticker})

        if isinstance(raw, str):
            try:
                tool_data = json.loads(raw)
            except (json.JSONDecodeError, TypeError, ValueError):
                tool_data = None
        elif isinstance(raw, dict):
            tool_data = raw
        else:
            tool_data = None

        if not isinstance(tool_data, dict):
            return base

        # Some tool wrappers may nest the actual result.
        candidates = [tool_data]
        for key in ("sentiment", "sentiment_analysis", "result", "data"):
            nested = tool_data.get(key)
            if isinstance(nested, dict):
                candidates.append(nested)

        authoritative = next(
            (
                candidate
                for candidate in candidates
                if any(
                    key in candidate
                    for key in (
                        "overall_sentiment",
                        "sentiment_score",
                        "sentiment_index",
                        "positive_count",
                        "negative_count",
                    )
                )
            ),
            tool_data,
        )

        # Copy evidence fields from the authoritative tool result only when
        # they exist. Existing LLM interpretation is retained for qualitative
        # fields that the tool does not provide.
        evidence_keys = (
            "ticker",
            "overall_sentiment",
            "sentiment_score",
            "sentiment_index",
            "positive_signals",
            "negative_signals",
            "positive_count",
            "negative_count",
            "article_count",
            "key_themes",
            "evidence_summary",
            "sources",
            "data_source",
            "available",
        )

        for key in evidence_keys:
            value = authoritative.get(key)
            if value is not None:
                # Numerical/authoritative sentiment evidence must not be
                # replaced by an LLM-generated value.
                if key in (
                    "sentiment_score",
                    "sentiment_index",
                    "overall_sentiment",
                    "positive_count",
                    "negative_count",
                    "article_count",
                    "positive_signals",
                    "negative_signals",
                    "sources",
                    "data_source",
                    "available",
                ):
                    base[key] = value
                elif not base.get(key):
                    base[key] = value

        # The tool is authoritative for the ticker too.
        base["ticker"] = str(
            authoritative.get("ticker") or ticker
        ).strip().upper()

        # If the tool exposed a valid sentiment result, the state should not
        # be marked as malformed merely because the LLM response was bad.
        if any(
            key in base
            for key in (
                "overall_sentiment",
                "sentiment_score",
                "sentiment_index",
            )
        ):
            base["parsed"] = True
            base["sentiment_recovered"] = True
            base["sentiment_source"] = "get_sentiment_context"

        return base

    except Exception as exc:
        logger.warning(
            "Could not recover authoritative sentiment for %s: %s",
            ticker,
            exc,
        )
        return base


# =============================================================================
# Specialist Agent Factory
# =============================================================================

def _make_agent_node(
    agent_name: str,
    tools: list,
    config_key: str,
):
    """
    Build a specialist ReAct agent.

    Uses `prompt=` rather than the obsolete
    `state_modifier=` argument.
    """

    # Allow the workflow to remain compatible with either configuration
    # naming convention: legacy `anomaly` or the newer `market_analysis`.
    resolved_config_key = config_key
    if resolved_config_key not in AGENT_CONFIGS:
        if config_key == "anomaly" and "market_analysis" in AGENT_CONFIGS:
            resolved_config_key = "market_analysis"
        else:
            available = ", ".join(sorted(AGENT_CONFIGS.keys()))
            raise KeyError(
                f"Agent config '{config_key}' is not defined. "
                f"Available configs: {available}"
            )

    cfg = AGENT_CONFIGS[resolved_config_key]

    llm = get_llm(
        temperature=cfg.temperature,
        model=(
            SENTIMENT_LLM_MODEL
            if agent_name == "sentiment"
            else None
        ),
    )

    agent_executor = create_react_agent(
        model=llm,
        tools=tools,
        prompt=cfg.system_prompt,
    )

    def node_fn(
        state: FinQAIState,
    ) -> dict:

        query = state.get(
            "query",
            "",
        )

        symbols = state.get(
            "symbols",
            [],
        )

        ticker = state.get(
            "ticker",
            "",
        )

        symbol_text = (
            ", ".join(symbols)
            if symbols
            else ticker
        )

        # =====================================================================
        # Context
        # =====================================================================

        context_parts = [

            f"User query: {query}",

            f"Resolved ticker: {ticker}",

            f"Symbols: {symbol_text}",

        ]

        # =====================================================================
        # Sentiment context
        # =====================================================================

        if (
            agent_name == "sentiment"
            and state.get("research_findings")
        ):
            context_parts.append(
                "Recent research:\n"
                + str(state.get("research_findings", {}))[:4000]
            )

        # =====================================================================
        # Anomaly context
        # =====================================================================

        if (
            agent_name == "anomaly"
            and state.get(
                "sentiment_analysis"
            )
        ):

            context_parts.append(
                "Sentiment analysis:\n"
                + str(
                    state[
                        "sentiment_analysis"
                    ]
                )[:4000]
            )

        # =====================================================================
        # Authoritative market-analysis context
        # =====================================================================
        if agent_name == "anomaly" and ticker:
            try:
                market_tool_output = get_market_analysis.invoke(
                    {"symbol": ticker}
                )
                context_parts.append(
                    "Authoritative market-analysis tool result:\n"
                    + str(market_tool_output)[:8000]
                )
            except Exception as exc:
                logger.warning(
                    "Could not prefetch market analysis for %s: %s",
                    ticker,
                    exc,
                )

        # =====================================================================
        # Report context
        # =====================================================================

        if agent_name == "report":

            context_parts.append(
                "Research findings:\n"
                + str(
                    state.get(
                        "research_findings",
                        {},
                    )
                )[:4000]
            )


            context_parts.append(
                "Sentiment analysis:\n"
                + str(
                    state.get(
                        "sentiment_analysis",
                        {},
                    )
                )[:4000]
            )

            context_parts.append(
                "Anomaly results:\n"
                + str(
                    state.get(
                        "anomaly_results",
                        {},
                    )
                )[:4000]
            )

            context_parts.append(
                "Ticker resolution:\n"
                + str(
                    state.get(
                        "ticker_resolution",
                        {},
                    )
                )[:4000]
            )
            context_parts.append(
                "Resolved tickers (analyse ALL of these):\n"
                + ", ".join(
                    state.get("tickers") or state.get("symbols") or ([ticker] if ticker else [])
                )
            )

        # =====================================================================
        # Safety / scope
        # =====================================================================

        context_parts.append(
            """
IMPORTANT:

Analyse current and historical market behaviour.

Do NOT predict future prices.

Do NOT invent:
- tickers
- prices
- returns
- anomaly scores
- volatility values
- news
- sources

Use the available FinQ-AI tools.

If data is unavailable, explicitly say that
the data is unavailable.

The resolved ticker is authoritative.

For multi-ticker requests, analyse EVERY ticker in the resolved tickers list.
Do not silently drop secondary tickers. Keep findings and sentiment separated
by ticker where appropriate.
"""
        )

        task_message = HumanMessage(
            content="\n\n".join(
                context_parts
            )
        )

        logger.info(
            "%s starting | ticker=%s",
            cfg.name,
            ticker,
        )

        t0 = time.monotonic()

        try:

            with trace_run(
                f"finq.agent.{agent_name}",
                inputs={
                    "agent": agent_name,
                    "ticker": ticker,
                    "symbols": symbols,
                },
                tags={"component": "langgraph_agent", "agent": agent_name},
            ) as agent_span:
                result = agent_executor.invoke(
                    {
                        "messages": [
                            task_message
                        ]
                    },
                    config={
                        "recursion_limit":
                            cfg.max_iterations
                    },
                )

            elapsed = (
                time.monotonic()
                - t0
            )

            # =================================================================
            # Extract final AI response.
            # =================================================================

            messages = result.get(
                "messages",
                [],
            )

            last_ai = next(
                (
                    msg
                    for msg in reversed(
                        messages
                    )
                    if isinstance(
                        msg,
                        AIMessage,
                    )
                ),
                None,
            )

            output_text = (
                last_ai.content
                if last_ai
                else "{}"
            )

            # Guard user-facing report output without another model call.
            if agent_name == "report":
                allowed_report_tickers = list(dict.fromkeys(
                    state.get("tickers") or state.get("symbols") or ([ticker] if ticker else [])
                ))
                guard_ok, guard_reason = validate_output(
                    output_text,
                    allowed_tickers=allowed_report_tickers,
                    grounding_context="\n".join(context_parts),
                )
                if not guard_ok:
                    logger.warning(
                        "Report output rejected by Guardrails | ticker=%s | reason=%s",
                        ticker,
                        guard_reason,
                    )
                    output_text = "{}"

            # =================================================================
            # Parse JSON when possible.
            # =================================================================

            structured_output = _parse_agent_json(
                output_text,
                ticker,
            )

            # =================================================================
            # Authoritative sentiment recovery
            # =================================================================
            #
            # The SentimentAgent occasionally returns a malformed/truncated
            # final message after successfully using its tools. In that case
            # the FinBERT tool already contains the required evidence, so do
            # not discard it. Recover/complete the sentiment state directly
            # from the authoritative tool result.
            #
            # This also fills missing authoritative sentiment fields when the
            # LLM returned only a partial JSON object.
            #
            if agent_name == "sentiment":
                sentiment_needs_recovery = (
                    not isinstance(structured_output, dict)
                    or not structured_output.get("parsed", False)
                    or not any(
                        structured_output.get(key) is not None
                        for key in (
                            "overall_sentiment",
                            "sentiment_score",
                            "sentiment_index",
                        )
                    )
                )

                if sentiment_needs_recovery:
                    recovered_sentiment = _recover_sentiment_from_tool(
                        ticker,
                        structured_output
                        if isinstance(structured_output, dict)
                        else {},
                    )
                    if recovered_sentiment.get("parsed", False):
                        structured_output = recovered_sentiment
                else:
                    # Even when JSON parsed successfully, use the authoritative
                    # tool to prevent an LLM from replacing FinBERT evidence.
                    structured_output = _recover_sentiment_from_tool(
                        ticker,
                        structured_output,
                    )

            # =================================================================
            # Authoritative market-analysis normalization
            # =================================================================
            #
            # The market-analysis tool is the source of truth for numerical
            # market evidence. The anomaly agent is still invoked for
            # orchestration and interpretation, but its LLM response must not
            # replace valid tool evidence with a malformed/truncated response.
            #
            # get_market_analysis() stores its main values under
            # current_signal, while _fallback_report() expects trend,
            # volatility and anomaly at the top level. Normalize the tool
            # result before it is written to state["anomaly_results"].
            #
            if agent_name == "anomaly" and ticker:
                try:
                    authoritative = get_market_analysis.invoke(
                        {"symbol": ticker}
                    )

                    if isinstance(authoritative, str):
                        try:
                            authoritative = json.loads(authoritative)
                        except (json.JSONDecodeError, TypeError, ValueError):
                            authoritative = None

                    if isinstance(authoritative, dict):
                        current_signal = authoritative.get("current_signal") or {}

                        trend = (
                            authoritative.get("trend_analysis")
                            or current_signal.get("trend")
                            or {}
                        )

                        volatility = (
                            authoritative.get("volatility_regime")
                            or current_signal.get("volatility")
                            or {}
                        )

                        seasonality = (
                            authoritative.get("seasonality_analysis")
                            or current_signal.get("seasonality")
                            or {}
                        )

                        anomaly = (
                            authoritative.get("anomaly")
                            or current_signal.get("anomaly")
                            or {}
                        )

                        normalized_market = {
                            "ticker": ticker,
                            "bars": authoritative.get("bars"),
                            "date_range": authoritative.get("date_range"),
                            "date": current_signal.get("date"),
                            "return_pct": current_signal.get("return_pct"),
                            "trend": trend,
                            "momentum_20_pct": trend.get("momentum_20_pct"),
                            "volatility": volatility,
                            "volatility_regime": volatility,
                            "seasonality": seasonality,
                            "seasonality_analysis": seasonality,
                            "anomaly": anomaly,
                            "historical_anomalies": authoritative.get(
                                "historical_anomalies",
                                [],
                            ),
                            "flags": current_signal.get("flags", []),
                            "trend_analysis": authoritative.get(
                                "trend_analysis",
                                trend,
                            ),
                            "evidence": authoritative,
                            "confidence": (
                                structured_output.get("confidence", "high")
                                if isinstance(structured_output, dict)
                                else "high"
                            ),
                            "parsed": True,
                            "source": "get_market_analysis",
                        }

                        # Preserve useful qualitative interpretation from the
                        # anomaly agent, but keep numerical market evidence
                        # authoritative.
                        if isinstance(structured_output, dict):
                            for key in ("evidence", "confidence"):
                                if key in structured_output:
                                    normalized_market[key] = structured_output[key]

                        structured_output = normalized_market

                        logger.info(
                            "AnomalyAgent: normalized authoritative market "
                            "analysis for %s",
                            ticker,
                        )

                except Exception as exc:
                    logger.warning(
                        "Could not normalize authoritative market analysis "
                        "for %s: %s",
                        ticker,
                        exc,
                    )

            # A report is a user-facing contract. If the LLM returns malformed
            # JSON, an empty object, or omits the executive summary, preserve the
            # specialist evidence and build a deterministic descriptive report.
            if agent_name == "report":
                if (
                    not isinstance(structured_output, dict)
                    or not structured_output.get("executive_summary")
                ):
                    structured_output = _fallback_report(state, ticker)
                else:
                    structured_output.setdefault("ticker", ticker)
                    sentiment_block = structured_output.get("sentiment_assessment")
                    if not isinstance(sentiment_block, dict):
                        structured_output["sentiment_assessment"] = {}
                    specialist_sentiment = state.get("sentiment_analysis") or {}
                    if isinstance(specialist_sentiment, dict):
                        report_sentiment = structured_output["sentiment_assessment"]
                        for field_name in ("positive_signals", "negative_signals", "key_themes", "evidence_summary", "confidence", "market_bias", "signal_relationship", "sentiment_score", "overall_sentiment"):
                            if not report_sentiment.get(field_name) and specialist_sentiment.get(field_name) is not None:
                                report_sentiment[field_name] = specialist_sentiment.get(field_name)

            # =================================================================
            # MLflow observability
            # =================================================================

            set_span_output(
                agent_span,
                {
                    "agent": agent_name,
                    "ticker": ticker,
                    "elapsed_seconds": round(elapsed, 3),
                    "parsed": bool(
                        isinstance(structured_output, dict)
                        and structured_output.get("parsed", False)
                    ),
                    "output": structured_output,
                },
            )

            logger.info(
                (
                    "%s complete: %.1fs "
                    "| ticker=%s"
                ),
                cfg.name,
                elapsed,
                ticker,
            )

            # =================================================================
            # Map output to state field.
            # =================================================================

            output_field_map = {

                "research":
                    "research_findings",

                "sentiment":
                    "sentiment_analysis",

                "anomaly":
                    "anomaly_results",

                "report":
                    "final_report",

            }

            state_update = {

                "messages":
                    messages,

                "completed_agents": (
                    state.get(
                        "completed_agents",
                        [],
                    )
                    + [
                        agent_name
                    ]
                ),

                "ticker":
                    ticker,

                "symbols":
                    [ticker]
                    if ticker
                    else [],

            }

            field = output_field_map.get(
                agent_name
            )

            if field:

                state_update[
                    field
                ] = structured_output

            return state_update

        except Exception as exc:

            elapsed = (
                time.monotonic()
                - t0
            )

            logger.error(
                (
                    "%s failed after "
                    "%.1fs: %s"
                ),
                cfg.name,
                elapsed,
                exc,
                exc_info=True,
            )

            return {

                "completed_agents": (
                    state.get(
                        "completed_agents",
                        [],
                    )
                    + [
                        agent_name
                    ]
                ),

                "error_log": (
                    state.get(
                        "error_log",
                        [],
                    )
                    + [
                        (
                            f"{cfg.name}: "
                            f"{str(exc)}"
                        )
                    ]
                ),

                "ticker":
                    ticker,

                "symbols":
                    [ticker]
                    if ticker
                    else [],

            }

    # -------------------------------------------------------------------------
    # Multi-ticker orchestration wrapper
    # -------------------------------------------------------------------------
    # Keep the existing specialist as a single-ticker worker, then fan out
    # multi-ticker requests and aggregate the outputs by ticker. The report
    # agent remains a single invocation over the complete aggregated state.
    single_node_fn = node_fn

    def multi_ticker_node(state: FinQAIState) -> dict:
        resolved = state.get("tickers") or state.get("symbols") or []
        if not resolved:
            primary = state.get("ticker", "")
            resolved = [primary] if primary else []

        resolved = list(dict.fromkeys(
            str(symbol).strip().upper()
            for symbol in resolved
            if isinstance(symbol, str) and symbol.strip()
        ))

        if agent_name == "report" or len(resolved) <= 1:
            return single_node_fn(state)

        aggregated: dict[str, Any] = {}
        last_update: dict[str, Any] = {}
        original = dict(state)

        for symbol in resolved:
            per_ticker_state = dict(original)
            per_ticker_state["ticker"] = symbol
            per_ticker_state["tickers"] = resolved
            per_ticker_state["symbols"] = [symbol]

            # If an upstream specialist has already been fanned out, pass only
            # this ticker's evidence to the current specialist.
            for field in ("research_findings", "sentiment_analysis", "anomaly_results"):
                value = original.get(field)
                if isinstance(value, dict) and symbol in value and isinstance(value[symbol], dict):
                    per_ticker_state[field] = value[symbol]

            result = single_node_fn(per_ticker_state)
            field = {
                "research": "research_findings",
                "sentiment": "sentiment_analysis",
                "anomaly": "anomaly_results",
            }.get(agent_name)

            if field and isinstance(result.get(field), dict):
                aggregated[symbol] = result[field]
            last_update = result

        field = {
            "research": "research_findings",
            "sentiment": "sentiment_analysis",
            "anomaly": "anomaly_results",
        }.get(agent_name)

        if field:
            last_update[field] = aggregated

        last_update["ticker"] = resolved[0] if resolved else ""
        last_update["tickers"] = resolved
        last_update["symbols"] = resolved
        return last_update

    multi_ticker_node.__name__ = f"{agent_name}_node"
    return multi_ticker_node


# =============================================================================
# Specialist nodes
# =============================================================================

research_node = _make_agent_node(
    "research",
    RESEARCH_TOOLS,
    "research",
)




sentiment_node = _make_agent_node(
    "sentiment",
    SENTIMENT_TOOLS,
    "sentiment",
)


anomaly_node = _make_agent_node(
    "anomaly",
    ANOMALY_TOOLS,
    "anomaly",
)


report_node = _make_agent_node(
    "report",
    REPORT_TOOLS,
    "report",
)


# =============================================================================
# Build graph
# =============================================================================

def build_workflow(
    checkpointing: bool = True,
) -> Any:
    """
    Build the FinQ-AI graph.

    START
      ↓
    ticker_resolver
      ↓
    supervisor
      ↓
    specialist
      ↓
    supervisor
      ↓
    ...
      ↓
    report
      ↓
    supervisor
      ↓
    END
    """

    workflow = StateGraph(
        FinQAIState
    )

    # =========================================================================
    # Nodes
    # =========================================================================

    workflow.add_node(
        "ticker_resolver",
        ticker_resolver_node,
    )

    workflow.add_node(
        "supervisor",
        supervisor_node,
    )

    workflow.add_node(
        "research",
        research_node,
    )


    workflow.add_node(
        "sentiment",
        sentiment_node,
    )

    workflow.add_node(
        "anomaly",
        anomaly_node,
    )

    workflow.add_node(
        "report",
        report_node,
    )

    # =========================================================================
    # START → Resolver
    # =========================================================================

    workflow.add_edge(
        START,
        "ticker_resolver",
    )

    # =========================================================================
    # Resolver → Supervisor
    # =========================================================================

    workflow.add_edge(
        "ticker_resolver",
        "supervisor",
    )

    # =========================================================================
    # Supervisor → selected specialist
    # =========================================================================

    workflow.add_conditional_edges(
        "supervisor",

        route_after_supervisor,

        {
            "research":
                "research",

            "sentiment":
                "sentiment",

            "anomaly":
                "anomaly",

            "report":
                "report",

            END:
                END,
        },
    )

    # =========================================================================
    # Specialists → Supervisor
    # =========================================================================

    for agent in [
        "research",
        "sentiment",
        "anomaly",
        "report",
    ]:

        workflow.add_edge(
            agent,
            "supervisor",
        )

    # =========================================================================
    # Compile
    # =========================================================================

    if checkpointing:

        memory = MemorySaver()

        return workflow.compile(
            checkpointer=memory
        )

    return workflow.compile()


# =============================================================================
# Public API
# =============================================================================

def run_analysis(
    query: str,
    symbols=None,
    thread_id: str = "default",
) -> dict:
    """
    Run FinQ-AI.

    Natural-language mode:

        run_analysis(
            "Analyse Nvidia current market behaviour"
        )

    Explicit ticker mode:

        run_analysis(
            "Analyse current market behaviour",
            symbols=["NVDA"],
        )

    `symbols` is optional.
    """

    app = build_workflow(
        checkpointing=True
    )

    initial_state = make_initial_state(
        query=query,
        symbols=symbols,
    )

    config = {

        "configurable": {
            "thread_id":
                thread_id,
        },

        "recursion_limit":
            50,
    }

    logger.info(
        (
            "Starting FinQ-AI workflow | "
            "query=%s | symbols=%s | "
            "thread=%s"
        ),
        query[:120],
        symbols,
        thread_id,
    )

    t0 = time.monotonic()

    initialize_mlflow()
    with trace_run(
        "finq.analysis",
        inputs={
            "query": query[:2000],
            "symbols": symbols or [],
            "thread_id": thread_id,
        },
        tags={"component": "langgraph_workflow", "thread_id": thread_id},
    ) as workflow_span:
        final_state = app.invoke(
            initial_state,
            config=config,
        )

        set_span_output(
            workflow_span,
            {
                "ticker": final_state.get("ticker", ""),
                "tickers": final_state.get("tickers", []),
                "completed_agents": final_state.get("completed_agents", []),
                "error_count": len(final_state.get("error_log", [])),
            },
        )

    elapsed = (
        time.monotonic()
        - t0
    )

    logger.info(
        (
            "Workflow complete: "
            "%.1fs | ticker=%s | tickers=%s | "
            "agents=%s | errors=%d"
        ),
        elapsed,

        final_state.get(
            "ticker",
            "",
        ),
        final_state.get(
            "tickers",
            [],
        ),

        final_state.get(
            "completed_agents",
            [],
        ),

        len(
            final_state.get(
                "error_log",
                [],
            )
        ),
    )

    return final_state


# =============================================================================
# Local test
# =============================================================================

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s "
            "%(levelname)s "
            "%(name)s "
            "%(message)s"
        ),
    )

    result = run_analysis(

        query=(
            "Analyse Nvidia current "
            "market behaviour including "
            "trend, volatility, seasonality "
            "and anomaly status. "
            "Do not predict the future price."
        ),

        # IMPORTANT:
        # No symbols are supplied.
        # The resolver must find NVDA.
        symbols=None,

        thread_id=(
            "natural-language-test"
        ),
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "FINQ-AI ANALYSIS"
    )

    print(
        "=" * 70
    )

    print(
        "\nResolved ticker:"
    )

    print(
        result.get(
            "ticker"
        )
    )

    print(
        "\nTicker resolution:"
    )

    print(
        json.dumps(
            result.get(
                "ticker_resolution",
                {},
            ),
            indent=2,
            default=str,
        )
    )

    print(
        "\nCompleted agents:"
    )

    print(
        json.dumps(
            result.get(
                "completed_agents",
                [],
            ),
            indent=2,
        )
    )

    print(
        "\nErrors:"
    )

    print(
        json.dumps(
            result.get(
                "error_log",
                [],
            ),
            indent=2,
        )
    )

    print(
        "\nFinal report:"
    )

    print(
        json.dumps(
            result.get(
                "final_report",
                {},
            ),
            indent=2,
            default=str,
        )
    )
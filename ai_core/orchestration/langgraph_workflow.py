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

    # Primary resolved ticker.
    ticker: str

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
        # Extract ticker.
        # ---------------------------------------------------------------------

        ticker = str(
            resolution.get(
                "ticker",
                "",
            )
        ).strip().upper()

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

            "symbols": [
                ticker
            ],

            "ticker_resolution": {
                **resolution,
                "success": True,
                "ticker": ticker,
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

    elif any(
        keyword in query
        for keyword in news_keywords
    ):
        plan = [
            "research",
            "report",
        ]

    elif has_sentiment:
        plan = [
            "sentiment",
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
                    "| ticker=%s"
                ),
                agent_name,
                ticker,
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
    """Parse JSON returned by an agent, including fenced/embedded JSON."""
    if not output_text:
        return {
            "ticker": ticker,
            "parsed": False,
        }

    text = str(output_text).strip()

    # 1. Plain JSON.
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            value.setdefault("ticker", ticker)
            value["parsed"] = True
            return value
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    # 2. Markdown code fence.
    fenced = re.search(
        r"```(?:json)?\s*(\{.*\})\s*```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fenced:
        try:
            value = json.loads(fenced.group(1))
            if isinstance(value, dict):
                value.setdefault("ticker", ticker)
                value["parsed"] = True
                return value
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    # 3. JSON embedded in surrounding text.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidate = text[start:end + 1]
        try:
            value = json.loads(candidate)
            if isinstance(value, dict):
                value.setdefault("ticker", ticker)
                value["parsed"] = True
                return value
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    return {
        "raw_output": text,
        "parsed": False,
        "ticker": ticker,
    }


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
                )[:2000]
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
                allowed_report_tickers = [ticker] if ticker else []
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

    node_fn.__name__ = (
        f"{agent_name}_node"
    )

    return node_fn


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
            "%.1fs | ticker=%s | "
            "agents=%s | errors=%d"
        ),
        elapsed,

        final_state.get(
            "ticker",
            "",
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
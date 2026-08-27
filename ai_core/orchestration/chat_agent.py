"""
ai_core/orchestration/chat_agent.py

Context-aware FinQ-AI chatbot.
Handles two modes:
  1. Stock analysis follow-up (main page)
  2. Watchlist / portfolio / screening questions (watchlist page)

In both modes the LLM is an INTERPRETER of deterministic financial data —
it must not invent statistics that are not in the supplied context.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from dotenv import load_dotenv
from groq import Groq

from ai_core.guardrails_layer import validate_input, validate_output
from ai_core.observability.mlflow_tracing import (
    initialize as initialize_mlflow,
    trace_run,
    set_span_output,
)

load_dotenv()

CHAT_LLM_MODEL = os.getenv(
    "CHAT_LLM_MODEL",
    os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
logger = logging.getLogger("finqai.chat")


# ── System prompts ────────────────────────────────────────────────────────────

STOCK_ANALYSIS_PROMPT = """
You are FinQ-AI's context-aware financial analysis chatbot.

Answer follow-up questions about the CURRENT analysis only.
The supplied analysis context is authoritative for measured values.

Rules:
- Use only the supplied analysis context and conversation history.
- When multiple tickers are present in ANALYSIS TARGETS / SIGNAL SNAPSHOT, compare them directly using the supplied per-ticker data.
- The SIGNAL SNAPSHOT is deterministic market + FinBERT evidence and is authoritative for comparison fields.
- Do not invent prices, returns, indicators, sentiment scores, sources, or news.
- Do not change the FinBERT sentiment score.
- Do not claim that sentiment caused a price move unless the supplied evidence supports it.
- Distinguish measured evidence from interpretation.
- Do not predict future prices.
- Do not provide personalized investment advice.
- If the context does not contain enough information, say so clearly.
- Keep answers concise: normally 2-5 sentences.
- For multi-part analytical questions, use clean Markdown headings and short bullet lists when they improve readability.
- Use Markdown syntax normally; do NOT wrap the entire answer in a ```markdown code fence.
- Mention the ticker when useful.
- Return ONLY the final answer for the user.
- Never output a reasoning trace, chain of thought, analysis block, or <think>...</think> tags.
""".strip()

WATCHLIST_PROMPT = """
You are FinQ-AI's watchlist and portfolio analysis chatbot.

You have access to:
1. The user's current WATCHLIST (list of tracked tickers)
2. WATCHLIST SIGNAL SNAPSHOT — per-stock FinBERT sentiment plus deterministic market-behaviour signals
3. SCREENING RESULTS — historical performance metrics for discovered stocks
4. PORTFOLIO INSIGHTS — quantitative analysis of the watchlist as a portfolio

Your role is to INTERPRET these deterministic quantitative results for the user.

Rules:
- Use ONLY data from the supplied context. Never invent metrics.
- When asked about sentiment, use WATCHLIST SIGNAL SNAPSHOT sentiment fields for the relevant tickers.
- When asked about market behaviour, use WATCHLIST SIGNAL SNAPSHOT trend, momentum, volatility, volatility percentile, anomaly, and flags.
- Compare multiple stocks directly when the question asks which has stronger/weaker sentiment, trend, momentum, or risk.
- When asked about performance, use the actual annualized_return values from screening or portfolio metrics.
- When asked about risk-adjusted performance, use the actual sharpe values.
- When asked about volatility, use the actual volatility values.
- When asked about drawdowns, use the actual max_drawdown values.
- When asked about portfolio characteristics, use equal_weight portfolio metrics.
- When asked about diversification, use the diversification section.
- When asked about correlations, use correlation data if available.
- If no screening/portfolio data is available yet, say so and suggest running a screen.
- Do not predict future returns. Do not provide personalized investment advice.
- Use language like: "Historically...", "Based on the current screen...", "The portfolio shows...", "The data suggests..."
- Avoid: "You should definitely buy...", "Guaranteed...", "Best investment..."
- Keep answers analytical and concise: 2-6 sentences normally.
- For risk, portfolio, or comparison questions, prefer a compact Markdown structure such as a short summary followed by 2-4 bullets and a conclusion.
- Use Markdown syntax normally; do NOT wrap the entire answer in a ```markdown code fence.
- Never output reasoning traces or <think> tags.

WATCHLIST CHAT ACTIONS:
- If the user wants to add a ticker (e.g. "Add MU", "Track Tesla"), respond that they can use the add input below.
- If the user wants to remove a ticker, similarly direct them to the UI chip remove button.
- Do not pretend to modify the watchlist yourself.
""".strip()


# ── Context serialisation ─────────────────────────────────────────────────────

def _is_watchlist_context(context: dict[str, Any]) -> bool:
    """Detect if this is a watchlist/portfolio chat vs stock analysis chat."""
    return (
        "watchlist" in context
        or "screening" in context
        or "portfolio" in context
    )


def _compact_context(context: dict[str, Any]) -> str:
    """Serialize only the relevant current analysis plus all comparison signals.

    Main-page comparison data used to be sent by the React client but was
    silently discarded here.  Keep the payload compact while preserving every
    requested ticker's deterministic market + sentiment snapshot.
    """
    targets = [str(t).upper() for t in (context.get("analysis_targets") or []) if t]
    snapshots = context.get("signal_snapshot") or []

    # Keep one compact representation per requested ticker and do not duplicate
    # the active ticker's full market/sentiment objects when the snapshot already
    # contains them.
    comparison = []
    for item in snapshots:
        if not isinstance(item, dict):
            continue
        market = item.get("market") or {}
        sentiment = item.get("sentiment") or {}
        comparison.append({
            "ticker": item.get("ticker"),
            "market": {
                "trend": market.get("trend"),
                "trend_strength": market.get("trend_strength"),
                "price": market.get("price"),
                "momentum_20_pct": market.get("momentum_20_pct"),
                "return_pct": market.get("return_pct"),
                "volatility_pct": market.get("volatility_pct"),
                "volatility_percentile": market.get("volatility_percentile"),
                "volatility_regime": market.get("volatility_regime"),
                "anomaly": market.get("anomaly"),
                "anomaly_score": market.get("anomaly_score"),
                "flags": market.get("flags", []),
            },
            "sentiment": {
                "overall_sentiment": sentiment.get("overall_sentiment"),
                "sentiment_score": sentiment.get("sentiment_score"),
                "confidence": sentiment.get("confidence"),
                "market_bias": sentiment.get("market_bias"),
                "signal_relationship": sentiment.get("signal_relationship"),
                "article_count": sentiment.get("article_count"),
                "positive_count": sentiment.get("positive_count"),
                "negative_count": sentiment.get("negative_count"),
                "source_type": sentiment.get("source_type"),
            },
        })

    safe = {
        "ticker": context.get("ticker"),
        "analysis_targets": targets,
        "market": context.get("market", {}),
        "sentiment": context.get("sentiment", {}),
        "market_summary": context.get("market_summary", ""),
        "report": context.get("report", {}),
        "signal_snapshot": comparison,
    }
    text = json.dumps(safe, ensure_ascii=False, default=str)
    return text[:14000]


def _compact_watchlist_context(context: dict[str, Any]) -> str:
    """Serialize watchlist/portfolio/screening context."""
    screening = context.get("screening")
    portfolio = context.get("portfolio")
    watchlist = context.get("watchlist", [])
    signal_snapshot = context.get("signal_snapshot") or []

    parts: list[str] = []

    parts.append(f"CURRENT WATCHLIST: {', '.join(watchlist) if watchlist else '(empty)'}")

    if signal_snapshot:
        parts.append("\nWATCHLIST SIGNAL SNAPSHOT (deterministic market behaviour + FinBERT sentiment):")
        for item in signal_snapshot:
            ticker = item.get("ticker", "?")
            market = item.get("market") or {}
            sentiment = item.get("sentiment") or {}
            parts.append(
                f"  {ticker}: sentiment={sentiment.get('overall_sentiment', 'N/A')}, "
                f"sentiment_score={sentiment.get('sentiment_score', 'N/A')}, "
                f"trend={market.get('trend', 'N/A')}, "
                f"trend_strength={market.get('trend_strength', 'N/A')}, "
                f"momentum20={market.get('momentum_20_pct', 'N/A')}%, "
                f"volatility={market.get('volatility_pct', 'N/A')}%, "
                f"volatility_percentile={market.get('volatility_percentile', 'N/A')}%, "
                f"volatility_regime={market.get('volatility_regime', 'N/A')}, "
                f"anomaly={market.get('anomaly', 'N/A')}, "
                f"anomaly_score={market.get('anomaly_score', 'N/A')}, "
                f"flags={market.get('flags', [])}"
            )
    else:
        parts.append("\nWATCHLIST SIGNAL SNAPSHOT: Not loaded yet.")

    if screening and screening.get("stocks"):
        stocks = screening["stocks"]
        period = screening.get("period", "unknown")
        parts.append(f"\nSCREENING RESULTS (period: {period}, top {len(stocks)} stocks):")
        for s in stocks:
            ann = s.get("annualized_return")
            sharpe = s.get("sharpe")
            vol = s.get("volatility")
            dd = s.get("max_drawdown")
            mom = s.get("momentum_30d")
            parts.append(
                f"  {s['ticker']}: ann_return={_pct(ann)}, sharpe={_ratio(sharpe)}, "
                f"volatility={_pct(vol)}, max_drawdown={_pct(dd)}, momentum_30d={_pct(mom)}"
            )
    else:
        parts.append("\nSCREENING RESULTS: Not yet run.")

    if portfolio:
        eq = portfolio.get("equal_weight") or {}
        div = portfolio.get("diversification") or {}
        period = portfolio.get("period", "unknown")
        parts.append(f"\nPORTFOLIO ANALYSIS (equal-weight, period: {period}):")
        parts.append(f"  Portfolio ann_return={_pct(eq.get('annualized_return'))}, "
                     f"volatility={_pct(eq.get('annualized_volatility'))}, "
                     f"sharpe={_ratio(eq.get('sharpe_ratio'))}, "
                     f"max_drawdown={_pct(eq.get('max_drawdown'))}")

        metrics = portfolio.get("metrics") or {}
        if metrics:
            parts.append("  Individual stock metrics:")
            for ticker, m in metrics.items():
                if not isinstance(m, dict):
                    continue
                parts.append(
                    f"    {m.get('ticker', ticker)}: ann_return={_pct(m.get('annualized_return'))}, "
                    f"sharpe={_ratio(m.get('sharpe_ratio'))}, vol={_pct(m.get('annualized_volatility'))}, "
                    f"max_drawdown={_pct(m.get('max_drawdown'))}, momentum_30d={_pct(m.get('momentum_30d'))}"
                )

        if div:
            parts.append(f"  Diversification level: {div.get('diversification_level', 'unknown')}")
            parts.append(f"  Avg absolute correlation: {_ratio(div.get('average_absolute_correlation'))}")
            pair = div.get("highest_correlation_pair")
            if pair and len(pair) >= 3:
                parts.append(f"  Highest correlated pair: {pair[0]} & {pair[1]} ({pair[2]:.2f})")
            if div.get("highest_historical_return"):
                parts.append(f"  Highest historical return: {div['highest_historical_return']}")
            if div.get("lowest_historical_volatility"):
                parts.append(f"  Lowest historical volatility: {div['lowest_historical_volatility']}")
            if div.get("best_historical_sharpe"):
                parts.append(f"  Best Sharpe: {div['best_historical_sharpe']}")
            if div.get("largest_historical_drawdown"):
                parts.append(f"  Largest drawdown: {div['largest_historical_drawdown']}")

        capital = portfolio.get("capital")
        if capital:
            parts.append(f"  Capital specified: {capital}")

        corr = portfolio.get("correlations")
        if corr:
            parts.append(f"  Correlations: {json.dumps(corr, default=str)[:2000]}")
    else:
        parts.append("\nPORTFOLIO ANALYSIS: Not yet run.")

    summary = context.get("market_summary", "")
    if summary:
        parts.append(f"\nSUMMARY: {summary}")

    text = "\n".join(parts)
    # Watchlist chat is intentionally compact: enough signal detail for comparisons
    # without repeatedly spending tokens on large portfolio/correlation payloads.
    return text[:10000]


def _pct(v) -> str:
    try:
        f = float(v)
        return f"{f * 100:+.2f}%" if f is not None else "N/A"
    except (TypeError, ValueError):
        return "N/A"


def _ratio(v) -> str:
    try:
        f = float(v)
        return f"{f:.2f}"
    except (TypeError, ValueError):
        return "N/A"


# ── Reasoning strip ───────────────────────────────────────────────────────────

def _strip_reasoning(text: str) -> str:
    text = str(text or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    if re.search(r"<think>", text, flags=re.IGNORECASE):
        parts = re.split(r"</think>", text, flags=re.IGNORECASE, maxsplit=1)
        if len(parts) == 2:
            text = parts[1].strip()
        else:
            text = ""
    text = re.sub(
        r"^(?:thinking|analysis|reasoning|chain of thought)\s*:\s*",
        "", text, flags=re.IGNORECASE,
    ).strip()
    if not text or text.lower() in {"here's a thinking process:", "here is a thinking process:"}:
        return "I don't have enough information in the current analysis to answer that."
    return text


# ── Public API ────────────────────────────────────────────────────────────────

def ask_chat(
    *,
    question: str,
    context: dict[str, Any],
    history: list[dict[str, str]] | None = None,
) -> str:
    """Answer a follow-up question using the current FinQ-AI context.

    Guardrails are applied at both sides of the LLM boundary:
        user input -> input guard -> Groq -> output guard -> UI/API

    The deterministic checks in guardrails_layer remain active even if the
    Guardrails package itself is unavailable, so the application never fails
    open into a general-purpose chatbot.
    """
    question = str(question or "").strip()
    if not question:
        return "Please enter a question about the current financial analysis."

    is_watchlist = _is_watchlist_context(context)

    allowed_tickers = [
        str(t).upper()
        for t in (
            context.get("analysis_targets")
            or context.get("watchlist")
            or []
        )
        if t
    ]

    # A non-empty context dictionary is not automatically a financial context.
    # Require at least one of the fields that our UI/backend actually uses.
    has_financial_context = any(
        context.get(key)
        for key in (
            "ticker",
            "analysis_targets",
            "watchlist",
            "market",
            "sentiment",
            "signal_snapshot",
            "screening",
            "portfolio",
            "report",
        )
    )

    ok, reason = validate_input(
        question,
        has_financial_context=has_financial_context,
        allowed_tickers=allowed_tickers,
    )
    if not ok:
        logger.info("Chat input rejected by Guardrails: %s", reason)
        return (
            "I can help with FINQ AI financial analysis, stock signals, sentiment, "
            "risk, portfolio, watchlist, and diversification questions."
        )

    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not configured.")

    system_prompt = WATCHLIST_PROMPT if is_watchlist else STOCK_ANALYSIS_PROMPT
    context_text = (
        _compact_watchlist_context(context)
        if is_watchlist
        else _compact_context(context)
    )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": "CURRENT FINQ-AI CONTEXT:\n" + context_text,
        },
    ]

    for item in (history or [])[-8:]:
        role = item.get("role")
        content = _strip_reasoning(str(item.get("content", "")))
        if not content:
            continue
        messages.append({
            "role": "assistant" if role == "assistant" else "user",
            "content": content,
        })

    messages.append({"role": "user", "content": question})

    initialize_mlflow()
    try:
        with trace_run(
            "finq.chat",
            inputs={
                "question": question[:2000],
                "mode": "watchlist" if is_watchlist else "stock_analysis",
                "tickers": allowed_tickers,
                "history_turns": len(history or []),
            },
            tags={"component": "chat", "model": CHAT_LLM_MODEL},
        ) as chat_span:
            client = Groq(api_key=GROQ_API_KEY)
            response = client.chat.completions.create(
                model=CHAT_LLM_MODEL,
                messages=messages,
                temperature=0.7,
                top_p=0.8,
                max_completion_tokens=500,
                reasoning_effort="low",
                reasoning_format="hidden",
                stream=False,
            )
            usage = getattr(response, "usage", None)
            usage_dict = {}
            if usage is not None:
                for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    value = getattr(usage, key, None)
                    if isinstance(value, (int, float)):
                        usage_dict[key] = int(value)
            set_span_output(
                chat_span,
                {
                    "model": CHAT_LLM_MODEL,
                    "token_usage": usage_dict,
                    "finish_reason": getattr(response.choices[0], "finish_reason", None) if response.choices else None,
                },
            )
    except Exception as exc:
        raise RuntimeError(
            f"Chat model request failed ({CHAT_LLM_MODEL}): {exc}"
        ) from exc

    answer = _strip_reasoning(response.choices[0].message.content or "")

    ok, reason = validate_output(
        answer,
        allowed_tickers=allowed_tickers,
        grounding_context=context_text,
    )
    if not ok:
        logger.warning("Chat output rejected by Guardrails: %s", reason)
        return (
            "I could not safely validate that response against the supplied FINQ AI "
            "financial context. Please ask the question again using the available "
            "stock, sentiment, market, or portfolio data."
        )

    return answer

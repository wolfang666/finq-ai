"""LangChain tools used by the FinQ AI analysis agents.

The runtime intentionally stays small: dynamic Yahoo Finance ticker resolution,
Yahoo/news retrieval with FinBERT sentiment, deterministic market signals, and
web news search, Yahoo Finance market signals, and FinBERT sentiment.
"""

import json
import logging
import re
from langchain_core.tools import tool

logger = logging.getLogger("finqai.tools")

# Market-analysis functions are optional at import time so the tool layer can
# still load when the market module is unavailable.
try:
    from real_data.market_tool import (
        compare_tickers as _compare_tickers,
        find_by_condition as _find_by_condition,
        get_current_signal as _get_current_signal,
        get_market_analysis as _get_market_analysis,
        scan_market as _scan_market,
    )

    MARKET_TOOLS_AVAILABLE = True
except Exception as exc:  # pragma: no cover - defensive optional dependency path
    logger.warning("Market-analysis tools unavailable: %s", exc)
    MARKET_TOOLS_AVAILABLE = False
    _compare_tickers = None
    _find_by_condition = None
    _get_current_signal = None
    _get_market_analysis = None
    _scan_market = None


def _normalise_company_query(query: str) -> str:
    """Normalise a company/security phrase for deterministic matching."""
    query = (query or "").strip().lower()
    query = re.sub(r"[’']", "", query)
    query = re.sub(r"[^a-z0-9.\-\s]", " ", query)
    query = re.sub(r"\s+", " ", query).strip()
    return query


# High-confidence aliases. DDGS remains the fallback for unknown companies.
_COMPANY_ALIASES = {
    "nvidia": "NVDA",
    "nvidia corporation": "NVDA",
    "nvidia corp": "NVDA",
    "apple": "AAPL",
    "apple inc": "AAPL",
    "apple incorporated": "AAPL",
    "tesla": "TSLA",
    "tesla motors": "TSLA",
    "tesla inc": "TSLA",
    "microsoft": "MSFT",
    "microsoft corporation": "MSFT",
    "microsoft corp": "MSFT",
}


def _is_explicit_ticker(value: str) -> bool:
    """Only uppercase tokens are treated as explicit ticker symbols."""
    return bool(
        re.fullmatch(
            r"[A-Z0-9]{1,15}(?:[.-][A-Z0-9]{1,6})?",
            value.strip(),
        )
    )


def _resolve_tickers(query: str) -> dict:
    """
    Resolve one or more securities from a natural-language query.

    Resolution order:
      1. Explicit uppercase ticker symbols, preserving query order.
      2. Deterministic company aliases, preserving query order.
      3. DDGS discovery only for genuinely unresolved text.

    No yfinance Search/validation is performed here.
    """
    original_query = (query or "").strip()

    if not original_query:
        return {
            "success": False,
            "query": original_query,
            "tickers": [],
            "resolutions": [],
            "error": "Empty query.",
        }

    ignored = {
        "THE", "AND", "OR", "WITH", "FROM", "THIS", "THAT",
        "WHAT", "LATEST", "NEWS", "MARKET", "STOCK", "STOCKS",
        "SHARE", "SHARES", "CURRENT", "ANALYSE", "ANALYZE",
        "SENTIMENT", "TREND", "PRICE", "RISK", "API", "HTTP",
        "HTTPS", "JSON", "URL",
    }

    # ------------------------------------------------------------------
    # 1. Explicit uppercase ticker symbols.
    # ------------------------------------------------------------------
    explicit_matches = list(
        re.finditer(
            r"(?<![A-Za-z0-9])[A-Z]{1,6}(?:[.-][A-Z0-9]{1,6})?(?![A-Za-z0-9])",
            original_query,
        )
    )

    # ------------------------------------------------------------------
    # 2. Known company aliases.
    #
    # Find aliases by their position in the original query so that:
    # "Nvidia and Microsoft" -> NVDA, MSFT
    # rather than whichever alias happens to be stored first.
    # ------------------------------------------------------------------
    normalized = _normalise_company_query(original_query)

    alias_matches = []
    aliases = sorted(
        _COMPANY_ALIASES.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    )

    for company, ticker in aliases:
        for match in re.finditer(
            rf"(?<![a-z0-9]){re.escape(company)}(?![a-z0-9])",
            normalized,
        ):
            alias_matches.append({
                "start": match.start(),
                "end": match.end(),
                "company": company,
                "ticker": ticker,
            })

    # Remove overlapping alias matches, preferring the longest alias.
    alias_matches.sort(
        key=lambda item: (
            item["start"],
            -(item["end"] - item["start"]),
        )
    )

    accepted_aliases = []
    occupied_until = -1

    for match in alias_matches:
        if match["start"] < occupied_until:
            continue

        accepted_aliases.append(match)
        occupied_until = match["end"]

    # ------------------------------------------------------------------
    # 3. Merge explicit ticker and alias matches by their position.
    # ------------------------------------------------------------------
    events = []

    for match in explicit_matches:
        ticker = match.group(0).upper()
        if ticker not in ignored:
            events.append({
                "start": match.start(),
                "ticker": ticker,
                "company": "",
                "resolution_method": "direct_ticker",
                "score": 100000.0,
            })

    for match in accepted_aliases:
        events.append({
            "start": match["start"],
            "ticker": match["ticker"],
            "company": match["company"],
            "resolution_method": "company_alias",
            "score": 90000.0,
        })

    events.sort(key=lambda item: item["start"])

    tickers = []
    resolutions = []

    for event in events:
        ticker = event["ticker"]

        if ticker in tickers:
            continue

        tickers.append(ticker)
        resolutions.append({
            "ticker": ticker,
            "company": event["company"],
            "resolution_method": event["resolution_method"],
            "score": event["score"],
        })

    # ------------------------------------------------------------------
    # 4. Determine whether anything actually remains unresolved.
    #
    # Remove all already-resolved aliases/tickers and common connective
    # words. If nothing meaningful remains, DO NOT call DDGS.
    # ------------------------------------------------------------------
    unresolved_text = normalized

    for match in sorted(
        accepted_aliases,
        key=lambda item: item["start"],
        reverse=True,
    ):
        unresolved_text = (
            unresolved_text[:match["start"]]
            + " "
            + unresolved_text[match["end"]:]
        )

    # Explicit tickers are removed from the normalized query as well.
    for match in reversed(explicit_matches):
        start_pos = match.start()
        end_pos = match.end()

        # The positions are compatible with the normalized string for
        # ordinary ASCII ticker queries. Remove defensively by token value
        # below as well.
        if 0 <= start_pos < len(unresolved_text):
            unresolved_text = (
                unresolved_text[:start_pos]
                + " "
                + unresolved_text[end_pos:]
            )

    unresolved_text = re.sub(
        r"\b(and|or|with|compare|versus|vs|analyse|analyze|analysis|"
        r"current|latest|recent|market|sentiment|behaviour|behavior|"
        r"trend|volatility|seasonality|anomaly|news|events|"
        r"surrounding|stock|stocks|company|companies|the)\b",
        " ",
        unresolved_text,
        flags=re.IGNORECASE,
    )
    unresolved_text = re.sub(r"\s+", " ", unresolved_text).strip()

    # If explicit tickers were found, remove any remaining standalone
    # uppercase ticker tokens from the fallback text.
    for ticker in tickers:
        unresolved_text = re.sub(
            rf"(?<![A-Za-z0-9]){re.escape(ticker)}(?![A-Za-z0-9])",
            " ",
            unresolved_text,
            flags=re.IGNORECASE,
        )

    unresolved_text = re.sub(
        r"\s+",
        " ",
        unresolved_text,
    ).strip()

    # ------------------------------------------------------------------
    # 5. DDGS fallback only when an unresolved company/security remains.
    # ------------------------------------------------------------------
    if unresolved_text:
        try:
            from ddgs import DDGS

            yahoo_quote_pattern = re.compile(
                r"finance\.yahoo\.com/(?:quote|chart)/"
                r"([A-Za-z0-9]{1,15}(?:[.-][A-Za-z0-9]{1,6})?)",
                flags=re.IGNORECASE,
            )

            ticker_context_patterns = [
                re.compile(
                    r"(?:ticker|ticker\s+symbol|symbol)"
                    r"\s*(?:is|:|-)?\s*"
                    r"([A-Z]{1,6}(?:[.-][A-Z0-9]{1,6})?)\b",
                    flags=re.IGNORECASE,
                ),
                re.compile(
                    r"\(([A-Z]{1,6}(?:[.-][A-Z0-9]{1,6})?)\)"
                ),
            ]

            candidates = []

            with DDGS(timeout=8) as ddgs:
                results = ddgs.text(
                    f"{unresolved_text} stock ticker symbol",
                    max_results=8,
                )

            for result in results or []:
                title = str(result.get("title", "") or "")
                body = str(result.get("body", "") or "")
                href = str(result.get("href", "") or "")
                blob = f"{title} {body} {href}"

                symbols = set()

                for match in yahoo_quote_pattern.finditer(href):
                    symbols.add(match.group(1).upper())

                for pattern in ticker_context_patterns:
                    for match in pattern.finditer(blob):
                        symbols.add(match.group(1).upper())

                for symbol in symbols:
                    if symbol in ignored:
                        continue

                    score = 0.0

                    if "finance.yahoo.com" in href.lower():
                        score += 50000

                    if re.search(
                        rf"\b(?:ticker|symbol)\b[^A-Za-z0-9]{{0,15}}"
                        rf"{re.escape(symbol)}\b",
                        blob,
                        flags=re.IGNORECASE,
                    ):
                        score += 30000

                    if f"({symbol.lower()})" in blob.lower():
                        score += 20000

                    candidates.append({
                        "ticker": symbol,
                        "company": title,
                        "exchange": "",
                        "asset_type": "EQUITY",
                        "score": score,
                        "source": href,
                    })

            best = {}
            for candidate in candidates:
                ticker = candidate["ticker"]
                if (
                    ticker not in best
                    or candidate["score"] > best[ticker]["score"]
                ):
                    best[ticker] = candidate

            if best:
                selected = max(
                    best.values(),
                    key=lambda item: item["score"],
                )
                ticker = selected["ticker"]

                if ticker not in tickers:
                    tickers.append(ticker)
                    resolutions.append({
                        "ticker": ticker,
                        "company": selected.get("company", ""),
                        "resolution_method": "ddgs_search",
                        "score": selected.get("score", 0.0),
                    })

        except Exception as exc:
            logger.warning(
                "DDGS ticker discovery failed for %r: %s",
                unresolved_text,
                exc,
            )

    if not tickers:
        return {
            "success": False,
            "query": original_query,
            "tickers": [],
            "resolutions": [],
            "error": "No matching securities found.",
        }

    return {
        "success": True,
        "query": original_query,
        "tickers": tickers,
        "resolutions": resolutions,
        "ticker": tickers[0],
        "company": resolutions[0].get("company", ""),
        "resolution_method": resolutions[0].get(
            "resolution_method",
            "unknown",
        ),
    }


def _resolve_ticker(query: str) -> dict:
    """
    Backward-compatible single-ticker resolver.

    Multi-ticker callers should use _resolve_tickers().
    """
    result = _resolve_tickers(query)

    if not result.get("success"):
        return result

    # Preserve the complete list while exposing the first ticker through
    # the historical "ticker" field used by existing single-ticker tools.
    result["ticker"] = result["tickers"][0]
    return result


@tool
def resolve_ticker(
    query: str,
) -> str:
    """
    Resolve any company name, security name, or ticker
    mentioned by the user to a canonical market ticker.

    This tool dynamically searches Yahoo Finance.

    Examples:
        "Nvidia" -> NVDA
        "Palantir" -> PLTR
        "Apple" -> AAPL
        "AMD" -> AMD
        "Reliance Industries" -> RELIANCE.NS

    Do NOT invent ticker symbols.
    """

    return json.dumps(
        _resolve_ticker(query),
        indent=2,
    )


@tool
def get_sentiment_context(
    symbol: str,
    max_articles: int = 8,
) -> str:
    """
    Retrieve and score recent financial news for a stock.

    Retrieves recent financial news and scores each article using FinBERT.

    The tool returns quantitative sentiment evidence.
    The SentimentAgent interprets the evidence and produces the
    final natural-language/structured assessment.
    """

    import json

    ticker = (symbol or "").strip().upper()

    if not ticker:
        return json.dumps(
            {
                "available": False,
                "source_type": "validation_error",
                "error": "A valid stock ticker is required.",
            },
            indent=2,
        )

    try:
        max_articles = int(max_articles)
    except (TypeError, ValueError):
        max_articles = 8

    max_articles = max(1, min(max_articles, 10))
    # Retrieve current financial news directly; no external feature-store dependency.


    try:
        from ddgs import DDGS

        query = (
            f"{ticker} stock financial news "
            f"earnings investor sentiment"
        )

        articles = []

        with DDGS() as ddgs:
            for item in ddgs.news(
                query,
                max_results=max_articles,
                timelimit="m",
            ):
                title = item.get("title", "")
                body = item.get("body", "")
                source = item.get("source", "")
                url = item.get("url", "")
                date = item.get("date", "")

                text = " ".join(
                    part.strip()
                    for part in [title, body]
                    if part and part.strip()
                )

                if not text:
                    continue

                articles.append(
                    {
                        "title": title,
                        "summary": body[:800],
                        "source": source,
                        "url": url,
                        "date": date,
                        "text": text,
                    }
                )

        if not articles:
            return json.dumps(
                {
                    "available": False,
                    "symbol": ticker,
                    "source_type": "recent_financial_news",
                    "article_count": 0,
                    "error": "No recent financial news found.",
                },
                indent=2,
            )

    except ImportError:
        return json.dumps(
            {
                "available": False,
                "symbol": ticker,
                "source_type": "news_error",
                "error": "ddgs is not installed.",
                "install": "pip install ddgs",
            },
            indent=2,
        )

    except Exception as exc:
        logger.exception(
            "Financial-news retrieval failed for %s",
            ticker,
        )

        return json.dumps(
            {
                "available": False,
                "symbol": ticker,
                "source_type": "news_error",
                "error": str(exc),
            },
            indent=2,
        )

    # ==============================================================
    # 3. FINBERT
    # ==============================================================

    try:
        from functools import lru_cache
        from transformers import pipeline

        @lru_cache(maxsize=1)
        def _get_finbert():
            import torch

            if torch.cuda.is_available():
                device = 0
                logger.info(
                    "FinBERT using GPU: %s",
                    torch.cuda.get_device_name(0),
                )
            else:
                device = -1
                logger.info("FinBERT using CPU")

            return pipeline(
                "text-classification",
                model="ProsusAI/finbert",
                top_k=None,
                device=device,
            )

        finbert = _get_finbert()

    except ImportError:
        return json.dumps(
            {
                "available": False,
                "symbol": ticker,
                "source_type": "finbert_error",
                "error": (
                    "transformers/torch is not installed."
                ),
                "install": (
                    "pip install transformers torch"
                ),
            },
            indent=2,
        )

    except Exception as exc:
        logger.exception(
            "FinBERT initialization failed",
        )

        return json.dumps(
            {
                "available": False,
                "symbol": ticker,
                "source_type": "finbert_error",
                "error": str(exc),
            },
            indent=2,
        )

    # ==============================================================
    # 4. SCORE ARTICLES
    # ==============================================================

    scored_articles = []

    positive_scores = []
    negative_scores = []
    neutral_scores = []

    for article in articles:
        text = article["text"][:2000]

        try:
            predictions = finbert(
                text,
                truncation=True,
                max_length=512,
            )

            # HuggingFace versions can return:
            # [[{label, score}, ...]]
            # or [{label, score}, ...]
            if (
                isinstance(predictions, list)
                and predictions
                and isinstance(predictions[0], list)
            ):
                predictions = predictions[0]

            scores = {
                item["label"].lower(): float(item["score"])
                for item in predictions
                if isinstance(item, dict)
                and "label" in item
                and "score" in item
            }

            positive = scores.get(
                "positive",
                0.0,
            )
            negative = scores.get(
                "negative",
                0.0,
            )
            neutral = scores.get(
                "neutral",
                0.0,
            )

            label_scores = {
                "positive": positive,
                "negative": negative,
                "neutral": neutral,
            }

            label = max(
                label_scores,
                key=label_scores.get,
            )

            if label == "positive":
                positive_scores.append(positive)
            elif label == "negative":
                negative_scores.append(negative)
            else:
                neutral_scores.append(neutral)

            scored_articles.append(
                {
                    "title": article["title"],
                    "source": article["source"],
                    "url": article["url"],
                    "date": article["date"],
                    "label": label,
                    "score": round(
                        label_scores[label],
                        4,
                    ),
                    "positive": round(
                        positive,
                        4,
                    ),
                    "neutral": round(
                        neutral,
                        4,
                    ),
                    "negative": round(
                        negative,
                        4,
                    ),
                }
            )

        except Exception as exc:
            logger.warning(
                "FinBERT failed for article '%s': %s",
                article["title"],
                exc,
            )

    # ==============================================================
    # 5. AGGREGATE
    # ==============================================================

    article_count = len(scored_articles)

    if article_count == 0:
        return json.dumps(
            {
                "available": False,
                "symbol": ticker,
                "source_type": "finbert",
                "article_count": 0,
                "error": (
                    "FinBERT could not score any retrieved articles."
                ),
            },
            indent=2,
        )

    positive_count = sum(
        1
        for item in scored_articles
        if item["label"] == "positive"
    )

    negative_count = sum(
        1
        for item in scored_articles
        if item["label"] == "negative"
    )

    neutral_count = sum(
        1
        for item in scored_articles
        if item["label"] == "neutral"
    )

    avg_positive = sum(
        item["positive"]
        for item in scored_articles
    ) / article_count

    avg_negative = sum(
        item["negative"]
        for item in scored_articles
    ) / article_count

    avg_neutral = sum(
        item["neutral"]
        for item in scored_articles
    ) / article_count

    # Sentiment index in [-1, 1].
    #
    # Positive probability contributes positively,
    # negative probability contributes negatively,
    # neutral probability contributes zero.
    sentiment_index = (
        avg_positive - avg_negative
    )

    if sentiment_index > 0.15:
        overall_sentiment = "positive"
    elif sentiment_index < -0.15:
        overall_sentiment = "negative"
    else:
        overall_sentiment = "neutral"

    return json.dumps(
        {
            "available": True,
            "symbol": ticker,
            "source_type": "finbert",
            "article_count": article_count,
            "positive_count": positive_count,
            "neutral_count": neutral_count,
            "negative_count": negative_count,
            "average_positive": round(
                avg_positive,
                4,
            ),
            "average_neutral": round(
                avg_neutral,
                4,
            ),
            "average_negative": round(
                avg_negative,
                4,
            ),
            "sentiment_index": round(
                sentiment_index,
                4,
            ),
            "overall_sentiment": overall_sentiment,
            "articles": scored_articles,
        },
        indent=2,
    )

# =============================================================================

@tool
def web_search_financial_news(
    query: str,
    max_results: int = 5,
) -> str:
    """
    Search the web for recent financial news and analyst commentary.

    Use for information that may be too recent to be in the document store.

    Returns headlines, summaries, and source URLs.

    Args:
        query:
            Search query.

        max_results:
            Number of results, 1-10.
    """

    try:

        from ddgs import DDGS

        results = []

        with DDGS() as ddgs:

            for r in ddgs.news(
                query,
                max_results=min(
                    max_results,
                    10,
                ),
                timelimit="m",
            ):

                results.append(
                    {
                        "title": r.get(
                            "title",
                            "",
                        ),
                        "body": r.get(
                            "body",
                            "",
                        )[:500],
                        "source": r.get(
                            "source",
                            "",
                        ),
                        "url": r.get(
                            "url",
                            "",
                        ),
                        "date": r.get(
                            "date",
                            "",
                        ),
                    }
                )

        return json.dumps(
            {
                "query": query,
                "results": results,
                "count": len(results),
            },
            indent=2,
        )

    except ImportError:

        return json.dumps(
            {
                "error": (
                    "duckduckgo_search "
                    "not installed"
                ),
                "install": (
                    "pip install "
                    "duckduckgo-search"
                ),
            },
            indent=2,
        )

    except Exception as e:

        return json.dumps(
            {
                "error": str(e),
                "query": query,
            },
            indent=2,
        )


# =============================================================================
# FinQ AI Market Analysis Tools
# =============================================================================

@tool
def get_market_analysis(
    symbol: str,
) -> str:
    """
    Analyse the current market behaviour of a stock.

    The input can be either:
      - a ticker symbol
      - a company/security name

    The security is resolved dynamically.

    Uses FinQ-AI's deterministic market-analysis engine.

    Returns:
      - current return
      - trend
      - trend strength
      - moving averages
      - momentum
      - volatility regime
      - historical volatility percentile
      - seasonality
      - current anomaly status
      - anomaly score
      - current market flags
      - historical anomalies

    IMPORTANT:
        This tool does NOT predict future prices.

    Use this when the user asks:
      - "What's happening with NVDA?"
      - "What is Nvidia's current trend?"
      - "Is Palantir volatile?"
      - "Analyse Apple's market behaviour."
    """

    resolved = _resolve_ticker(
        symbol
    )

    if not resolved.get(
        "success"
    ):

        return json.dumps(
            {
                "error": (
                    "Unable to resolve "
                    "the security."
                ),
                "query": symbol,
                "resolution": resolved,
            },
            indent=2,
        )

    canonical_symbol = resolved[
        "ticker"
    ]

    if not MARKET_TOOLS_AVAILABLE:

        return json.dumps(
            {
                "error": (
                    "Market-analysis module "
                    "is unavailable."
                ),
                "symbol": canonical_symbol,
            },
            indent=2,
        )

    try:

        result = _get_market_analysis(
            canonical_symbol.upper()
        )

        # Ensure the canonical ticker is always
        # returned to the orchestration layer.
        if isinstance(
            result,
            dict,
        ):

            result.setdefault(
                "ticker",
                canonical_symbol,
            )

            result[
                "ticker_resolution"
            ] = {
                "query": symbol,
                "ticker": canonical_symbol,
                "company": resolved.get(
                    "company"
                ),
                "exchange": resolved.get(
                    "exchange"
                ),
                "asset_type": resolved.get(
                    "asset_type"
                ),
                "resolution_method":
                    resolved.get(
                        "resolution_method"
                    ),
            }

        return json.dumps(
            result,
            indent=2,
        )

    except Exception as e:

        logger.exception(
            "Market analysis failed for %s",
            canonical_symbol,
        )

        return json.dumps(
            {
                "error": str(e),
                "symbol": canonical_symbol.upper(),
            },
            indent=2,
        )


@tool
def get_current_market_signal(
    symbol: str,
) -> str:
    """
    Get the latest market signal for a stock.

    The input can be either a ticker symbol
    or a company/security name.

    Returns:
      - current trend
      - volatility regime
      - seasonal deviation
      - anomaly status
      - current market flags

    Use for quick current-state questions.

    This tool does NOT predict future prices.
    """

    resolved = _resolve_ticker(
        symbol
    )

    if not resolved.get(
        "success"
    ):

        return json.dumps(
            {
                "error": (
                    "Unable to resolve "
                    "the security."
                ),
                "query": symbol,
                "resolution": resolved,
            },
            indent=2,
        )

    canonical_symbol = resolved[
        "ticker"
    ]

    if not MARKET_TOOLS_AVAILABLE:

        return json.dumps(
            {
                "error": (
                    "Market-analysis module "
                    "is unavailable."
                ),
                "symbol": canonical_symbol,
            },
            indent=2,
        )

    try:

        result = _get_current_signal(
            canonical_symbol.upper()
        )

        if isinstance(
            result,
            dict,
        ):

            result.setdefault(
                "ticker",
                canonical_symbol,
            )

            result[
                "ticker_resolution"
            ] = {
                "query": symbol,
                "ticker": canonical_symbol,
                "company": resolved.get(
                    "company"
                ),
                "exchange": resolved.get(
                    "exchange"
                ),
                "asset_type": resolved.get(
                    "asset_type"
                ),
            }

        return json.dumps(
            result,
            indent=2,
        )

    except Exception as e:

        logger.exception(
            "Current market signal failed "
            "for %s",
            canonical_symbol,
        )

        return json.dumps(
            {
                "error": str(e),
                "symbol": canonical_symbol.upper(),
            },
            indent=2,
        )


@tool
def compare_market_conditions(
    symbols: list[str],
) -> str:
    """
    Compare current market conditions across multiple stocks.

    Returns:
      - trend
      - trend strength
      - momentum
      - volatility regime
      - volatility percentile
      - anomaly status
      - anomaly score
      - market flags

    Use when the user asks:
      - "Compare NVDA and TSLA."
      - "Which stock has the strongest trend?"
      - "Compare these stocks."

    This tool does NOT predict prices.

    Args:
        symbols:
            List of stock tickers.
    """

    if not MARKET_TOOLS_AVAILABLE:

        return json.dumps(
            {
                "error": (
                    "Market-analysis module "
                    "is unavailable."
                ),
                "symbols": symbols,
            },
            indent=2,
        )

    try:

        clean_symbols = []

        for item in symbols:

            if not item:
                continue

            resolved = _resolve_ticker(
                item
            )

            if resolved.get(
                "success"
            ):

                clean_symbols.append(
                    resolved["ticker"].upper()
                )

        # Remove duplicates while preserving order.
        clean_symbols = list(
            dict.fromkeys(
                clean_symbols
            )
        )

        if not clean_symbols:

            return json.dumps(
                {
                    "error": (
                        "No valid symbols "
                        "could be resolved."
                    ),
                    "input_symbols": symbols,
                },
                indent=2,
            )

        result = _compare_tickers(
            clean_symbols
        )

        return json.dumps(
            result,
            indent=2,
        )

    except Exception as e:

        logger.exception(
            "Market comparison failed"
        )

        return json.dumps(
            {
                "error": str(e),
                "symbols": symbols,
            },
            indent=2,
        )


@tool
def scan_market_conditions() -> str:
    """
    Scan the entire FinQ-AI market universe.

    Identifies the current:
      - trend
      - momentum
      - volatility regime
      - anomaly status
      - market flags

    Use for questions such as:
      - "Which stocks are anomalous?"
      - "Which stocks are in an uptrend?"
      - "What's happening across the market?"
      - "Which stocks have high volatility?"

    This tool does NOT make price predictions.
    """

    if not MARKET_TOOLS_AVAILABLE:

        return json.dumps(
            {
                "error": (
                    "Market-analysis module "
                    "is unavailable."
                )
            },
            indent=2,
        )

    try:

        result = _scan_market()

        return json.dumps(
            result,
            indent=2,
        )

    except Exception as e:

        logger.exception(
            "Market scan failed"
        )

        return json.dumps(
            {
                "error": str(e),
            },
            indent=2,
        )


@tool
def find_market_conditions(
    condition: str,
) -> str:
    """
    Find stocks currently matching a market condition.

    Supported conditions:
      - upward_trend
      - downward_trend
      - high_volatility
      - low_volatility
      - normal_volatility
      - anomaly
      - unusual_volume

    Use when the user asks:
      - "Which stocks are trending upward?"
      - "Which stocks are anomalous?"
      - "Which stocks have high volatility?"

    Args:
        condition:
            One of the supported conditions.
    """

    if not MARKET_TOOLS_AVAILABLE:

        return json.dumps(
            {
                "error": (
                    "Market-analysis module "
                    "is unavailable."
                ),
                "condition": condition,
            },
            indent=2,
        )

    try:

        result = _find_by_condition(
            condition
        )

        return json.dumps(
            result,
            indent=2,
        )

    except Exception as e:

        logger.exception(
            "Market condition search failed"
        )

        return json.dumps(
            {
                "error": str(e),
                "condition": condition,
            },
            indent=2,
        )


# =============================================================================

# -----------------------------------------------------------------------------
# Tool registries used by the LangGraph workflow
# -----------------------------------------------------------------------------

RESEARCH_TOOLS = [
    resolve_ticker,
    web_search_financial_news,
]

SENTIMENT_TOOLS = [
    resolve_ticker,
    get_sentiment_context,
    get_current_market_signal,
]

ANOMALY_TOOLS = [
    resolve_ticker,
    get_market_analysis,
    get_current_market_signal,
    compare_market_conditions,
    scan_market_conditions,
    find_market_conditions,
]

REPORT_TOOLS = [
    resolve_ticker,
    get_market_analysis,
    get_current_market_signal,
    compare_market_conditions,
    get_sentiment_context,
]

# Keep specialist registries separate.  LangChain `@tool` returns
# StructuredTool objects, which are intentionally not hashable, so they must
# not be passed through `dict.fromkeys()`/`set()` for deduplication.
# The workflow uses the specialist registries above directly.

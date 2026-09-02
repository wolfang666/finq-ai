"""LangChain tools used by the FinQ AI analysis agents.

The runtime intentionally stays small: dynamic Yahoo Finance ticker resolution,
Yahoo/news retrieval with FinBERT sentiment, deterministic market signals, and
web news search, Yahoo Finance market signals, and FinBERT sentiment.
"""

import json
import logging
import re
from langchain_core.tools import tool
from ai_core.entity_resolution.ner import extract_organizations
from ai_core.entity_resolution.ticker_similarity import (
    TICKER_UNIVERSE,
    resolve_entity,
)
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
    """Normalise an extracted company/security phrase."""
    query = (query or "").strip().lower()
    query = re.sub(r"[’']s\b", "", query)
    query = re.sub(r"[’']", "", query)
    query = re.sub(r"[^a-z0-9.\-\s]", " ", query)
    return re.sub(r"\s+", " ", query).strip()


def _extract_ner_organizations(query: str) -> list[str]:
    """Extract company/organization mentions using the NER layer.

    NER identifies entities only. It does not assign tickers.
    """
    try:
        entities = extract_organizations(query)
    except Exception as exc:
        logger.debug("Organization NER failed for %r: %s", query, exc)
        return []

    if not entities:
        return []

    organizations: list[str] = []
    seen: set[str] = set()

    for entity in entities:
        if isinstance(entity, str):
            value = entity
        elif isinstance(entity, dict):
            value = (
                entity.get("text")
                or entity.get("word")
                or entity.get("entity")
                or entity.get("name")
                or entity.get("organization")
            )
        else:
            value = getattr(entity, "text", None)

        value = str(value or "").strip()
        normalized = _normalise_company_query(value)
        if not normalized or normalized in seen:
            continue

        seen.add(normalized)
        organizations.append(value)

    return organizations


def _is_supported_ticker(value: str) -> bool:
    """Return True only for one of FinQ's current 50 supported tickers."""
    return value.strip().upper() in TICKER_UNIVERSE


def _resolve_tickers(query: str) -> dict:
    """
    Resolve one or more securities from a natural-language query.

    Resolution order:
      1. Explicit supported ticker symbols.
      2. NER organization/entity detection.
      3. Deterministic character n-gram similarity search over FinQ's
         supported 50-ticker universe.

    The similarity layer is deliberately local and deterministic. It does not
    call an LLM, Yahoo Finance, or a web search.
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

    # Explicit tickers remain the highest-confidence path. Only supported
    # symbols are accepted because the current FinQ market cache is scoped to
    # this 50-stock universe.
    explicit_pattern = re.compile(
        r"(?<![A-Za-z0-9])[A-Za-z]{1,15}(?:[.-][A-Za-z0-9]{1,6})?(?![A-Za-z0-9])",
        re.IGNORECASE,
    )
    events: list[dict] = []

    for match in explicit_pattern.finditer(original_query):
        ticker = match.group(0).upper()
        if _is_supported_ticker(ticker):
            events.append({
                "start": match.start(),
                "ticker": ticker,
                "company": "",
                "resolution_method": "direct_ticker",
                "score": 1.0,
                "matched_entity": ticker,
            })

    # NER is the primary source of company/entity mentions for the similarity
    # resolver. This keeps financial command words out of the search index.
    organizations = _extract_ner_organizations(original_query)

    # ------------------------------------------------------------------
    # Deterministic fallback when NER misses an entity.
    # ------------------------------------------------------------------
    # NER is useful for identifying organization spans, but it must not be
    # treated as the only source of truth. In particular, short company names
    # such as "Google" may occasionally receive no ORG tag. Because FinQ's
    # supported universe is fixed, we can safely scan the query for exact
    # company/alias phrases and then use the same local similarity resolver.
    # This is generic: it does not depend on words such as "compare",
    # "analyse", "show", etc.
    fallback_entities: list[str] = []
    normalized_query = _normalise_company_query(original_query)
    query_words = normalized_query.split()

    # Build a small alias lookup from the same authoritative resolver
    # vocabulary. Exact token-sequence matches are preferred over fuzzy
    # matches and therefore avoid accidental matches on ordinary query words.
    # Probe bounded contiguous spans. An exact company alias will score 1.0;
    # ordinary financial instruction text normally remains below the
    # conservative threshold. Keep this fallback bounded so it stays cheap.
    max_span = min(len(query_words), 6)
    ner_normalized = {
        _normalise_company_query(value)
        for value in organizations
    }
    for size in range(max_span, 0, -1):
        for start in range(0, len(query_words) - size + 1):
            phrase = " ".join(query_words[start:start + size])
            if not phrase or phrase in ner_normalized:
                continue

            fallback = resolve_entity(phrase)
            if fallback is None:
                continue

            # Exact/very-high confidence matches are appropriate for recovering
            # entities that NER missed. Require a stronger threshold than the
            # normal resolver threshold so generic words are not promoted to
            # stocks.
            if fallback["score"] < 0.85:
                continue

            # Do not accept a candidate if it overlaps an already detected NER
            # span for the same text; duplicate tickers are removed later.
            fallback_entities.append(phrase)

    organizations.extend(fallback_entities)

    # Direct/simple input fallback. This handles "Tesla", "tesla inc", "TSLA",
    # and similar watchlist-box input even when NER returns no entity.
    if not organizations:
        compact_words = re.findall(r"[A-Za-z0-9.\-]+", original_query)
        if 1 <= len(compact_words) <= 6:
            fallback = resolve_entity(original_query)
            if fallback is not None:
                organizations = [original_query]
                logger.info(
                    "NER returned no organization; direct similarity fallback "
                    "resolved %r -> %s (score=%.3f)",
                    original_query,
                    fallback["ticker"],
                    fallback["score"],
                )

    for organization in organizations:
        resolved = resolve_entity(organization)
        if resolved is None:
            logger.info(
                "Ticker similarity: no supported match for NER entity=%r",
                organization,
            )
            continue

        # Locate the entity in the original query for stable output ordering.
        start = original_query.lower().find(organization.lower())
        events.append({
            "start": start if start >= 0 else len(original_query),
            "ticker": resolved["ticker"],
            "company": resolved["company"],
            "resolution_method": resolved["resolution_method"],
            "score": resolved["score"],
            "matched_entity": organization,
            "matched_name": resolved.get("matched_name", ""),
            "candidates": resolved.get("candidates", []),
        })

        logger.info(
            "Ticker similarity: entity=%r -> %s (score=%.3f)",
            organization,
            resolved["ticker"],
            resolved["score"],
        )

    # Preserve the user's mention order and remove duplicates. Direct tickers
    # win over an NER match for the same canonical symbol.
    events.sort(key=lambda item: (item["start"], item["resolution_method"] != "direct_ticker"))

    tickers: list[str] = []
    resolutions: list[dict] = []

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
            "matched_entity": event.get("matched_entity", ""),
            "matched_name": event.get("matched_name", ""),
            "candidates": event.get("candidates", []),
        })

    if not tickers:
        return {
            "success": False,
            "query": original_query,
            "tickers": [],
            "resolutions": [],
            "error": (
                "No supported company/entity was detected. "
                "FinQ currently supports 50 configured tickers."
            ),
        }

    return {
        "success": True,
        "query": original_query,
        "tickers": tickers,
        "resolutions": resolutions,
        "ticker": tickers[0],
        "company": resolutions[0].get("company", ""),
        "resolution_method": resolutions[0]["resolution_method"],
    }


def _resolve_ticker(query: str) -> dict:
    """Backward-compatible single-ticker resolver."""
    return _resolve_tickers(query)


@tool
def resolve_ticker(query: str) -> str:
    """
    Resolve supported company names/entities or explicit tickers.

    Company resolution is:
        natural-language query -> NER -> similarity search -> canonical ticker

    Multiple supported securities are preserved in query order.
    """
    return json.dumps(_resolve_ticker(query), indent=2)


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

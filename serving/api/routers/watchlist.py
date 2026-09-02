from __future__ import annotations

"""
Watchlist & portfolio-insights routes.

Routes
------
GET  /api/watchlist/analyse          → portfolio metrics for a list of tickers
GET  /api/watchlist/compare          → independent market + sentiment snapshots
POST /api/watchlist/resolve          → resolve a natural-language name to a ticker
"""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from ai_core.tools.portfolio_insights import analyze_watchlist
from ai_core.tools.agent_tools import get_sentiment_context
from real_data.market_tool import get_market_analysis


router = APIRouter(prefix="/watchlist", tags=["watchlist"])


# ── Portfolio metrics ─────────────────────────────────────────────────────────


@router.get("/analyse")
def analyse_watchlist_endpoint(
    tickers: list[str] = Query(...),
    period: str = "3y",
    capital: Optional[float] = None,
):
    try:
        return analyze_watchlist(
            tickers,
            period=period,
            capital=capital,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )


# -----------------------------------------------------------------------------
# Shared signal snapshot (market behaviour + sentiment)
# -----------------------------------------------------------------------------

# These caches are intentionally process-local: the React client also keeps the
# completed snapshots in AppState, so navigation never forces a refetch.
_SIGNAL_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_SIGNAL_CACHE_TTL = 600  # seconds

_SENTIMENT_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_SENTIMENT_CACHE_TTL = 600

# The sentiment tool lazily initializes the FinBERT/torch stack. Multiple
# ticker snapshots are intentionally executed in parallel, so protect the
# tool entry point from concurrent initialization races.
_SENTIMENT_TOOL_LOCK = threading.Lock()


# ── Legacy/local FinBERT helpers ─────────────────────────────────────────────
#
# These are retained for compatibility with any existing code that may import
# them. The active sentiment path no longer depends on Yahoo Finance news.
# _sentiment_snapshot() below uses the project's authoritative
# get_sentiment_context() tool instead.
#

_FINBERT = None
_FINBERT_INIT_LOCK = __import__("threading").Lock()


def _get_finbert():
    global _FINBERT

    if _FINBERT is not None:
        return _FINBERT

    with _FINBERT_INIT_LOCK:
        if _FINBERT is not None:
            return _FINBERT

        try:
            from transformers import pipeline
            import torch

            device = 0 if torch.cuda.is_available() else -1

            _FINBERT = pipeline(
                "text-classification",
                model="ProsusAI/finbert",
                top_k=None,
                device=device,
            )

            return _FINBERT

        except Exception:
            return None


def _yahoo_news(
    ticker: str,
    max_articles: int = 5,
) -> list[dict[str, Any]]:
    """
    Legacy Yahoo Finance news helper.

    The active watchlist sentiment path does NOT call this function anymore.
    It is retained so existing imports/internal callers do not break.
    """
    import yfinance as yf

    try:
        raw_items = getattr(
            yf.Ticker(ticker),
            "news",
            None,
        ) or []
    except Exception:
        raw_items = []

    # yfinance exposes the same Yahoo news feed through Search on some
    # versions where Ticker.news is empty.
    if not raw_items:
        try:
            search_cls = getattr(yf, "Search", None)

            if search_cls is not None:
                search = search_cls(
                    ticker,
                    max_results=max(5, max_articles),
                    news_count=max_articles,
                )
                raw_items = getattr(
                    search,
                    "news",
                    None,
                ) or []
        except Exception:
            raw_items = []

    articles: list[dict[str, Any]] = []

    for item in raw_items[:max_articles]:
        content = (
            item.get("content")
            if isinstance(item, dict)
            else None
        )

        if not isinstance(content, dict):
            content = item if isinstance(item, dict) else {}

        title = str(
            content.get("title")
            or item.get("title")
            or ""
        ).strip()

        summary = str(
            content.get("summary")
            or content.get("description")
            or item.get("summary")
            or item.get("description")
            or ""
        ).strip()

        if not title and not summary:
            continue

        provider = content.get("provider")

        if isinstance(provider, dict):
            publisher = str(
                provider.get("displayName")
                or "Yahoo Finance"
            )
        else:
            publisher = str(
                content.get("publisher")
                or item.get("publisher")
                or "Yahoo Finance"
            )

        canonical_url = content.get("canonicalUrl")

        if isinstance(canonical_url, dict):
            link = str(
                canonical_url.get("url")
                or ""
            )
        else:
            link = str(
                content.get("link")
                or item.get("link")
                or ""
            )

        published = (
            content.get("pubDate")
            or item.get("providerPublishTime")
            or item.get("pubDate")
            or ""
        )

        articles.append(
            {
                "title": title,
                "summary": summary[:1000],
                "source": publisher,
                "url": link,
                "date": published,
                "text": (
                    f"{title}. {summary}"
                ).strip()[:2000],
            }
        )

    return articles


def _score_financial_news(
    ticker: str,
    articles: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Legacy Yahoo-news FinBERT scorer.

    Kept for backwards compatibility. The active comparison endpoint now
    uses get_sentiment_context() instead.
    """
    if not articles:
        return {
            "available": False,
            "symbol": ticker,
            "source_type": "yahoo_finance_news",
            "article_count": 0,
            "error": (
                "No recent Yahoo Finance news found for this ticker."
            ),
        }

    finbert = _get_finbert()

    if finbert is None:
        return {
            "available": False,
            "symbol": ticker,
            "source_type": "finbert_unavailable",
            "article_count": 0,
            "error": (
                "FinBERT is not available in the serving environment."
            ),
        }

    scored: list[dict[str, Any]] = []

    for article in articles:
        try:
            predictions = finbert(
                article["text"],
                truncation=True,
                max_length=512,
            )

            if (
                isinstance(predictions, list)
                and predictions
                and isinstance(predictions[0], list)
            ):
                predictions = predictions[0]

            scores = {
                str(item.get("label", "")).lower(): float(
                    item.get("score", 0.0)
                )
                for item in predictions
                if isinstance(item, dict)
            }

            positive = scores.get("positive", 0.0)
            neutral = scores.get("neutral", 0.0)
            negative = scores.get("negative", 0.0)

            score_map = {
                "positive": positive,
                "neutral": neutral,
                "negative": negative,
            }

            label = max(
                score_map,
                key=score_map.get,
            )

            scored.append(
                {
                    "title": article["title"],
                    "source": article["source"],
                    "url": article["url"],
                    "date": article["date"],
                    "label": label,
                    "score": round(
                        max(
                            positive,
                            neutral,
                            negative,
                        ),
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

        except Exception:
            continue

    if not scored:
        return {
            "available": False,
            "symbol": ticker,
            "source_type": "finbert",
            "article_count": 0,
            "error": (
                "FinBERT could not score the retrieved news."
            ),
        }

    n = len(scored)

    avg_positive = (
        sum(x["positive"] for x in scored) / n
    )
    avg_neutral = (
        sum(x["neutral"] for x in scored) / n
    )
    avg_negative = (
        sum(x["negative"] for x in scored) / n
    )

    sentiment_index = (
        avg_positive - avg_negative
    )

    if sentiment_index > 0.15:
        overall = "positive"
    elif sentiment_index < -0.15:
        overall = "negative"
    else:
        overall = "neutral"

    return {
        "available": True,
        "symbol": ticker,
        "source_type": "finbert_yahoo_news",
        "article_count": n,
        "positive_count": sum(
            x["label"] == "positive"
            for x in scored
        ),
        "neutral_count": sum(
            x["label"] == "neutral"
            for x in scored
        ),
        "negative_count": sum(
            x["label"] == "negative"
            for x in scored
        ),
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
        "sentiment_score": round(
            sentiment_index,
            4,
        ),
        "overall_sentiment": overall,
        "articles": scored,
    }


def _article_evidence_from_scores(
    scored: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Turn scored article records into factual UI evidence.

    The evidence is intentionally tied to article titles and FinBERT labels.
    It never invents a qualitative theme that is not present in the retrieved
    articles.
    """
    positive_articles = [
        a
        for a in scored
        if a.get("label") == "positive"
    ]

    negative_articles = [
        a
        for a in scored
        if a.get("label") == "negative"
    ]

    neutral_articles = [
        a
        for a in scored
        if a.get("label") == "neutral"
    ]

    total = len(scored)

    positive_signals = [
        str(
            a.get("title")
            or "Positive financial coverage"
        )
        for a in positive_articles[:3]
    ]

    negative_signals = [
        str(
            a.get("title")
            or "Negative financial coverage"
        )
        for a in negative_articles[:3]
    ]

    key_themes = []

    if positive_articles:
        key_themes.append(
            f"Positive coverage: "
            f"{len(positive_articles)}/{total} articles"
        )

    if negative_articles:
        key_themes.append(
            f"Negative coverage: "
            f"{len(negative_articles)}/{total} articles"
        )

    if neutral_articles:
        key_themes.append(
            f"Neutral/mixed coverage: "
            f"{len(neutral_articles)}/{total} articles"
        )

    return {
        "positive_signals": positive_signals,
        "negative_signals": negative_signals,
        "key_themes": key_themes[:4],
        "evidence_summary": (
            f"FinBERT scored {total} recent article(s): "
            f"{len(positive_articles)} positive, "
            f"{len(negative_articles)} negative, "
            f"and {len(neutral_articles)} neutral."
        ),
        "articles": scored,
    }


def _enrich_sentiment_with_yahoo_evidence(
    symbol: str,
    sentiment: dict[str, Any],
) -> dict[str, Any]:
    """
    Legacy Yahoo-evidence enrichment.

    The active sentiment path no longer requires Yahoo Finance news.
    """
    result = (
        dict(sentiment)
        if isinstance(sentiment, dict)
        else {}
    )

    try:
        articles = _yahoo_news(
            symbol,
            max_articles=5,
        )

        if not articles:
            return result

        detailed = _score_financial_news(
            symbol,
            articles,
        )

        if not detailed.get("available"):
            return result

        evidence = _article_evidence_from_scores(
            detailed.get("articles") or []
        )

        result.update(
            {
                "positive_signals": evidence[
                    "positive_signals"
                ],
                "negative_signals": evidence[
                    "negative_signals"
                ],
                "key_themes": evidence[
                    "key_themes"
                ],
                "evidence_summary": evidence[
                    "evidence_summary"
                ],
                "articles": evidence["articles"],
                "evidence_source": "finbert_yahoo_news",
                "evidence_article_count": detailed.get(
                    "article_count",
                    0,
                ),
            }
        )

        if result.get("sentiment_score") is None:
            for field in (
                "sentiment_score",
                "sentiment_index",
                "overall_sentiment",
            ):
                if detailed.get(field) is not None:
                    result[field] = detailed[field]

        return result

    except Exception:
        return result


# -----------------------------------------------------------------------------
# ACTIVE SENTIMENT IMPLEMENTATION
# -----------------------------------------------------------------------------


def _sentiment_snapshot(
    ticker: str,
    detailed: bool = False,
) -> dict[str, Any]:
    """
    Return ticker-specific sentiment using the project's authoritative
    get_sentiment_context tool.

    This deliberately avoids the duplicate Yahoo Finance news implementation.

    The sentiment tool is responsible for:
        news retrieval
        FinBERT scoring
        aggregate sentiment
        article-level evidence

    This function only adapts that result to the watchlist API contract.
    """
    symbol = str(ticker).strip().upper()

    if not symbol:
        return {
            "available": False,
            "symbol": symbol,
            "source_type": "validation_error",
            "article_count": 0,
            "error": "A valid ticker is required.",
        }

    now = time.time()

    # -------------------------------------------------------------------------
    # Cache
    # -------------------------------------------------------------------------

    cached = _SENTIMENT_CACHE.get(symbol)

    if cached and now - cached[0] < _SENTIMENT_CACHE_TTL:
        cached_result = dict(cached[1])

        # The authoritative sentiment tool uses `sentiment_index`.
        # The watchlist/frontend contract also exposes `sentiment_score`.
        if cached_result.get("sentiment_score") is None:
            sentiment_index = cached_result.get(
                "sentiment_index"
            )

            if sentiment_index is not None:
                cached_result["sentiment_score"] = (
                    sentiment_index
                )

        # Detailed evidence can be generated locally from the already
        # retrieved article-level FinBERT results. No Yahoo call is needed.
        if detailed and cached_result.get("available"):
            articles = cached_result.get("articles") or []

            if (
                articles
                and not cached_result.get("positive_signals")
                and not cached_result.get("negative_signals")
            ):
                evidence = _article_evidence_from_scores(
                    articles
                )

                cached_result.update(
                    {
                        "positive_signals": evidence[
                            "positive_signals"
                        ],
                        "negative_signals": evidence[
                            "negative_signals"
                        ],
                        "key_themes": evidence[
                            "key_themes"
                        ],
                        "evidence_summary": evidence[
                            "evidence_summary"
                        ],
                        "evidence_source": (
                            "get_sentiment_context"
                        ),
                        "evidence_article_count": len(
                            articles
                        ),
                    }
                )

                _SENTIMENT_CACHE[symbol] = (
                    cached[0],
                    cached_result,
                )

        return cached_result

    # -------------------------------------------------------------------------
    # Authoritative sentiment tool
    # -------------------------------------------------------------------------

    try:
        # get_sentiment_context lazily initializes the FinBERT/torch stack.
        # Serialize sentiment-tool entry so concurrent multi-ticker requests
        # cannot race during model initialization.
        with _SENTIMENT_TOOL_LOCK:
            raw = get_sentiment_context.invoke(
                {
                    "symbol": symbol,
                    "max_articles": 5,
                }
            )

        if isinstance(raw, str):
            try:
                result = json.loads(raw)

            except (
                json.JSONDecodeError,
                TypeError,
                ValueError,
            ):
                result = {
                    "available": False,
                    "symbol": symbol,
                    "source_type": (
                        "sentiment_parse_error"
                    ),
                    "article_count": 0,
                    "error": (
                        "Sentiment tool returned "
                        "invalid JSON."
                    ),
                }

        elif isinstance(raw, dict):
            result = dict(raw)

        else:
            result = {
                "available": False,
                "symbol": symbol,
                "source_type": "sentiment_error",
                "article_count": 0,
                "error": (
                    "Sentiment tool returned "
                    "an unsupported result."
                ),
            }

    except Exception as exc:
        result = {
            "available": False,
            "symbol": symbol,
            "source_type": "sentiment_error",
            "article_count": 0,
            "error": str(exc)[:240],
        }

    # -------------------------------------------------------------------------
    # Normalize result
    # -------------------------------------------------------------------------

    result["symbol"] = symbol

    # `get_sentiment_context()` returns `sentiment_index`.
    # Preserve it and expose the frontend-compatible alias.
    if result.get("sentiment_score") is None:
        sentiment_index = result.get(
            "sentiment_index"
        )

        if sentiment_index is not None:
            result["sentiment_score"] = (
                sentiment_index
            )

    # Generate detailed evidence from the SAME article results.
    #
    # Important:
    # We do NOT call _yahoo_news() here.
    # Therefore detailed multi-ticker comparison does not create an additional
    # Yahoo Finance request.
    if detailed and result.get("available"):
        articles = result.get("articles") or []

        if articles:
            evidence = _article_evidence_from_scores(
                articles
            )

            result.update(
                {
                    "positive_signals": evidence[
                        "positive_signals"
                    ],
                    "negative_signals": evidence[
                        "negative_signals"
                    ],
                    "key_themes": evidence[
                        "key_themes"
                    ],
                    "evidence_summary": evidence[
                        "evidence_summary"
                    ],
                    "evidence_source": (
                        "get_sentiment_context"
                    ),
                    "evidence_article_count": len(
                        articles
                    ),
                }
            )

    # Only cache successful sentiment results.
    if result.get("available"):
        _SENTIMENT_CACHE[symbol] = (
            now,
            result,
        )

    return result


# -----------------------------------------------------------------------------
# Sentiment confidence
# -----------------------------------------------------------------------------


def _sentiment_confidence(
    sentiment: dict[str, Any],
) -> str:
    """
    Return a transparent confidence label from the amount of evidence
    available.

    This is a data-quality label, not a prediction probability.
    """
    if (
        not isinstance(sentiment, dict)
        or not sentiment.get("available")
    ):
        return "low"

    count = sentiment.get("article_count")

    try:
        count = (
            int(count)
            if count is not None
            else None
        )
    except (TypeError, ValueError):
        count = None

    if count is not None:
        if count >= 5:
            return "high"

        if count >= 3:
            return "medium"

        return "low"

    return "medium"


# -----------------------------------------------------------------------------
# Market/sentiment relationship
# -----------------------------------------------------------------------------


def _add_signal_relationship(
    sentiment: dict[str, Any],
    market: dict[str, Any],
) -> dict[str, Any]:
    """
    Complete deterministic cross-signal fields from supplied evidence.
    """
    result = (
        dict(sentiment)
        if isinstance(sentiment, dict)
        else {}
    )

    # Confidence is always explicit.
    result["confidence"] = (
        result.get("confidence")
        or _sentiment_confidence(result)
    )

    current = market.get("current_signal") or {}
    trend = current.get("trend") or {}

    score = result.get("sentiment_score")

    # Prefer 20-day momentum.
    momentum = trend.get("momentum_20_pct")

    market_direction = 0

    if momentum is not None:
        try:
            momentum = float(momentum)

            if momentum > 0:
                market_direction = 1
            elif momentum < 0:
                market_direction = -1

        except (TypeError, ValueError):
            market_direction = 0

    # Fallback to trend votes.
    if market_direction == 0:
        bullish_votes = trend.get("bullish_votes")
        bearish_votes = trend.get("bearish_votes")

        try:
            if float(bullish_votes or 0) > float(
                bearish_votes or 0
            ):
                market_direction = 1

            elif float(bearish_votes or 0) > float(
                bullish_votes or 0
            ):
                market_direction = -1

        except (TypeError, ValueError):
            pass

    # Fallback to trend name.
    if market_direction == 0:
        trend_name = str(
            trend.get("trend") or ""
        ).lower()

        if (
            "uptrend" in trend_name
            or trend_name in {
                "bullish",
                "up",
            }
        ):
            market_direction = 1

        elif (
            "downtrend" in trend_name
            or trend_name in {
                "bearish",
                "down",
            }
        ):
            market_direction = -1

    result["market_bias"] = (
        "bullish"
        if market_direction > 0
        else "bearish"
        if market_direction < 0
        else "neutral"
    )

    # -------------------------------------------------------------------------
    # Sentiment/market relationship
    # -------------------------------------------------------------------------

    try:
        score_value = (
            float(score)
            if score is not None
            else None
        )

    except (TypeError, ValueError):
        score_value = None

    if score_value is None:
        result["signal_relationship"] = "unavailable"

    else:
        if score_value > 0.15:
            sentiment_direction = 1
        elif score_value < -0.15:
            sentiment_direction = -1
        else:
            sentiment_direction = 0

        if (
            sentiment_direction == 0
            or market_direction == 0
        ):
            result["signal_relationship"] = "neutral"

        elif sentiment_direction == market_direction:
            result["signal_relationship"] = "aligned"

        else:
            result["signal_relationship"] = "divergent"

    return result


# -----------------------------------------------------------------------------
# Complete per-ticker signal
# -----------------------------------------------------------------------------


def _cached_signal(
    ticker: str,
    detailed: bool = False,
) -> dict[str, Any]:
    """
    Build one complete signal snapshot.

    Market analysis and sentiment are executed independently and in parallel.
    """
    symbol = str(ticker).strip().upper()
    now = time.time()

    cached = _SIGNAL_CACHE.get(symbol)

    if cached and now - cached[0] < _SIGNAL_CACHE_TTL:
        snapshot = cached[1]

        if isinstance(snapshot, dict):
            market = snapshot.get("market") or {}

            sentiment = _add_signal_relationship(
                snapshot.get("sentiment") or {},
                {
                    "current_signal": {
                        "trend": {
                            "momentum_20_pct": market.get(
                                "momentum_20_pct"
                            ),
                            "bullish_votes": market.get(
                                "bullish_votes"
                            ),
                            "bearish_votes": market.get(
                                "bearish_votes"
                            ),
                            "trend": market.get(
                                "trend"
                            ),
                        }
                    }
                },
            )

            snapshot["sentiment"] = sentiment

            cached = (
                cached[0],
                snapshot,
            )

            _SIGNAL_CACHE[symbol] = cached

        return cached[1]

    # -------------------------------------------------------------------------
    # Market loader
    # -------------------------------------------------------------------------

    def load_market():
        try:
            return (
                get_market_analysis(symbol) or {},
                None,
            )

        except Exception as exc:
            return (
                {},
                str(exc)[:240],
            )

    # -------------------------------------------------------------------------
    # Parallel market + sentiment
    # -------------------------------------------------------------------------

    with ThreadPoolExecutor(
        max_workers=2
    ) as executor:

        market_future = executor.submit(
            load_market
        )

        sentiment_future = executor.submit(
            _sentiment_snapshot,
            symbol,
            detailed,
        )

        market, market_error = (
            market_future.result()
        )

        sentiment = (
            sentiment_future.result()
        )

    # -------------------------------------------------------------------------
    # Extract market components
    # -------------------------------------------------------------------------

    current = (
        market.get("current_signal")
        or {}
    )

    trend = (
        current.get("trend")
        or {}
    )

    volatility = (
        current.get("volatility")
        or {}
    )

    anomaly = (
        current.get("anomaly")
        or {}
    )

    sentiment = _add_signal_relationship(
        sentiment,
        market,
    )

    # -------------------------------------------------------------------------
    # Construct stable frontend snapshot
    # -------------------------------------------------------------------------

    snapshot = {
        "ticker": symbol,

        "available": (
            bool(market)
            or bool(
                sentiment.get("available")
            )
        ),

        "market": {
            "ticker": symbol,

            "trend": trend.get(
                "trend"
            ),

            "trend_strength": trend.get(
                "trend_strength"
            ),

            "bullish_votes": trend.get(
                "bullish_votes"
            ),

            "bearish_votes": trend.get(
                "bearish_votes"
            ),

            "price": trend.get(
                "price"
            ),

            "sma_20": trend.get(
                "sma_20"
            ),

            "sma_50": trend.get(
                "sma_50"
            ),

            "ema_20": trend.get(
                "ema_20"
            ),

            "momentum_20_pct": trend.get(
                "momentum_20_pct"
            ),

            "return_pct": current.get(
                "return_pct"
            ),

            "volatility_pct": volatility.get(
                "current_volatility_pct"
            ),

            "volatility_percentile": volatility.get(
                "historical_percentile"
            ),

            "volatility_regime": volatility.get(
                "regime"
            ),

            "anomaly": anomaly.get(
                "is_anomaly"
            ),

            "anomaly_score": anomaly.get(
                "anomaly_score"
            ),

            "flags": current.get(
                "flags",
                [],
            ),

            "as_of": current.get(
                "date"
            ),

            "data_source": (
                market.get(
                    "data_source"
                )
                or "market signal engine"
            ),

            "error": market_error,
        },

        "sentiment": sentiment,

        "errors": {
            "market": market_error,

            "sentiment": (
                sentiment.get("error")
                if isinstance(
                    sentiment,
                    dict,
                )
                else None
            ),
        },
    }

    # -------------------------------------------------------------------------
    # Cache successful/partial snapshots
    # -------------------------------------------------------------------------

    if snapshot["available"]:
        ttl = (
            _SIGNAL_CACHE_TTL
            if sentiment.get("available")
            else 30
        )

        _SIGNAL_CACHE[symbol] = (
            now,
            snapshot,
        )

    return snapshot


def _build_signal_snapshot(
    ticker: str,
    detailed: bool = False,
) -> dict[str, Any]:
    return _cached_signal(
        ticker,
        detailed,
    )


# -----------------------------------------------------------------------------
# Compare endpoint
# -----------------------------------------------------------------------------


@router.get("/compare")
def compare_watchlist_endpoint(
    tickers: list[str] = Query(...),
    detailed: bool = Query(False),
):
    """
    Return independent deterministic signal snapshots for each ticker.

    Every ticker gets its own:
        market analysis
        sentiment analysis
        signal relationship

    This is intentionally independent per ticker so one company's sentiment
    can never overwrite another company's sentiment.
    """

    clean = []
    seen = set()

    for ticker in tickers:
        value = str(ticker).strip().upper()

        if value and value not in seen:
            seen.add(value)
            clean.append(value)

    if not clean:
        raise HTTPException(
            status_code=400,
            detail="At least one ticker is required.",
        )

    signals: dict[str, Any] = {}
    errors: dict[str, Any] = {}

    with ThreadPoolExecutor(
        max_workers=min(
            6,
            len(clean),
        )
    ) as executor:

        futures = {
            executor.submit(
                _build_signal_snapshot,
                ticker,
                detailed,
            ): ticker
            for ticker in clean
        }

        for future in as_completed(futures):
            ticker = futures[future]

            try:
                snapshot = future.result()

                signals[ticker] = snapshot

                if not snapshot.get(
                    "available"
                ):
                    errors[ticker] = (
                        snapshot.get(
                            "errors"
                        )
                        or "No market or sentiment data available."
                    )

            except Exception as exc:
                errors[ticker] = str(exc)[:240]

    return {
        "tickers": clean,

        "signals": {
            ticker: signals[ticker]
            for ticker in clean
            if ticker in signals
        },

        "errors": errors,

        "cached_ttl_seconds": (
            _SIGNAL_CACHE_TTL
        ),
    }


# ── Ticker resolver ───────────────────────────────────────────────────────────


class ResolveRequest(BaseModel):
    query: str


@router.post("/resolve")
def resolve_ticker_endpoint(
    body: ResolveRequest,
):
    """
    Resolve a natural-language company name or query to a canonical ticker.

    Examples
      {"query": "Nvidia"}           → {"ticker": "NVDA", "success": true}
      {"query": "Reliance"}         → {"ticker": "RELIANCE.NS", "success": true}
      {"query": "Analyse Tesla"}    → {"ticker": "TSLA", "success": true}
    """
    try:
        from ai_core.tools.agent_tools import resolve_ticker

        raw = resolve_ticker.invoke(
            body.query
        )

        result = (
            json.loads(raw)
            if isinstance(raw, str)
            else raw
        )

        return result

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )
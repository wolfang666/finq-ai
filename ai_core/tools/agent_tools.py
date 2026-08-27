"""LangChain tools used by the FinQ AI analysis agents.

The runtime intentionally stays small: dynamic Yahoo Finance ticker resolution,
Yahoo/news retrieval with FinBERT sentiment, deterministic market signals, and
web news search, Yahoo Finance market signals, and FinBERT sentiment.
"""

import json
import logging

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


def _resolve_ticker(query: str) -> dict:
    """
    Resolve a natural-language company/security query to a
    canonical Yahoo Finance ticker.

    Examples
    --------
    "Nvidia"
        -> NVDA

    "Analyse Nvidia current market behaviour"
        -> NVDA

    "What is Tesla volatility?"
        -> TSLA

    "Analyse Apple's sentiment"
        -> AAPL

    "NVDA"
        -> NVDA

    No hardcoded company-to-ticker mapping is used.
    """

    import re
    import yfinance as yf

    # =========================================================================
    # Original query
    # =========================================================================

    original_query = (
        query or ""
    ).strip()

    if not original_query:
        return {
            "success": False,
            "query": original_query,
            "error": "Empty query.",
        }

    # =========================================================================
    # 1. Clean natural-language query
    # =========================================================================

    search_query = original_query
    # Normalize English possessives.
    # Handles:
    #   Nvidia's  -> Nvidia
    #   Apple's   -> Apple
    #   Tesla’s   -> Tesla
    search_query = re.sub(
        r"(?i)([A-Za-z0-9.-]+)[’']s\b",
        r"\1",
        search_query,
    )
    # Remove common command/question prefixes.
    search_query = re.sub(
        r"\b(include|including|"
        r"cover|covering|"
        r"with|about|of|for|"
        r"and|or|"
        r"please|the|its|it|"
        r"do\s+not|don't|dont|"
        r"predict|prediction|"
         r"future|forecast)\b",
        " ",
        search_query,
        flags=re.IGNORECASE,
    )

    # =========================================================================
    # 2. Remove analytical words
    # =========================================================================

    analysis_words = [
        "current",
        "currently",
        "latest",
        "recent",
        "market",
        "behaviour",
        "behavior",
        "analysis",
        "analyse",
        "analyze",
        "volatility",
        "sentiment",
        "trend",
        "momentum",
        "price",
        "performance",
        "seasonality",
        "anomaly",
        "anomalies",
        "risk",
        "risks",
        "stock",
        "stocks",
        "share",
        "shares",
        "today",
        "now",
    ]

    for word in analysis_words:

        search_query = re.sub(
            rf"\b{re.escape(word)}\b",
            " ",
            search_query,
            flags=re.IGNORECASE,
        )

    # =========================================================================
    # 3. Remove request words
    # =========================================================================

    search_query = re.sub(
        r"\b(include|including|"
        r"cover|covering|"
        r"with|about|of|for|"
        r"please|the|its|it|"
        r"do\s+not|don't|dont|"
        r"predict|prediction|"
        r"future|forecast)\b",
        " ",
        search_query,
        flags=re.IGNORECASE,
    )

    # =========================================================================
    # 4. Remove punctuation and normalize whitespace
    # =========================================================================

    search_query = re.sub(
        r"[?!.,;:()\[\]{}]+",
        " ",
        search_query,
    )

    search_query = re.sub(
        r"\s+",
        " ",
        search_query,
    ).strip()

    if not search_query:
        search_query = original_query

    logger.info(
        "Ticker resolver cleaned query: %r -> %r",
        original_query,
        search_query,
    )

    # =========================================================================
    # 5. Ticker pattern
    # =========================================================================

    ticker_pattern = (
        r"^[A-Za-z0-9]{1,15}"
        r"(?:[.-][A-Za-z0-9]{1,6})?$"
    )

    # =========================================================================
    # 6. Direct ticker validation
    #
    # IMPORTANT:
    #
    # Do NOT assume:
    #
    #     Tesla -> TESLA
    #
    # Instead, Yahoo Finance must confirm that the exact symbol exists.
    # =========================================================================

    if re.fullmatch(
        ticker_pattern,
        search_query,
    ):

        candidate = (
            search_query
            .upper()
            .strip()
        )

        try:

            direct_search = yf.Search(
                candidate,
                max_results=10,
            )

            direct_quotes = (
                getattr(
                    direct_search,
                    "quotes",
                    None,
                )
                or []
            )

            exact_matches = []

            for quote in direct_quotes:

                quote_symbol = str(
                    quote.get(
                        "symbol",
                        "",
                    )
                ).strip().upper()

                if quote_symbol == candidate:

                    exact_matches.append(
                        quote
                    )

            if exact_matches:

                quote = exact_matches[0]

                quote_type = str(
                    quote.get(
                        "quoteType",
                        "",
                    )
                ).upper()

                company_name = (
                    quote.get(
                        "longname"
                    )
                    or quote.get(
                        "shortname"
                    )
                    or ""
                )

                exchange = (
                    quote.get(
                        "exchange"
                    )
                    or quote.get(
                        "exchDisp"
                    )
                    or ""
                )

                return {
                    "success": True,
                    "query": original_query,
                    "search_query": search_query,
                    "ticker": candidate,
                    "company": str(
                        company_name
                    ),
                    "exchange": str(
                        exchange
                    ),
                    "asset_type": (
                        quote_type.lower()
                        if quote_type
                        else "equity"
                    ),
                    "resolution_method":
                        "direct_ticker",
                }

        except Exception as exc:

            logger.debug(
                "Direct ticker validation failed: %s",
                exc,
            )

    # =========================================================================
    # 7. Search Yahoo Finance
    # =========================================================================

    try:

        search = yf.Search(
            search_query,
            max_results=10,
        )

        quotes = (
            getattr(
                search,
                "quotes",
                None,
            )
            or []
        )

    except Exception as exc:

        logger.exception(
            "Yahoo Finance search failed."
        )

        return {
            "success": False,
            "query": original_query,
            "search_query": search_query,
            "error": str(exc),
        }

    # =========================================================================
    # 8. Fallback search
    #
    # If the cleaned query is still too complicated, progressively
    # shorten it.
    # =========================================================================

    if not quotes:

        words = search_query.split()

        for end in range(
            len(words),
            0,
            -1,
        ):

            candidate_query = (
                " ".join(
                    words[:end]
                )
                .strip()
            )

            if not candidate_query:
                continue

            try:

                fallback_search = yf.Search(
                    candidate_query,
                    max_results=10,
                )

                fallback_quotes = (
                    getattr(
                        fallback_search,
                        "quotes",
                        None,
                    )
                    or []
                )

                if fallback_quotes:

                    quotes = fallback_quotes

                    search_query = (
                        candidate_query
                    )

                    break

            except Exception:

                continue

    # =========================================================================
    # 9. No results
    # =========================================================================

    if not quotes:

        return {
            "success": False,
            "query": original_query,
            "search_query": search_query,
            "error": (
                "No matching security found."
            ),
        }

    # =========================================================================
    # 10. Build candidates
    # =========================================================================

    candidates = []

    for quote in quotes:

        symbol = quote.get(
            "symbol"
        )

        if not symbol:
            continue

        symbol = str(
            symbol
        ).strip().upper()

        # Reject malformed symbols.
        if not re.fullmatch(
            ticker_pattern,
            symbol,
        ):
            continue

        quote_type = str(
            quote.get(
                "quoteType",
                "",
            )
        ).upper()

        company_name = (
            quote.get(
                "longname"
            )
            or quote.get(
                "shortname"
            )
            or ""
        )

        exchange = (
            quote.get(
                "exchange"
            )
            or quote.get(
                "exchDisp"
            )
            or ""
        )

        score = quote.get(
            "score",
            0,
        )

        try:
            score = float(score)
        except Exception:
            score = 0.0

        candidates.append(
            {
                "ticker": symbol,
                "company": str(
                    company_name
                ),
                "exchange": str(
                    exchange
                ),
                "asset_type": quote_type,
                "score": score,
            }
        )

    # =========================================================================
    # 11. No valid candidates
    # =========================================================================

    if not candidates:

        return {
            "success": False,
            "query": original_query,
            "search_query": search_query,
            "error": (
                "Yahoo Finance returned "
                "no valid ticker."
            ),
        }

    # =========================================================================
    # 12. Candidate ranking
    #
    # This is the important part.
    #
    # For:
    #
    #     Tesla
    #
    # Yahoo can return:
    #
    #     TSLA       Tesla, Inc.                   NASDAQ   EQUITY
    #     TL0.F      Tesla Inc.                   FRA      EQUITY
    #     TSLA.WA    Tesla, Inc.                   WSE      EQUITY
    #     TSLZ       T-Rex 2X Inverse Tesla ETF    BTS      ETF
    #
    # We want TSLA.
    # =========================================================================

    query_lower = (
        search_query
        .lower()
        .strip()
    )

    # Extract meaningful words from the search query.
    query_words = [
        word.lower()
        for word in re.findall(
            r"[a-zA-Z]+",
            search_query,
        )
        if len(word) > 2
    ]

    def candidate_rank(
        candidate: dict,
    ) -> float:
        """
        Calculate a ranking score.

        Higher is better.
        """

        ticker = (
            candidate.get(
                "ticker",
                "",
            )
            .upper()
            .strip()
        )

        company = (
            candidate.get(
                "company",
                "",
            )
            .lower()
            .strip()
        )

        exchange = (
            candidate.get(
                "exchange",
                "",
            )
            .upper()
            .strip()
        )

        asset_type = (
            candidate.get(
                "asset_type",
                "",
            )
            .upper()
            .strip()
        )

        yahoo_score = candidate.get(
            "score",
            0,
        )

        try:
            yahoo_score = float(
                yahoo_score
            )
        except Exception:
            yahoo_score = 0.0

        rank = yahoo_score

        # ---------------------------------------------------------------------
        # Actual equity gets a very large preference.
        # ---------------------------------------------------------------------

        if asset_type in {
            "EQUITY",
            "STOCK",
            "COMMON STOCK",
        }:

            rank += 100_000

        elif asset_type == "ETF":

            rank -= 100_000

        elif asset_type in {
            "MUTUALFUND",
            "FUND",
            "INDEX",
            "OPTION",
            "FUTURE",
            "CRYPTOCURRENCY",
        }:

            rank -= 200_000

        # ---------------------------------------------------------------------
        # US exchange preference.
        # ---------------------------------------------------------------------

        if exchange in {
            "NASDAQ",
            "NMS",
            "NYSE",
            "NYQ",
            "NYSE ARCA",
            "NYSEAMERICAN",
        }:

            rank += 10_000

        elif (
            "NASDAQ"
            in exchange
            or "NYSE"
            in exchange
        ):

            rank += 10_000

        # ---------------------------------------------------------------------
        # Exact ticker match.
        #
        # Example:
        #
        #     User enters NVDA
        #
        #     NVDA should beat everything else.
        # ---------------------------------------------------------------------

        if query_lower == ticker.lower():

            rank += 50_000

        # ---------------------------------------------------------------------
        # Company-name relevance.
        #
        # Example:
        #
        #     Tesla
        #     Tesla, Inc.
        #
        # should receive a strong boost.
        # ---------------------------------------------------------------------

        for word in query_words:

            if word in company:

                rank += 5_000

        # ---------------------------------------------------------------------
        # Prefer the main company over derivative instruments.
        #
        # Example:
        #
        #     TSLZ contains Tesla-related results,
        #     but its company name does not represent Tesla, Inc.
        # ---------------------------------------------------------------------

        if (
            company
            and query_lower
            and query_lower in company
        ):

            rank += 10_000

        # ---------------------------------------------------------------------
        # Penalize leveraged/inverse ETF style names.
        # ---------------------------------------------------------------------

        derivative_terms = [
            "inverse",
            "2x",
            "3x",
            "leveraged",
            "daily",
            "short",
            "ultra",
            "bear",
            "bull",
        ]

        for term in derivative_terms:

            if term in company:

                rank -= 20_000

        return rank

    # =========================================================================
    # 13. Rank candidates
    # =========================================================================

    ranked_candidates = sorted(
        candidates,
        key=candidate_rank,
        reverse=True,
    )

    selected = (
        ranked_candidates[0]
    )

    selected_ticker = (
        selected["ticker"]
        .strip()
        .upper()
    )

    # =========================================================================
    # 14. Final validation
    # =========================================================================

    if not re.fullmatch(
        ticker_pattern,
        selected_ticker,
    ):

        return {
            "success": False,
            "query": original_query,
            "search_query": search_query,
            "error": (
                "Invalid ticker returned "
                "by Yahoo Finance."
            ),
        }

    # =========================================================================
    # 15. Return successful resolution
    # =========================================================================

    result = {
        "success": True,
        "query": original_query,
        "search_query": search_query,
        "ticker": selected_ticker,
        "company": selected.get(
            "company",
            "",
        ),
        "exchange": selected.get(
            "exchange",
            "",
        ),
        "asset_type": selected.get(
            "asset_type",
            "",
        ),
        "resolution_method":
            "yahoo_search",

        # Keep the candidates for debugging
        # and UI technical details.
        "candidates": ranked_candidates[
            :10
        ],
    }

    logger.info(
        "Ticker resolved: %s -> %s",
        original_query,
        selected_ticker,
    )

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

        from duckduckgo_search import DDGS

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


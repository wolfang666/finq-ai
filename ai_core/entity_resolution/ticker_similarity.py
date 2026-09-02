"""Deterministic similarity-based ticker resolution for FinQ's supported universe.

The module deliberately knows only the securities configured for the current
FinQ market-data cache. NER is responsible for extracting an organization
mention; this module only maps that mention to one of the supported tickers.

No LLM, Yahoo Finance, or web search is used here.
"""

from __future__ import annotations

from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# FinQ's fixed 50-ticker universe.
# ---------------------------------------------------------------------------
TICKER_UNIVERSE = frozenset(
    {
        "AAPL", "ABNB", "ADBE", "AMAT", "AMD", "AMZN", "AVGO", "BKNG",
        "CAT", "COST", "CRM", "CRWD", "CSCO", "GE", "GLD", "GOOGL",
        "GS", "HD", "IBM", "INTC", "INTU", "ISRG", "JNJ", "JPM",
        "KO", "LLY", "LRCX", "MA", "MCD", "META", "MS", "MSFT",
        "MU", "NFLX", "NOW", "NVDA", "ORCL", "PANW", "PEP", "PLTR",
        "QCOM", "QQQ", "SHOP", "TSLA", "TXN", "UBER", "UNH", "V",
        "WMT", "XOM",
    }
)


# Canonical names and practical aliases. Multiple aliases for the same ticker
# are intentionally indexed as separate documents so short/noisy NER output
# can still match the right security.
_COMPANY_ALIASES: dict[str, tuple[str, ...]] = {
    "AAPL": ("Apple", "Apple Inc", "Apple Incorporated"),
    "ABNB": ("Airbnb", "Airbnb Inc", "Airbnb Incorporated"),
    "ADBE": ("Adobe", "Adobe Inc", "Adobe Systems"),
    "AMAT": ("Applied Materials", "Applied Materials Inc"),
    "AMD": ("AMD", "Advanced Micro Devices", "Advanced Micro Devices Inc"),
    "AMZN": ("Amazon", "Amazon.com", "Amazon Inc", "Amazon Web Services"),
    "AVGO": ("Broadcom", "Broadcom Inc", "Broadcom Limited"),
    "BKNG": ("Booking Holdings", "Booking.com", "Booking Holdings Inc"),
    "CAT": ("Caterpillar", "Caterpillar Inc"),
    "COST": ("Costco", "Costco Wholesale", "Costco Wholesale Corporation"),
    "CRM": ("Salesforce", "Salesforce Inc", "Salesforce.com"),
    "CRWD": ("CrowdStrike", "CrowdStrike Holdings", "CrowdStrike Inc"),
    "CSCO": ("Cisco", "Cisco Systems", "Cisco Systems Inc"),
    "GE": ("GE", "General Electric", "General Electric Company"),
    "GLD": ("SPDR Gold Shares", "SPDR Gold", "Gold Shares", "GLD"),
    "GOOGL": ("Google", "Google LLC", "Alphabet", "Alphabet Inc", "Alphabet Class A"),
    "GS": ("Goldman Sachs", "Goldman Sachs Group", "The Goldman Sachs Group"),
    "HD": ("Home Depot", "The Home Depot", "Home Depot Inc"),
    "IBM": ("IBM", "International Business Machines", "International Business Machines Corporation"),
    "INTC": ("Intel", "Intel Corporation"),
    "INTU": ("Intuit", "Intuit Inc"),
    "ISRG": ("Intuitive Surgical", "Intuitive Surgical Inc"),
    "JNJ": ("Johnson & Johnson", "Johnson and Johnson", "Johnson Johnson"),
    "JPM": ("JPMorgan", "JPMorgan Chase", "JPMorgan Chase & Co", "JP Morgan"),
    "KO": ("Coca-Cola", "Coca Cola", "The Coca-Cola Company", "Coca Cola Company"),
    "LLY": ("Eli Lilly", "Eli Lilly and Company", "Eli Lilly & Co"),
    "LRCX": ("Lam Research", "Lam Research Corporation"),
    "MA": ("Mastercard", "Mastercard Incorporated", "MasterCard"),
    "MCD": ("McDonald's", "McDonalds", "McDonald's Corporation"),
    "META": ("Meta", "Meta Platforms", "Meta Platforms Inc", "Facebook"),
    "MS": ("Morgan Stanley", "Morgan Stanley & Co", "Morgan Stanley Inc"),
    "MSFT": ("Microsoft", "Microsoft Corporation", "Microsoft Corp"),
    "MU": ("Micron", "Micron Technology", "Micron Technology Inc"),
    "NFLX": ("Netflix", "Netflix Inc"),
    "NOW": ("ServiceNow", "ServiceNow Inc", "Service Now"),
    "NVDA": ("Nvidia", "NVIDIA", "Nvidia Corporation", "Nvidia Corp"),
    "ORCL": ("Oracle", "Oracle Corporation", "Oracle Corp"),
    "PANW": ("Palo Alto Networks", "Palo Alto Networks Inc"),
    "PEP": ("PepsiCo", "Pepsi", "PepsiCo Inc"),
    "PLTR": ("Palantir", "Palantir Technologies", "Palantir Technologies Inc"),
    "QCOM": ("Qualcomm", "Qualcomm Incorporated", "Qualcomm Inc"),
    "QQQ": ("Invesco QQQ", "QQQ", "Nasdaq QQQ", "Invesco QQQ Trust"),
    "SHOP": ("Shopify", "Shopify Inc"),
    "TSLA": ("Tesla", "Tesla Motors", "Tesla Inc", "Tesla Incorporated"),
    "TXN": ("Texas Instruments", "Texas Instruments Incorporated", "Texas Instruments Inc"),
    "UBER": ("Uber", "Uber Technologies", "Uber Technologies Inc"),
    "UNH": ("UnitedHealth", "UnitedHealth Group", "United Health", "UnitedHealth Group Incorporated"),
    "V": ("Visa", "Visa Inc"),
    "WMT": ("Walmart", "Walmart Inc", "Wal-Mart", "Wal Mart"),
    "XOM": ("Exxon Mobil", "ExxonMobil", "Exxon Mobil Corporation", "Exxon"),
}


# A little extra normalization is useful because NER output can contain
# punctuation, possessives, or slightly different company-name formatting.
def _normalise(text: str) -> str:
    import re

    value = (text or "").strip().lower()
    value = re.sub(r"[’']s\b", "", value)
    value = re.sub(r"[’']", "", value)
    value = value.replace("&", " and ")
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


# Build the search index once at import time. With only 50 securities this is
# tiny and makes each resolution effectively a local matrix lookup.
_DOCUMENTS: list[dict[str, str]] = []
for _ticker in sorted(TICKER_UNIVERSE):
    for _alias in _COMPANY_ALIASES[_ticker]:
        _DOCUMENTS.append(
            {
                "ticker": _ticker,
                "company": _COMPANY_ALIASES[_ticker][0],
                "alias": _alias,
            }
        )

_VECTORISER = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(2, 5),
    lowercase=True,
    sublinear_tf=True,
)
_MATRIX = _VECTORISER.fit_transform(
    [_normalise(document["alias"]) for document in _DOCUMENTS]
)


# Minimum accepted cosine similarity. Exact/near-exact aliases are normally
# much higher; the threshold is intentionally conservative for noisy text.
DEFAULT_THRESHOLD = 0.42


def _candidate_phrases(entity: str) -> list[str]:
    """Generate bounded phrase candidates from an NER span.

    NER models can occasionally over-extend an ORG span by attaching an
    instruction word (for example, ``"Compare Nvidia"``).  We do not keep a
    growing list of financial verbs here.  Instead, generate contiguous
    sub-phrases and let the fixed 50-company vocabulary decide which phrase,
    if any, is a plausible company name.
    """
    normalized = _normalise(entity)
    if not normalized:
        return []

    words = normalized.split()
    candidates = [normalized]

    # A company mention is normally short.  Evaluate every contiguous
    # sub-phrase up to six words; with FinQ's 50-name vocabulary this remains
    # tiny while handling prefixes/suffixes introduced by NER aggregation.
    max_words = min(len(words), 6)
    for size in range(1, max_words + 1):
        for start in range(0, len(words) - size + 1):
            phrase = " ".join(words[start:start + size])
            if phrase not in candidates:
                candidates.append(phrase)

    # Prefer the original span first, then shorter phrases only when their
    # similarity is materially better.  Deduplication keeps inference cheap.
    return candidates


def _score_query(normalized: str) -> tuple[Any, float, int]:
    """Return similarity scores, best document index and score."""
    query_vector = _VECTORISER.transform([normalized])
    scores = cosine_similarity(query_vector, _MATRIX)[0]
    best_index = int(scores.argmax())
    return scores, float(scores[best_index]), best_index


def resolve_entity(
    entity: str,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    top_k: int = 5,
) -> dict[str, Any] | None:
    """Resolve one NER organization span to a supported ticker.

    The resolver is deliberately tolerant of NER boundary errors.  If an NER
    span contains surrounding instruction text (for example ``"Compare
    Nvidia"``), bounded contiguous sub-phrases are scored against the fixed
    company/alias vocabulary and the strongest company match is selected.

    No LLM, Yahoo Finance, or web search is used here.
    """
    normalized_entity = _normalise(entity)
    if not normalized_entity:
        return None

    best_result: dict[str, Any] | None = None

    for phrase_index, phrase in enumerate(_candidate_phrases(normalized_entity)):
        exact_matches = [
            index
            for index, document in enumerate(_DOCUMENTS)
            if _normalise(document["alias"]) == phrase
        ]

        if exact_matches:
            best_index = exact_matches[0]
            scores = cosine_similarity(
                _VECTORISER.transform([phrase]),
                _MATRIX,
            )[0]
            score = float(scores[best_index])
        else:
            scores, score, best_index = _score_query(phrase)

        selected = _DOCUMENTS[best_index]

        # Exact vocabulary matches dominate everything else. Otherwise, use
        # similarity first and a small phrase-length preference only as a
        # tie-breaker. This avoids hardcoding words such as "compare".
        exact = bool(exact_matches)
        candidate = {
            "phrase": phrase,
            "phrase_index": phrase_index,
            "ticker": selected["ticker"],
            "company": selected["company"],
            "matched_name": selected["alias"],
            "score": score,
            "exact": exact,
            "scores": scores,
            "best_index": best_index,
        }

        if best_result is None:
            best_result = candidate
            continue

        if candidate["exact"] and not best_result["exact"]:
            best_result = candidate
        elif candidate["exact"] == best_result["exact"]:
            if candidate["score"] > best_result["score"] + 1e-12:
                best_result = candidate
            elif abs(candidate["score"] - best_result["score"]) <= 1e-12:
                # If scores tie, prefer the longer phrase because it carries
                # more entity information and is less likely to be a generic
                # one-word fragment.
                if len(candidate["phrase"].split()) > len(best_result["phrase"].split()):
                    best_result = candidate

    if best_result is None or best_result["score"] < threshold:
        return None

    scores = best_result["scores"]
    ranked_indices = scores.argsort()[::-1]
    best_by_ticker: dict[str, dict[str, Any]] = {}
    for index in ranked_indices:
        document = _DOCUMENTS[int(index)]
        ticker = document["ticker"]
        candidate_score = float(scores[int(index)])
        if ticker not in best_by_ticker:
            best_by_ticker[ticker] = {
                "ticker": ticker,
                "company": document["company"],
                "matched_name": document["alias"],
                "score": candidate_score,
            }
        if len(best_by_ticker) >= top_k:
            break

    return {
        "ticker": best_result["ticker"],
        "company": best_result["company"],
        "matched_name": best_result["matched_name"],
        "score": best_result["score"],
        "matched_entity": best_result["phrase"],
        "resolution_method": "tfidf_char_similarity",
        "candidates": list(best_by_ticker.values()),
    }


__all__ = [
    "DEFAULT_THRESHOLD",
    "TICKER_UNIVERSE",
    "resolve_entity",
]

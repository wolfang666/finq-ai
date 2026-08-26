"""
real_data/market_tool.py

Tool layer for the FinQ AI market-analysis agent.

Uses Yahoo Finance for dynamic ticker analysis and keeps a small in-process
cache so repeated requests are fast. Precomputed signal files are optional.

NO price prediction.
NO model training.
NO LLM calculations.

Yahoo Finance OHLC data is the runtime source of truth.
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_SIGNAL_FILE = os.path.join(
    BASE_DIR,
    "real_data",
    "market_signals.json",
)


# ---------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------

def load_market_signals(
    path: str = DEFAULT_SIGNAL_FILE,
) -> dict[str, Any]:
    """
    Load the latest market-signal report.

    Returns the complete JSON document.
    """
    if not os.path.exists(path):
        return {"results": {}}

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _results(
    path: str = DEFAULT_SIGNAL_FILE,
) -> dict[str, Any]:
    """Return the ticker-level results."""
    report = load_market_signals(path)
    return report.get("results", {})


def _get_ticker(
    ticker: str,
    path: str = DEFAULT_SIGNAL_FILE,
) -> dict[str, Any]:
    """Return one ticker's analysis."""
    ticker = ticker.upper().strip()

    results = _results(path)

    if ticker in results:
        return results[ticker]

    try:
        return _dynamic_yahoo_analysis(ticker)
    except Exception as exc:
        raise ValueError(
            f"Unable to analyse '{ticker}' from Yahoo Finance: {exc}"
        ) from exc




# ---------------------------------------------------------------------
# Dynamic Yahoo Finance fallback
# ---------------------------------------------------------------------

# Runtime cache for dynamically resolved tickers. Repeated multi-stock
# comparisons therefore reuse recent deterministic market signals.
_DYNAMIC_YAHOO_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_DYNAMIC_YAHOO_CACHE_TTL = 600.0

def _dynamic_yahoo_analysis(ticker: str) -> dict[str, Any]:
    """
    Build a deterministic market-analysis payload for any Yahoo-supported ticker.
    """
    import math
    import requests
    import numpy as np
    import pandas as pd

    symbol = ticker.upper().strip()
    import time as _time
    cached = _DYNAMIC_YAHOO_CACHE.get(symbol)
    if cached and _time.time() - cached[0] < _DYNAMIC_YAHOO_CACHE_TTL:
        return cached[1]

    end = int(_time.time())
    start = end - 370 * 24 * 60 * 60

    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    response = requests.get(
        url,
        params={
            "period1": start,
            "period2": end,
            "interval": "1d",
            "events": "history",
            "includeAdjustedClose": "true",
        },
        timeout=15,
        headers={"User-Agent": "Mozilla/5.0 FinQ-AI"},
    )
    response.raise_for_status()
    payload = response.json()
    result = (payload.get("chart") or {}).get("result") or []
    if not result:
        raise ValueError(f"No Yahoo Finance history available for {symbol}.")

    raw = result[0]
    timestamps = raw.get("timestamp") or []
    quote = ((raw.get("indicators") or {}).get("quote") or [{}])[0]
    closes = quote.get("close") or []
    opens = quote.get("open") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    volumes = quote.get("volume") or []

    rows = []
    for i, ts in enumerate(timestamps):
        close = closes[i] if i < len(closes) else None
        if close is None:
            continue
        rows.append({
            "date": pd.to_datetime(ts, unit="s", utc=True).tz_convert(None),
            "close": float(close),
            "open": float(opens[i]) if i < len(opens) and opens[i] is not None else np.nan,
            "high": float(highs[i]) if i < len(highs) and highs[i] is not None else np.nan,
            "low": float(lows[i]) if i < len(lows) and lows[i] is not None else np.nan,
            "volume": float(volumes[i]) if i < len(volumes) and volumes[i] is not None else np.nan,
        })

    df = pd.DataFrame(rows).dropna(subset=["close"])
    if len(df) < 60:
        raise ValueError(f"Insufficient Yahoo Finance history for {symbol}.")

    df = df.sort_values("date").reset_index(drop=True)
    df["ret"] = df["close"].pct_change()
    df["vol20"] = df["ret"].rolling(20).std() * math.sqrt(252)

    latest = df.iloc[-1]
    price = float(latest["close"])
    daily_return = float(latest["ret"] * 100) if pd.notna(latest["ret"]) else None

    sma20 = float(df["close"].rolling(20).mean().iloc[-1])
    sma50 = float(df["close"].rolling(50).mean().iloc[-1])
    momentum20 = float((price / float(df["close"].iloc[-21]) - 1) * 100)

    # Trend strength is deliberately bounded and deterministic.
    distance20 = (price / sma20) - 1
    distance50 = (price / sma50) - 1
    strength = float(np.clip((distance20 * 4 + distance50 * 3 + momentum20 / 100 * 2), -1, 1))

    if price > sma20 > sma50 and momentum20 > 0:
        trend_name = "strong_uptrend" if strength >= 0.35 else "uptrend"
    elif price < sma20 < sma50 and momentum20 < 0:
        trend_name = "strong_downtrend" if strength <= -0.35 else "downtrend"
    else:
        trend_name = "sideways"

    # 20-day annualised volatility and its historical percentile.
    current_vol = float(df["vol20"].iloc[-1]) if pd.notna(df["vol20"].iloc[-1]) else None
    vol_series = df["vol20"].dropna()
    vol_percentile = (
        float((vol_series <= current_vol).mean() * 100)
        if current_vol is not None and len(vol_series) else None
    )
    if current_vol is None:
        vol_regime = "unknown"
    elif current_vol < 0.20:
        vol_regime = "low"
    elif current_vol < 0.35:
        vol_regime = "moderate"
    else:
        vol_regime = "high"

    # Rolling return z-score provides a transparent anomaly signal.
    ret_mean = df["ret"].rolling(60).mean()
    ret_std = df["ret"].rolling(60).std()
    z = (df["ret"] - ret_mean) / ret_std.replace(0, np.nan)
    latest_z = float(z.iloc[-1]) if pd.notna(z.iloc[-1]) else 0.0
    is_anomaly = abs(latest_z) >= 3.0
    anomaly_score = float(min(abs(latest_z) / 3.0, 1.0))

    anomaly_rows = df.assign(z=z).dropna(subset=["z"])
    anomaly_rows = anomaly_rows.loc[anomaly_rows["z"].abs().sort_values(ascending=False).head(10).index]
    historical_anomalies = [
        {
            "date": row["date"].strftime("%Y-%m-%d"),
            "z_score": round(float(row["z"]), 3),
            "return_pct": round(float(row["ret"] * 100), 3),
        }
        for _, row in anomaly_rows.sort_values("date").iterrows()
    ]

    # Historical weekday/month effects.
    seasonal = df.dropna(subset=["ret"]).copy()
    seasonal["weekday"] = seasonal["date"].dt.day_name()
    seasonal["month"] = seasonal["date"].dt.month_name()
    weekday_means = seasonal.groupby("weekday")["ret"].mean().sort_values()
    month_means = seasonal.groupby("month")["ret"].mean().sort_values()
    strongest_weekday = (
        {"period": str(weekday_means.index[-1]), "mean_return_pct": float(weekday_means.iloc[-1] * 100)}
        if len(weekday_means) else None
    )
    strongest_month = (
        {"period": str(month_means.index[-1]), "mean_return_pct": float(month_means.iloc[-1] * 100)}
        if len(month_means) else None
    )

    flags = []
    if trend_name in {"strong_uptrend", "uptrend"}:
        flags.append("positive trend")
    elif trend_name in {"strong_downtrend", "downtrend"}:
        flags.append("negative trend")
    if is_anomaly:
        flags.append("current return anomaly")
    if current_vol is not None and current_vol >= 0.35:
        flags.append("elevated volatility")

    result_payload = {
        "ticker": symbol,
        "bars": int(len(df)),
        "date_range": [
            df["date"].iloc[0].strftime("%Y-%m-%d"),
            df["date"].iloc[-1].strftime("%Y-%m-%d"),
        ],
        "data_source": "Yahoo Finance dynamic fallback",
        "current_signal": {
            "date": latest["date"].strftime("%Y-%m-%d"),
            "return_pct": daily_return,
            "trend": {
                "trend": trend_name,
                "trend_strength": round(strength, 3),
                "bullish_votes": int(sum([
                    price > sma20,
                    price > sma50,
                    momentum20 > 0,
                ])),
                "bearish_votes": int(sum([
                    price < sma20,
                    price < sma50,
                    momentum20 < 0,
                ])),
                "price": price,
                "sma_20": sma20,
                "sma_50": sma50,
                "momentum_20_pct": momentum20,
            },
            "volatility": {
                "current_volatility_pct": current_vol * 100 if current_vol is not None else None,
                "historical_percentile": vol_percentile,
                "regime": vol_regime,
            },
            "seasonality": {
                "seasonal_deviation_flag": False,
            },
            "anomaly": {
                "is_anomaly": is_anomaly,
                "anomaly_score": anomaly_score,
            },
            "flags": flags,
        },
        "trend_analysis": {
            "trend": trend_name,
            "trend_strength": round(strength, 3),
            "bullish_votes": int(sum([price > sma20, price > sma50, momentum20 > 0])),
            "bearish_votes": int(sum([price < sma20, price < sma50, momentum20 < 0])),
            "price": price,
            "sma_20": sma20,
            "sma_50": sma50,
            "momentum_20_pct": momentum20,
        },
        "volatility_regime": {
            "current_volatility_pct": current_vol * 100 if current_vol is not None else None,
            "historical_percentile": vol_percentile,
            "regime": vol_regime,
        },
        "seasonality_analysis": {
            "overall_mean_return_pct": float(seasonal["ret"].mean() * 100),
            "overall_std_return_pct": float(seasonal["ret"].std() * 100),
            "strongest_weekday_effect": strongest_weekday,
            "strongest_month_effect": strongest_month,
            "weekday": {str(k): float(v * 100) for k, v in weekday_means.items()},
            "month": {str(k): float(v * 100) for k, v in month_means.items()},
        },
        "historical_anomalies": historical_anomalies,
    }

    _DYNAMIC_YAHOO_CACHE[symbol] = (_time.time(), result_payload)
    return result_payload

# ---------------------------------------------------------------------
# 1. Complete analysis
# ---------------------------------------------------------------------

def get_market_analysis(
    ticker: str,
    path: str = DEFAULT_SIGNAL_FILE,
) -> dict[str, Any]:
    """
    Return the complete market analysis for a ticker.

    Includes:
      - current signal
      - trend
      - seasonality
      - volatility
      - anomaly information
      - historical anomalies
    """
    result = _get_ticker(ticker, path)

    return {
        "ticker": result.get("ticker"),
        "bars": result.get("bars"),
        "date_range": result.get("date_range"),
        "current_signal": result.get("current_signal"),
        "trend_analysis": result.get("trend_analysis"),
        "seasonality_analysis": result.get("seasonality_analysis"),
        "volatility_regime": result.get("volatility_regime"),
        "historical_anomalies": result.get("historical_anomalies", []),
    }


# ---------------------------------------------------------------------
# 2. Current signal
# ---------------------------------------------------------------------

def get_current_signal(
    ticker: str,
    path: str = DEFAULT_SIGNAL_FILE,
) -> dict[str, Any]:
    """
    Return only the latest market signal.
    """
    result = _get_ticker(ticker, path)

    signal = result.get("current_signal", {})

    return {
        "ticker": ticker.upper(),
        "date": signal.get("date"),
        "return_pct": signal.get("return_pct"),
        "trend": signal.get("trend"),
        "volatility": signal.get("volatility"),
        "seasonality": signal.get("seasonality"),
        "anomaly": signal.get("anomaly"),
        "flags": signal.get("flags", []),
    }


# ---------------------------------------------------------------------
# 3. Trend
# ---------------------------------------------------------------------

def get_trend(
    ticker: str,
    path: str = DEFAULT_SIGNAL_FILE,
) -> dict[str, Any]:
    """
    Return trend analysis for a ticker.
    """
    result = _get_ticker(ticker, path)

    trend = result.get("trend_analysis", {})

    return {
        "ticker": ticker.upper(),
        "trend": trend.get("trend"),
        "trend_strength": trend.get("trend_strength"),
        "bullish_votes": trend.get("bullish_votes"),
        "bearish_votes": trend.get("bearish_votes"),
        "price": trend.get("price"),
        "sma_20": trend.get("sma_20"),
        "sma_50": trend.get("sma_50"),
        "ema_20": trend.get("ema_20"),
        "momentum_20_pct": trend.get("momentum_20_pct"),
        "trend_slope_20": trend.get("trend_slope_20"),
    }


# ---------------------------------------------------------------------
# 4. Volatility
# ---------------------------------------------------------------------

def get_volatility(
    ticker: str,
    path: str = DEFAULT_SIGNAL_FILE,
) -> dict[str, Any]:
    """
    Return the current volatility regime.
    """
    result = _get_ticker(ticker, path)

    volatility = result.get("volatility_regime", {})

    return {
        "ticker": ticker.upper(),
        "current_volatility_pct": volatility.get(
            "current_volatility_pct"
        ),
        "historical_percentile": volatility.get(
            "historical_percentile"
        ),
        "regime": volatility.get("regime"),
    }


# ---------------------------------------------------------------------
# 5. Seasonality
# ---------------------------------------------------------------------

def get_seasonality(
    ticker: str,
    path: str = DEFAULT_SIGNAL_FILE,
) -> dict[str, Any]:
    """
    Return historical weekday/month seasonality.
    """
    result = _get_ticker(ticker, path)

    seasonality = result.get("seasonality_analysis", {})

    return {
        "ticker": ticker.upper(),
        "overall_mean_return_pct": seasonality.get(
            "overall_mean_return_pct"
        ),
        "overall_std_return_pct": seasonality.get(
            "overall_std_return_pct"
        ),
        "strongest_weekday_effect": seasonality.get(
            "strongest_weekday_effect"
        ),
        "strongest_month_effect": seasonality.get(
            "strongest_month_effect"
        ),
        "weekday": seasonality.get("weekday", {}),
        "month": seasonality.get("month", {}),
    }


# ---------------------------------------------------------------------
# 6. Anomaly information
# ---------------------------------------------------------------------

def get_anomalies(
    ticker: str,
    path: str = DEFAULT_SIGNAL_FILE,
    limit: int = 10,
) -> dict[str, Any]:
    """
    Return historical anomalies and current anomaly status.
    """
    result = _get_ticker(ticker, path)

    current = result.get("current_signal", {}).get(
        "anomaly",
        {},
    )

    historical = result.get(
        "historical_anomalies",
        [],
    )

    return {
        "ticker": ticker.upper(),
        "current": {
            "is_anomaly": current.get("is_anomaly"),
            "anomaly_score": current.get("anomaly_score"),
        },
        "historical_anomalies": historical[:limit],
    }


# ---------------------------------------------------------------------
# 7. Current flags
# ---------------------------------------------------------------------

def get_flags(
    ticker: str,
    path: str = DEFAULT_SIGNAL_FILE,
) -> dict[str, Any]:
    """
    Return the current flags generated by the signal engine.
    """
    result = _get_ticker(ticker, path)

    signal = result.get("current_signal", {})

    return {
        "ticker": ticker.upper(),
        "date": signal.get("date"),
        "flags": signal.get("flags", []),
    }


# ---------------------------------------------------------------------
# 8. Compare multiple stocks
# ---------------------------------------------------------------------

def compare_tickers(
    tickers: list[str],
    path: str = DEFAULT_SIGNAL_FILE,
) -> dict[str, Any]:
    """
    Compare the current market state of multiple tickers.

    This does not predict anything. It simply places the existing
    deterministic signals side-by-side.
    """
    comparison = []

    for ticker in tickers:
        result = _get_ticker(ticker, path)
        signal = result.get("current_signal", {})
        trend = signal.get("trend", {})
        volatility = signal.get("volatility", {})
        anomaly = signal.get("anomaly", {})

        comparison.append(
            {
                "ticker": ticker.upper(),
                "date": signal.get("date"),
                "return_pct": signal.get("return_pct"),
                "trend": trend.get("trend"),
                "trend_strength": trend.get(
                    "trend_strength"
                ),
                "momentum_20_pct": trend.get(
                    "momentum_20_pct"
                ),
                "volatility_regime": volatility.get(
                    "regime"
                ),
                "volatility_percentile": volatility.get(
                    "historical_percentile"
                ),
                "is_anomaly": anomaly.get(
                    "is_anomaly"
                ),
                "anomaly_score": anomaly.get(
                    "anomaly_score"
                ),
                "flags": signal.get("flags", []),
            }
        )

    return {
        "tickers": [t.upper() for t in tickers],
        "comparison": comparison,
    }


# ---------------------------------------------------------------------
# 9. Scan the whole market universe
# ---------------------------------------------------------------------

def scan_market(
    path: str = DEFAULT_SIGNAL_FILE,
) -> dict[str, Any]:
    """
    Scan all available tickers and summarize their current state.
    """
    results = _results(path)

    summary = []

    for ticker, result in results.items():
        signal = result.get("current_signal", {})

        trend = signal.get("trend", {})
        volatility = signal.get("volatility", {})
        anomaly = signal.get("anomaly", {})

        summary.append(
            {
                "ticker": ticker,
                "trend": trend.get("trend"),
                "trend_strength": trend.get(
                    "trend_strength"
                ),
                "momentum_20_pct": trend.get(
                    "momentum_20_pct"
                ),
                "volatility_regime": volatility.get(
                    "regime"
                ),
                "volatility_percentile": volatility.get(
                    "historical_percentile"
                ),
                "is_anomaly": anomaly.get(
                    "is_anomaly"
                ),
                "anomaly_score": anomaly.get(
                    "anomaly_score"
                ),
                "flags": signal.get("flags", []),
            }
        )

    return {
        "market_size": len(summary),
        "tickers": sorted(results.keys()),
        "summary": summary,
    }


# ---------------------------------------------------------------------
# 10. Find stocks with a particular condition
# ---------------------------------------------------------------------

def find_by_condition(
    condition: str,
    path: str = DEFAULT_SIGNAL_FILE,
) -> dict[str, Any]:
    """
    Find tickers matching a simple market condition.

    Supported conditions:

      - upward_trend
      - downward_trend
      - high_volatility
      - low_volatility
      - normal_volatility
      - anomaly
      - unusual_volume
    """
    valid_conditions = {
        "upward_trend",
        "downward_trend",
        "high_volatility",
        "low_volatility",
        "normal_volatility",
        "anomaly",
        "unusual_volume",
    }

    condition = condition.lower().strip()

    if condition not in valid_conditions:
        raise ValueError(
            f"Unsupported condition '{condition}'. "
            f"Choose from: {', '.join(sorted(valid_conditions))}"
        )

    results = _results(path)
    matches = []

    for ticker, result in results.items():
        signal = result.get("current_signal", {})
        flags = signal.get("flags", [])

        matched = False

        if condition in {
            "upward_trend",
            "downward_trend",
            "high_volatility",
            "low_volatility",
            "unusual_volume",
        }:
            matched = condition in flags

        elif condition == "anomaly":
            matched = bool(
                signal.get("anomaly", {}).get(
                    "is_anomaly",
                    False,
                )
            )

        elif condition in {
            "normal_volatility",
        }:
            matched = (
                signal.get("volatility", {}).get(
                    "regime"
                )
                == "normal"
            )

        if matched:
            matches.append(
                {
                    "ticker": ticker,
                    "flags": flags,
                    "current_signal": signal,
                }
            )

    return {
        "condition": condition,
        "count": len(matches),
        "matches": matches,
    }


# ---------------------------------------------------------------------
# 11. Human-readable market brief
# ---------------------------------------------------------------------

def market_brief(
    ticker: str,
    path: str = DEFAULT_SIGNAL_FILE,
) -> str:
    """
    Produce a deterministic concise market brief.

    The LLM can use this as evidence instead of independently
    interpreting the raw JSON.
    """
    result = _get_ticker(ticker, path)

    signal = result.get("current_signal", {})
    trend = signal.get("trend", {})
    volatility = signal.get("volatility", {})
    seasonality = signal.get("seasonality", {})
    anomaly = signal.get("anomaly", {})

    flags = signal.get("flags", [])

    flag_text = ", ".join(flags) if flags else "none"

    return (
        f"{ticker.upper()} market brief ({signal.get('date')}):\n"
        f"- Return: {signal.get('return_pct')}%\n"
        f"- Trend: {trend.get('trend')} "
        f"(strength={trend.get('trend_strength')}, "
        f"bullish={trend.get('bullish_votes')}, "
        f"bearish={trend.get('bearish_votes')})\n"
        f"- 20-day momentum: "
        f"{trend.get('momentum_20_pct')}%\n"
        f"- Volatility: {volatility.get('regime')} "
        f"({volatility.get('current_volatility_pct')}%, "
        f"historical percentile="
        f"{volatility.get('historical_percentile')})\n"
        f"- Seasonality deviation flag: "
        f"{seasonality.get('seasonal_deviation_flag')}\n"
        f"- Day: {seasonality.get('day_of_week')}\n"
        f"- Month: {seasonality.get('month')}\n"
        f"- Current anomaly: "
        f"{anomaly.get('is_anomaly')} "
        f"(score={anomaly.get('anomaly_score')})\n"
        f"- Flags: {flag_text}"
    )


# ---------------------------------------------------------------------
# Local test / CLI
# ---------------------------------------------------------------------

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="FinQ AI market-analysis tool"
    )

    parser.add_argument(
        "--ticker",
        default="NVDA",
        help="Ticker to inspect",
    )

    parser.add_argument(
        "--mode",
        choices=[
            "analysis",
            "signal",
            "trend",
            "volatility",
            "seasonality",
            "anomalies",
            "flags",
            "brief",
        ],
        default="analysis",
    )

    parser.add_argument(
        "--condition",
        help="Condition for --mode condition",
    )

    parser.add_argument(
        "--signals",
        default=DEFAULT_SIGNAL_FILE,
        help="Path to market_signals.json",
    )

    args = parser.parse_args()

    if args.mode == "analysis":
        output = get_market_analysis(
            args.ticker,
            args.signals,
        )

    elif args.mode == "signal":
        output = get_current_signal(
            args.ticker,
            args.signals,
        )

    elif args.mode == "trend":
        output = get_trend(
            args.ticker,
            args.signals,
        )

    elif args.mode == "volatility":
        output = get_volatility(
            args.ticker,
            args.signals,
        )

    elif args.mode == "seasonality":
        output = get_seasonality(
            args.ticker,
            args.signals,
        )

    elif args.mode == "anomalies":
        output = get_anomalies(
            args.ticker,
            args.signals,
        )

    elif args.mode == "flags":
        output = get_flags(
            args.ticker,
            args.signals,
        )

    elif args.mode == "brief":
        print(
            market_brief(
                args.ticker,
                args.signals,
            )
        )
        return

    else:
        raise ValueError("Unsupported mode")

    print(
        json.dumps(
            output,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional


import numpy as np
import pandas as pd


TRADING_DAYS = 252


@dataclass
class StockRiskMetrics:
    ticker: str
    start_date: str
    end_date: str
    observations: int
    cumulative_return: Optional[float]
    annualized_return: Optional[float]
    annualized_volatility: Optional[float]
    sharpe_ratio: Optional[float]
    max_drawdown: Optional[float]
    momentum_30d: Optional[float]


def _clean_tickers(tickers: List[str]) -> List[str]:
    out, seen = [], set()

    for t in tickers:
        if isinstance(t, str):
            t = t.strip().upper()

            if t and t not in seen:
                seen.add(t)
                out.append(t)

    return out


def _safe(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def download_prices(
    tickers: List[str],
    period: str = "3y",
) -> pd.DataFrame:
    """
    Return historical close prices from the persistent market-data store.

    The market-data service checks PostgreSQL first and asks Yahoo Finance
    only for missing historical ranges or a small recent refresh window.
    Downstream portfolio calculations continue to receive the same DataFrame
    contract as before.
    """
    from ai_core.market_data import get_market_data_service

    return get_market_data_service().get_history(
        tickers=tickers,
        period=period,
    )


def _annualized_return(r):
    r = r.dropna()

    if len(r) < 2:
        return None

    total = (1 + r).prod()

    years = len(r) / TRADING_DAYS

    if total <= 0 or years <= 0:
        return None

    return _safe(
        total ** (1 / years) - 1
    )


def _max_drawdown(series):
    series = series.dropna()

    if series.empty:
        return None

    return _safe(
        (series / series.cummax() - 1).min()
    )


def _sharpe(
    r,
    risk_free_rate=0.0,
):
    r = r.dropna()

    if len(r) < 2:
        return None

    daily_rf = (
        (1 + risk_free_rate)
        ** (1 / TRADING_DAYS)
        - 1
    )

    excess = r - daily_rf

    vol = excess.std(ddof=1)

    if vol == 0 or not np.isfinite(vol):
        return None

    return _safe(
        np.sqrt(TRADING_DAYS)
        * excess.mean()
        / vol
    )


def calculate_metrics(
    prices,
    risk_free_rate=0.0,
) -> Dict[str, StockRiskMetrics]:

    returns = prices.pct_change(
        fill_method=None
    )

    result = {}

    for ticker in prices.columns:
        p = prices[ticker].dropna()

        r = returns[ticker].dropna()

        if len(r) < 2:
            continue

        momentum = (
            p.iloc[-1] / p.iloc[-31] - 1
            if len(p) > 30
            else None
        )

        result[ticker] = StockRiskMetrics(
            ticker=ticker,
            start_date=(
                p.index[0]
                .date()
                .isoformat()
            ),
            end_date=(
                p.index[-1]
                .date()
                .isoformat()
            ),
            observations=len(p),
            cumulative_return=_safe(
                p.iloc[-1] / p.iloc[0] - 1
            ),
            annualized_return=_annualized_return(r),
            annualized_volatility=_safe(
                r.std(ddof=1)
                * np.sqrt(TRADING_DAYS)
            ),
            sharpe_ratio=_sharpe(
                r,
                risk_free_rate,
            ),
            max_drawdown=_max_drawdown(p),
            momentum_30d=_safe(momentum),
        )

    return result


def portfolio_metrics(
    prices,
    weights=None,
    risk_free_rate=0.0,
):
    tickers = list(prices.columns)

    if weights is None:
        weights = {
            t: 1 / len(tickers)
            for t in tickers
        }

    total = sum(
        float(weights.get(t, 0))
        for t in tickers
    )

    if total <= 0:
        raise ValueError(
            "Portfolio weights must sum to a positive value."
        )

    w = np.array(
        [
            float(weights.get(t, 0)) / total
            for t in tickers
        ],
        dtype=float,
    )

    returns = (
        prices
        .pct_change(fill_method=None)
        .dropna(how="all")
        .fillna(0)
    )

    portfolio_returns = (
        returns[tickers].dot(w)
    )

    equity = (
        1 + portfolio_returns
    ).cumprod()

    return {
        "weights": {
            t: float(x)
            for t, x in zip(tickers, w)
        },
        "cumulative_return": _safe(
            (1 + portfolio_returns).prod() - 1
        ),
        "annualized_return": _annualized_return(
            portfolio_returns
        ),
        "annualized_volatility": _safe(
            portfolio_returns.std(ddof=1)
            * np.sqrt(TRADING_DAYS)
        ),
        "sharpe_ratio": _sharpe(
            portfolio_returns,
            risk_free_rate,
        ),
        "max_drawdown": _max_drawdown(
            equity
        ),
        "observations": len(
            portfolio_returns
        ),
    }


def diversification_insights(
    prices,
    metrics,
):
    corr = (
        prices
        .pct_change(fill_method=None)
        .corr()
    )

    pairs = []

    cols = list(corr.columns)

    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            v = corr.loc[a, b]

            if pd.notna(v):
                pairs.append(
                    (
                        a,
                        b,
                        float(v),
                    )
                )

    avg_abs_corr = (
        float(
            np.mean(
                [
                    abs(x[2])
                    for x in pairs
                ]
            )
        )
        if pairs
        else None
    )

    if avg_abs_corr is None:
        level = "unknown"

    elif avg_abs_corr < 0.40:
        level = "higher"

    elif avg_abs_corr < 0.70:
        level = "moderate"

    else:
        level = "lower"

    valid = list(
        metrics.values()
    )

    def best(
        attr,
        reverse=True,
    ):
        vals = [
            x
            for x in valid
            if getattr(x, attr) is not None
        ]

        if not vals:
            return None

        return getattr(
            (
                max(
                    vals,
                    key=lambda x:
                    getattr(x, attr),
                )
                if reverse
                else
                min(
                    vals,
                    key=lambda x:
                    getattr(x, attr),
                )
            ),
            "ticker",
        )

    return {
        "diversification_level": level,

        "average_absolute_correlation": _safe(
            avg_abs_corr
        ),

        "highest_correlation_pair": (
            max(
                pairs,
                key=lambda x: x[2],
            )
            if pairs
            else None
        ),

        "lowest_correlation_pair": (
            min(
                pairs,
                key=lambda x: x[2],
            )
            if pairs
            else None
        ),

        "highest_historical_return": best(
            "annualized_return"
        ),

        "lowest_historical_volatility": best(
            "annualized_volatility",
            reverse=False,
        ),

        "best_historical_sharpe": best(
            "sharpe_ratio"
        ),

        "largest_historical_drawdown": best(
            "max_drawdown",
            reverse=False,
        ),
    }


def analyze_watchlist(
    tickers: List[str],
    period: str = "3y",
    capital: Optional[float] = None,
):
    tickers = _clean_tickers(
        tickers
    )

    prices = download_prices(
        tickers,
        period,
    )

    metrics = calculate_metrics(
        prices
    )

    if len(metrics) < 2:
        raise ValueError(
            "Not enough usable ticker histories."
        )

    equal_weights = {
        t: 1 / len(metrics)
        for t in metrics
    }

    portfolio = portfolio_metrics(
        prices[list(metrics)],
        equal_weights,
    )

    result = {
        "data_source": (
            "Yahoo Finance chart API"
        ),
        "period": period,
        "tickers": list(metrics),
        "capital": capital,

        "metrics": {
            t: asdict(m)
            for t, m in metrics.items()
        },

        "correlation_matrix": (
            prices[list(metrics)]
            .pct_change(
                fill_method=None
            )
            .corr()
            .round(4)
            .to_dict()
        ),

        "equal_weight_portfolio": portfolio,

        "diversification": (
            diversification_insights(
                prices[list(metrics)],
                metrics,
            )
        ),

        "disclaimer": (
            "Historical portfolio analysis only. "
            "This does not provide personalized investment "
            "advice or future-return predictions."
        ),
    }

    if capital is not None:
        result["equal_weight_amounts"] = {
            t: float(
                capital / len(metrics)
            )
            for t in metrics
        }

    return result


if __name__ == "__main__":
    import json

    print(
        json.dumps(
            analyze_watchlist(
                [
                    "NVDA",
                    "AMD",
                    "MSFT",
                    "GOOGL",
                ],
                period="3y",
                capital=100000,
            ),
            indent=2,
            default=str,
        )
    )
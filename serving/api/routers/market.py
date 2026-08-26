"""Market data endpoints used by the React dashboard."""

from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/market", tags=["market"])


@router.get("/history/{ticker}")
def market_history(ticker: str, period: str = "3mo"):
    """Return a small Yahoo Finance price series for dashboard charts."""
    try:
        import yfinance as yf

        symbol = ticker.strip().upper()
        if not symbol:
            raise ValueError("Ticker is required.")

        allowed_periods = {"1mo", "3mo", "6mo", "1y"}
        if period not in allowed_periods:
            period = "3mo"

        history = yf.Ticker(symbol).history(
            period=period,
            interval="1d",
            auto_adjust=True,
        )

        points = []
        if history is not None and not history.empty and "Close" in history:
            for timestamp, row in history.dropna(subset=["Close"]).tail(260).iterrows():
                point = {
                    "date": timestamp.strftime("%Y-%m-%d"),
                    "close": round(float(row["Close"]), 4),
                }
                for column, key in (("Open", "open"), ("High", "high"), ("Low", "low"), ("Volume", "volume")):
                    if column in row and row[column] is not None:
                        try:
                            point[key] = round(float(row[column]), 4) if key != "volume" else int(row[column])
                        except (TypeError, ValueError):
                            pass
                points.append(point)

        # Fallback to Yahoo's chart endpoint. This is intentionally kept
        # deterministic and avoids making the React chart depend exclusively
        # on yfinance's wrapper behavior.
        if len(points) < 2:
            import time
            import requests

            seconds = {"1mo": 31, "3mo": 93, "6mo": 186, "1y": 370}.get(period, 93) * 86400
            now = int(time.time())
            response = requests.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
                params={
                    "period1": now - seconds,
                    "period2": now,
                    "interval": "1d",
                    "events": "history",
                    "includeAdjustedClose": "true",
                },
                timeout=15,
                headers={"User-Agent": "Mozilla/5.0 FinQ-AI"},
            )
            response.raise_for_status()
            payload = response.json()
            result = ((payload.get("chart") or {}).get("result") or [])
            if not result:
                raise ValueError(f"No price history available for {symbol}.")

            raw = result[0]
            timestamps = raw.get("timestamp") or []
            quote = ((raw.get("indicators") or {}).get("quote") or [{}])[0]
            closes = quote.get("close") or []
            opens = quote.get("open") or []
            highs = quote.get("high") or []
            lows = quote.get("low") or []
            volumes = quote.get("volume") or []

            for i, timestamp in enumerate(timestamps):
                close = closes[i] if i < len(closes) else None
                if close is None:
                    continue
                point = {
                    "date": datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m-%d"),
                    "close": round(float(close), 4),
                }
                for values, key in ((opens, "open"), (highs, "high"), (lows, "low"), (volumes, "volume")):
                    value = values[i] if i < len(values) else None
                    if value is not None:
                        point[key] = round(float(value), 4) if key != "volume" else int(value)
                points.append(point)

            points = points[-260:]

        if len(points) < 2:
            raise ValueError(f"Insufficient price history for {symbol}.")

        return {
            "ticker": symbol,
            "source": "Yahoo Finance via yfinance",
            "points": points,
        }

    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

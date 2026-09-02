from __future__ import annotations

import time
from datetime import date, datetime, timezone
from typing import Optional

import pandas as pd
import requests


YAHOO_HOSTS = (
    "query1.finance.yahoo.com",
    "query2.finance.yahoo.com",
)

PERIOD_DAYS = {
    "6mo": 184,
    "1y": 366,
    "2y": 731,
    "3y": 1096,
}


class YahooChartClient:
    """Controlled Yahoo Finance Chart API client.

    Uses fresh HTTP requests rather than a persistent session. Historical
    data is intended to be persisted by the PostgreSQL market-data layer,
    so Yahoo is only an ingestion source.
    """

    def __init__(
        self,
        min_request_delay: float = 1.0,
        timeout: float = 20.0,
    ):
        self.min_request_delay = max(0.0, float(min_request_delay))
        self.timeout = float(timeout)
        self._last_request = 0.0

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request

        if elapsed < self.min_request_delay:
            time.sleep(self.min_request_delay - elapsed)

    @staticmethod
    def _unix_start(value: date) -> int:
        return int(
            datetime(
                value.year,
                value.month,
                value.day,
                tzinfo=timezone.utc,
            ).timestamp()
        )

    @staticmethod
    def _unix_end(value: date) -> int:
        return int(
            datetime(
                value.year,
                value.month,
                value.day,
                tzinfo=timezone.utc,
            ).timestamp()
        ) + 86400

    def fetch(
        self,
        ticker: str,
        start_date: date,
        end_date: date,
    ) -> Optional[pd.DataFrame]:

        ticker = ticker.strip().upper()

        if not ticker:
            return None

        if start_date > end_date:
            raise ValueError(
                f"Invalid date range: {start_date} > {end_date}"
            )

        period1 = self._unix_start(start_date)
        period2 = self._unix_end(end_date)

        headers = {
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/json,text/plain,*/*",
            "Accept-Language": "en-US,en;q=0.9",
        }

        for host_index, host in enumerate(YAHOO_HOSTS):

            url = (
                f"https://{host}/v8/finance/chart/{ticker}"
                f"?period1={period1}"
                f"&period2={period2}"
                "&interval=1d"
                "&events=history"
                "&includeAdjustedClose=true"
            )

            try:
                self._throttle()

                print(
                    f"Yahoo historical request: "
                    f"{host} / {ticker} / "
                    f"{start_date} -> {end_date}"
                )

                response = requests.get(
                    url,
                    timeout=self.timeout,
                    headers=headers,
                )

                self._last_request = time.monotonic()

                print(
                    f"Yahoo response: "
                    f"{response.status_code} "
                    f"({len(response.content)} bytes)"
                )

                if response.status_code == 200:

                    try:
                        payload = response.json()
                    except ValueError as exc:
                        print(
                            f"Yahoo returned invalid JSON for "
                            f"{ticker}: {exc}"
                        )
                        continue

                    frame = self._parse(
                        payload,
                        ticker,
                    )

                    if frame is not None and not frame.empty:
                        return frame

                    print(
                        f"Yahoo returned no usable rows for {ticker}."
                    )
                    continue

                if response.status_code == 429:
                    print(
                        f"Yahoo rate limited {ticker} on {host}."
                    )

                    # Do not immediately hammer the same endpoint.
                    if host_index < len(YAHOO_HOSTS) - 1:
                        time.sleep(2.0)

                    continue

                print(
                    f"Yahoo HTTP {response.status_code} "
                    f"for {ticker}."
                )

            except requests.RequestException as exc:
                print(
                    f"Yahoo request failed for {ticker}: {exc}"
                )

            if host_index < len(YAHOO_HOSTS) - 1:
                time.sleep(1.0)

        return None

    @staticmethod
    def _parse(
        payload: dict,
        ticker: str,
    ) -> Optional[pd.DataFrame]:

        if not isinstance(payload, dict):
            return None

        chart = payload.get("chart")

        if not isinstance(chart, dict):
            return None

        if chart.get("error"):
            return None

        results = chart.get("result")

        if not isinstance(results, list) or not results:
            return None

        result = results[0]

        if not isinstance(result, dict):
            return None

        timestamps = result.get("timestamp")

        if not isinstance(timestamps, list) or not timestamps:
            return None

        indicators = result.get("indicators")

        if not isinstance(indicators, dict):
            return None

        quotes = indicators.get("quote")

        if not isinstance(quotes, list) or not quotes:
            return None

        quote = quotes[0]

        if not isinstance(quote, dict):
            return None

        def aligned(name: str):
            values = quote.get(name)

            if not isinstance(values, list):
                return [None] * len(timestamps)

            values = list(values)

            if len(values) < len(timestamps):
                values.extend(
                    [None] * (
                        len(timestamps) - len(values)
                    )
                )

            return values[:len(timestamps)]

        opens = aligned("open")
        highs = aligned("high")
        lows = aligned("low")
        closes = aligned("close")
        volumes = aligned("volume")

        adj_closes = [None] * len(timestamps)

        adjusted = indicators.get("adjclose")

        if isinstance(adjusted, list) and adjusted:
            adjusted_data = adjusted[0]

            if isinstance(adjusted_data, dict):
                values = adjusted_data.get("adjclose")

                if isinstance(values, list):
                    adj_closes = list(values)

                    if len(adj_closes) < len(timestamps):
                        adj_closes.extend(
                            [None] * (
                                len(timestamps)
                                - len(adj_closes)
                            )
                        )

                    adj_closes = adj_closes[:len(timestamps)]

        trade_dates = pd.to_datetime(
            timestamps,
            unit="s",
            utc=True,
            errors="coerce",
        ).tz_convert(None).date

        frame = pd.DataFrame(
            {
                "trade_date": trade_dates,
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "adj_close": adj_closes,
                "volume": volumes,
            }
        )

        frame["ticker"] = ticker

        for column in (
            "open",
            "high",
            "low",
            "close",
            "adj_close",
        ):
            frame[column] = pd.to_numeric(
                frame[column],
                errors="coerce",
            )

        frame["volume"] = pd.to_numeric(
            frame["volume"],
            errors="coerce",
        ).astype("Int64")

        frame = frame.dropna(
            subset=["trade_date", "close"]
        )

        frame = frame.drop_duplicates(
            subset=["ticker", "trade_date"],
            keep="last",
        )

        frame = frame.sort_values(
            "trade_date"
        ).reset_index(drop=True)

        if frame.empty:
            return None

        return frame
from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone
from typing import Iterable, Optional

import pandas as pd

from .repository import MarketDataRepository
from .yahoo_client import PERIOD_DAYS, YahooChartClient


class MarketDataService:
    """Coordinates cache-first historical market data and Yahoo ingestion.

    Request flow:

        PostgreSQL cache
              |
        ┌─────┴─────┐
        │           │
      HIT         MISS / STALE
        │           │
        │           ▼
        │         Yahoo
        │           │
        │           ▼
        │       PostgreSQL
        │           │
        └─────┬─────┘
              ▼
          return data

    The normal API request is cache-first.

    Yahoo is contacted only when:

    1. The requested historical range is missing, OR
    2. The database's latest calendar date is older than today.

    When the cache is stale, only the missing right-edge range is fetched:

        last_db_date + 1 -> today

    The full historical period is never downloaded again just because a
    new calendar date has arrived.
    """

    def __init__(
        self,
        repository: Optional[MarketDataRepository] = None,
        yahoo_client: Optional[YahooChartClient] = None,
    ):
        self.repository = (
            repository
            or MarketDataRepository()
        )

        self.yahoo = (
            yahoo_client
            or YahooChartClient(
                min_request_delay=float(
                    os.getenv(
                        "MARKET_DATA_REQUEST_DELAY",
                        "0.75",
                    )
                )
            )
        )

        self.refresh_days = int(
            os.getenv(
                "MARKET_DATA_REFRESH_DAYS",
                "7",
            )
        )

        self.repository.ensure_schema()

    # ------------------------------------------------------------------
    # Period helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _start_for_period(
        period: str,
    ) -> date:
        if period not in PERIOD_DAYS:
            raise ValueError(
                f"Unsupported period '{period}'. "
                f"Expected one of: "
                f"{', '.join(sorted(PERIOD_DAYS))}"
            )

        return (
            date.today()
            - timedelta(
                days=PERIOD_DAYS[period]
            )
        )

    @staticmethod
    def _latest_expected_date() -> date:
        """
        Calendar upper bound.

        Today does not have to be a trading day. If today is a weekend,
        exchange holiday, or the daily Yahoo bar is not yet available,
        Yahoo simply returns no new rows and the existing cache remains valid.
        """

        return date.today()

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _historical_cache_covers(
        first: Optional[date],
        last: Optional[date],
        required_start: date,
    ) -> bool:
        """
        Check whether the database contains the requested historical
        starting point.

        The right edge is deliberately handled separately because the
        current date can advance while the market's latest trading date
        remains unchanged.
        """

        if first is None or last is None:
            return False

        return first <= required_start

    # ------------------------------------------------------------------
    # Yahoo -> PostgreSQL
    # ------------------------------------------------------------------

    def _fetch_and_store(
        self,
        ticker: str,
        start_date: date,
        end_date: date,
    ) -> int:
        """
        Fetch one range from Yahoo and UPSERT it into PostgreSQL.

        Returns the number of rows sent to the repository.
        """

        if start_date > end_date:
            return 0

        print(
            f"Yahoo fetch: {ticker} "
            f"{start_date} -> {end_date}"
        )

        self.repository.mark_attempt(
            ticker
        )

        frame = self.yahoo.fetch(
            ticker,
            start_date,
            end_date,
        )

        if frame is None or frame.empty:

            self.repository.mark_attempt(
                ticker,
                "Yahoo Chart API returned no usable data.",
            )

            print(
                f"Yahoo returned no usable rows: "
                f"{ticker}"
            )

            return 0

        fetched_at = datetime.now(
            timezone.utc
        )

        rows: list[dict] = []

        for row in frame.to_dict(
            "records"
        ):

            volume = row.get(
                "volume"
            )

            if pd.notna(volume):

                try:
                    volume_value = int(
                        volume
                    )
                except (
                    TypeError,
                    ValueError,
                ):
                    volume_value = None

            else:
                volume_value = None

            rows.append(
                {
                    "ticker": ticker,

                    "trade_date": row[
                        "trade_date"
                    ],

                    "open": self._float_or_none(
                        row.get("open")
                    ),

                    "high": self._float_or_none(
                        row.get("high")
                    ),

                    "low": self._float_or_none(
                        row.get("low")
                    ),

                    "close": self._float_or_none(
                        row.get("close")
                    ),

                    "adj_close": self._float_or_none(
                        row.get("adj_close")
                    ),

                    "volume": volume_value,

                    "source": "yahoo_chart",

                    "fetched_at": fetched_at,
                }
            )

        if not rows:

            self.repository.mark_attempt(
                ticker,
                "Yahoo Chart API returned no usable rows.",
            )

            return 0

        written = (
            self.repository.upsert_rows(
                rows
            )
        )

        self.repository.mark_success(
            ticker
        )

        print(
            f"PostgreSQL upsert: "
            f"{ticker} -> {written} rows"
        )

        return written

    # ------------------------------------------------------------------
    # Incremental current-date update
    # ------------------------------------------------------------------

    def _update_to_today(
        self,
        ticker: str,
        last_date: date,
        today: date,
    ) -> int:
        """
        Fetch only data after the latest cached calendar date.

        Example:

            DB:
                last_date = 2026-08-31

            today:
                2026-09-01

            Yahoo request:
                2026-09-01 -> 2026-09-01

        If today is a weekend/holiday and Yahoo has no row, zero rows are
        written and the existing cache remains valid.
        """

        if last_date >= today:
            print(
                f"Market data current: "
                f"{ticker} -> {last_date}"
            )
            return 0

        incremental_start = (
            last_date
            + timedelta(days=1)
        )

        print(
            f"Market data stale: "
            f"{ticker} "
            f"{last_date} -> {today}"
        )

        return self._fetch_and_store(
            ticker,
            incremental_start,
            today,
        )

    # ------------------------------------------------------------------
    # Public history API
    # ------------------------------------------------------------------

    def get_history(
        self,
        tickers: Iterable[str],
        period: str = "3y",
    ) -> pd.DataFrame:
        """
        Return historical prices using cache-first + user-triggered
        incremental update behavior.

        Behavior:

        A) Complete and current cache:

            PostgreSQL
                ↓
            no Yahoo request
                ↓
            return

        B) Cache has requested history but is behind today's date:

            PostgreSQL
                ↓
            Yahoo: last_date + 1 -> today
                ↓
            UPSERT
                ↓
            PostgreSQL
                ↓
            return

        C) Cache is missing older requested history:

            PostgreSQL
                ↓
            Yahoo: missing historical range
                ↓
            UPSERT
                ↓
            optional right-edge update
                ↓
            return

        D) No cache:

            Yahoo: requested period
                ↓
            PostgreSQL
                ↓
            return
        """

        # --------------------------------------------------------------
        # Normalize tickers
        # --------------------------------------------------------------

        symbols: list[str] = []
        seen: set[str] = set()

        for ticker in tickers:

            if not isinstance(
                ticker,
                str,
            ):
                continue

            symbol = (
                ticker
                .strip()
                .upper()
            )

            if (
                symbol
                and symbol not in seen
            ):

                seen.add(
                    symbol
                )

                symbols.append(
                    symbol
                )

        if len(symbols) < 2:
            raise ValueError(
                "At least two tickers are required."
            )

        # --------------------------------------------------------------
        # Requested range
        # --------------------------------------------------------------

        required_start = (
            self._start_for_period(
                period
            )
        )

        today = (
            self._latest_expected_date()
        )

        # --------------------------------------------------------------
        # Process every ticker
        # --------------------------------------------------------------

        for ticker in symbols:

            first, last = (
                self.repository.get_bounds(
                    ticker
                )
            )

            # ==========================================================
            # CASE 1: No cached data
            # ==========================================================

            if (
                first is None
                or last is None
            ):

                print(
                    f"Market data cache MISS: "
                    f"{ticker}"
                )

                self._fetch_and_store(
                    ticker,
                    required_start,
                    today,
                )

                continue

            # ==========================================================
            # CASE 2: Historical range is missing
            # ==========================================================

            if first > required_start:

                print(
                    f"Historical cache incomplete: "
                    f"{ticker}"
                )

                left_start = (
                    required_start
                )

                left_end = (
                    first
                    - timedelta(days=1)
                )

                print(
                    f"Fetching missing history: "
                    f"{ticker} "
                    f"{left_start} -> "
                    f"{left_end}"
                )

                self._fetch_and_store(
                    ticker,
                    left_start,
                    left_end,
                )

                # Re-read bounds because the database has changed.
                first, last = (
                    self.repository.get_bounds(
                        ticker
                    )
                )

            # ==========================================================
            # CASE 3: Incremental current-date update
            #
            # THIS is the important new behavior.
            #
            # If DB ends at yesterday and today is a new calendar date,
            # fetch ONLY the new range.
            # ==========================================================

            if (
                last is not None
                and last < today
            ):

                self._update_to_today(
                    ticker,
                    last,
                    today,
                )

                # Re-read after Yahoo ingestion.
                first, last = (
                    self.repository.get_bounds(
                        ticker
                    )
                )

            else:

                print(
                    f"Market data cache HIT: "
                    f"{ticker} "
                    f"{first} -> {last}"
                )

        # --------------------------------------------------------------
        # Read analysis data ONLY from PostgreSQL
        # --------------------------------------------------------------

        prices = (
            self.repository.get_prices(
                symbols,
                required_start,
                today,
            )
        )

        if prices.empty:

            raise ValueError(
                "No historical market data is available in PostgreSQL, "
                "and Yahoo Finance did not return usable data."
            )

        # --------------------------------------------------------------
        # Keep only tickers with usable data
        # --------------------------------------------------------------

        available = [
            ticker
            for ticker in symbols
            if ticker in prices.columns
        ]

        if len(available) < 2:

            raise ValueError(
                "Fewer than two tickers have usable historical data."
            )

        prices = (
            prices
            .reindex(
                columns=available
            )
            .sort_index()
        )

        # --------------------------------------------------------------
        # Forward-fill only after the first real observation.
        # --------------------------------------------------------------

        return prices.ffill()

    # ------------------------------------------------------------------
    # Numeric helper
    # ------------------------------------------------------------------

    @staticmethod
    def _float_or_none(
        value,
    ):
        try:

            if pd.isna(
                value
            ):
                return None

            return float(
                value
            )

        except (
            TypeError,
            ValueError,
        ):

            return None


# ----------------------------------------------------------------------
# Singleton
# ----------------------------------------------------------------------

_default_service: Optional[
    MarketDataService
] = None


def get_market_data_service() -> MarketDataService:
    global _default_service

    if _default_service is None:

        _default_service = (
            MarketDataService()
        )

    return _default_service
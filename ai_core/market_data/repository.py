from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from typing import Iterable, Optional

import pandas as pd
import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS market_prices (
    ticker VARCHAR(32) NOT NULL,
    trade_date DATE NOT NULL,
    open DOUBLE PRECISION,
    high DOUBLE PRECISION,
    low DOUBLE PRECISION,
    close DOUBLE PRECISION,
    adj_close DOUBLE PRECISION,
    volume BIGINT,
    source VARCHAR(64) NOT NULL DEFAULT 'yahoo_chart',
    fetched_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (ticker, trade_date)
);

CREATE INDEX IF NOT EXISTS idx_market_prices_ticker_date
    ON market_prices (ticker, trade_date);

CREATE TABLE IF NOT EXISTS market_data_metadata (
    ticker VARCHAR(32) PRIMARY KEY,
    first_date DATE,
    last_date DATE,
    last_successful_fetch TIMESTAMPTZ,
    last_attempt TIMESTAMPTZ,
    last_error TEXT
);
"""


class MarketDataRepository:
    """PostgreSQL repository for daily market history.

    Designed for AWS RDS PostgreSQL. A pool is shared by the application
    process and connections are returned to the pool after every operation.
    """

    def __init__(self, database_url: Optional[str] = None):
        self.database_url = (
            database_url
            or os.getenv("DATABASE_URL")
            or ""
        ).strip()

        if not self.database_url:
            raise RuntimeError(
                "DATABASE_URL is not configured. "
                "Set it to your PostgreSQL/RDS connection string."
            )

        self.pool = ConnectionPool(
            conninfo=self.database_url,
            min_size=int(os.getenv("MARKET_DB_POOL_MIN", "1")),
            max_size=int(os.getenv("MARKET_DB_POOL_MAX", "5")),
            open=False,
            kwargs={"row_factory": dict_row},
        )
        self.pool.open(wait=True)

    def close(self) -> None:
        self.pool.close()

    @contextmanager
    def connection(self):
        with self.pool.connection() as conn:
            yield conn

    def ensure_schema(self) -> None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(SCHEMA_SQL)
            conn.commit()

    def get_bounds(self, ticker: str) -> tuple[Optional[date], Optional[date]]:
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT MIN(trade_date) AS first_date,
                       MAX(trade_date) AS last_date
                FROM market_prices
                WHERE ticker = %s
                """,
                (ticker,),
            ).fetchone()

        if not row or row["first_date"] is None:
            return None, None
        return row["first_date"], row["last_date"]

    def get_prices(
        self,
        tickers: Iterable[str],
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        symbols = [str(t).upper() for t in tickers]

        if not symbols:
            return pd.DataFrame()

        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT ticker, trade_date, close, adj_close
                FROM market_prices
                WHERE ticker = ANY(%s)
                  AND trade_date >= %s
                  AND trade_date <= %s
                  AND close IS NOT NULL
                ORDER BY trade_date, ticker
                """,
                (symbols, start_date, end_date),
            ).fetchall()

        if not rows:
            return pd.DataFrame()

        frame = pd.DataFrame(rows)
        frame["trade_date"] = pd.to_datetime(frame["trade_date"])
        value_column = "adj_close"

        # Adjusted close is preferred when present; otherwise use close.
        frame["price"] = frame["adj_close"].where(
            frame["adj_close"].notna(),
            frame["close"],
        )

        return (
            frame.pivot(
                index="trade_date",
                columns="ticker",
                values="price",
            )
            .sort_index()
        )

    def upsert_rows(self, rows: list[dict]) -> int:
        if not rows:
            return 0

        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO market_prices (
                        ticker, trade_date, open, high, low,
                        close, adj_close, volume, source, fetched_at
                    )
                    VALUES (
                        %(ticker)s, %(trade_date)s, %(open)s, %(high)s,
                        %(low)s, %(close)s, %(adj_close)s, %(volume)s,
                        %(source)s, %(fetched_at)s
                    )
                    ON CONFLICT (ticker, trade_date)
                    DO UPDATE SET
                        open = EXCLUDED.open,
                        high = EXCLUDED.high,
                        low = EXCLUDED.low,
                        close = EXCLUDED.close,
                        adj_close = EXCLUDED.adj_close,
                        volume = EXCLUDED.volume,
                        source = EXCLUDED.source,
                        fetched_at = EXCLUDED.fetched_at
                    """,
                    rows,
                )
            conn.commit()

        return len(rows)

    def mark_attempt(
        self,
        ticker: str,
        error: Optional[str] = None,
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO market_data_metadata (
                    ticker, last_attempt, last_error
                )
                VALUES (%s, NOW(), %s)
                ON CONFLICT (ticker)
                DO UPDATE SET
                    last_attempt = NOW(),
                    last_error = EXCLUDED.last_error
                """,
                (ticker, error),
            )
            conn.commit()

    def mark_success(self, ticker: str) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO market_data_metadata (
                    ticker, first_date, last_date,
                    last_successful_fetch, last_attempt, last_error
                )
                SELECT
                    %s,
                    MIN(trade_date),
                    MAX(trade_date),
                    NOW(),
                    NOW(),
                    NULL
                FROM market_prices
                WHERE ticker = %s
                ON CONFLICT (ticker)
                DO UPDATE SET
                    first_date = EXCLUDED.first_date,
                    last_date = EXCLUDED.last_date,
                    last_successful_fetch = NOW(),
                    last_attempt = NOW(),
                    last_error = NULL
                """,
                (ticker, ticker),
            )
            conn.commit()

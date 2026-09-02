from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from typing import Iterable, Optional

import pandas as pd
import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool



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

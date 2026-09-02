from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone

from dotenv import load_dotenv

from ai_core.market_data.repository import MarketDataRepository
from ai_core.market_data.yahoo_client import PERIOD_DAYS, YahooChartClient


# ---------------------------------------------------------------------------
# FinQ demo universe
# ---------------------------------------------------------------------------

DEMO_TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "META",
    "GOOGL", "AVGO", "TSLA", "JPM", "LLY",
    "V", "MA", "WMT", "ORCL", "XOM",
    "COST", "NFLX", "AMD", "ADBE", "CRM",
    "QCOM", "INTC", "CSCO", "IBM", "NOW",
    "UBER", "INTU", "TXN", "AMAT", "MU",
    "LRCX", "PANW", "PLTR", "CRWD", "SHOP",
    "ABNB", "BKNG", "ISRG", "GE", "CAT",
    "GS", "MS", "HD", "KO", "PEP",
    "MCD", "UNH", "JNJ", "GLD", "QQQ",
]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Seed and incrementally refresh FinQ historical market data."
        )
    )

    parser.add_argument(
        "--period",
        choices=sorted(PERIOD_DAYS.keys()),
        default="3y",
        help="Maximum historical period to maintain. Default: 3y",
    )

    parser.add_argument(
        "--refresh",
        action="store_true",
        help=(
            "Refresh the recent cached window even when the requested "
            "history is already complete."
        ),
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=1.5,
        help="Delay between Yahoo requests in seconds. Default: 1.5",
    )

    parser.add_argument(
        "--tickers",
        nargs="*",
        default=None,
        help="Optional ticker list for testing.",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# DataFrame -> repository rows
# ---------------------------------------------------------------------------

def to_rows(frame) -> list[dict]:
    """
    Convert YahooChartClient output into rows accepted by
    MarketDataRepository.upsert_rows().
    """

    rows: list[dict] = []
    fetched_at = datetime.now(timezone.utc)

    for record in frame.to_dict("records"):

        def clean_number(value):
            if value is None:
                return None

            try:
                if value != value:  # NaN
                    return None
            except Exception:
                pass

            return value

        volume = record.get("volume")

        if volume is not None:
            try:
                volume = int(volume)
            except (TypeError, ValueError):
                volume = None

        rows.append(
            {
                "ticker": str(
                    record["ticker"]
                ).upper(),

                "trade_date": record["trade_date"],

                "open": clean_number(
                    record.get("open")
                ),

                "high": clean_number(
                    record.get("high")
                ),

                "low": clean_number(
                    record.get("low")
                ),

                "close": clean_number(
                    record.get("close")
                ),

                "adj_close": clean_number(
                    record.get("adj_close")
                ),

                "volume": volume,

                "source": "yahoo_chart",

                "fetched_at": fetched_at,
            }
        )

    return rows


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def requested_range(period: str) -> tuple[date, date]:
    """
    Return the calendar range corresponding to the requested period.

    The end date is today. This is intentional: Yahoo may return no bar for
    today when the market is closed or today's daily bar is not available yet.
    """

    end_date = date.today()

    start_date = (
        end_date
        - timedelta(
            days=PERIOD_DAYS[period]
        )
    )

    return start_date, end_date


def history_covers_requested_range(
    first_date: date | None,
    last_date: date | None,
    requested_start: date,
    latest_available_date: date,
) -> bool:
    """
    Determine whether the database contains the requested historical range.

    Important:
    requested_end is NOT required to equal today.

    The market database naturally ends at the latest trading day returned
    by Yahoo. Weekends, holidays, and an unavailable current-day bar are
    therefore not treated as missing market data.
    """

    if first_date is None or last_date is None:
        return False

    return (
        first_date <= requested_start
        and last_date >= latest_available_date
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:

    # -----------------------------------------------------------------------
    # Load project .env explicitly.
    # -----------------------------------------------------------------------

    project_root = os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )

    load_dotenv(
        os.path.join(
            project_root,
            ".env",
        )
    )

    args = parse_args()

    # -----------------------------------------------------------------------
    # Database configuration
    # -----------------------------------------------------------------------

    if not os.getenv("DATABASE_URL"):
        print(
            "ERROR: DATABASE_URL is not set.",
            file=sys.stderr,
        )
        return 1

    # -----------------------------------------------------------------------
    # Ticker list
    # -----------------------------------------------------------------------

    tickers = args.tickers or DEMO_TICKERS

    tickers = list(
        dict.fromkeys(
            ticker.strip().upper()
            for ticker in tickers
            if ticker and ticker.strip()
        )
    )

    if not tickers:
        print(
            "ERROR: No tickers supplied.",
            file=sys.stderr,
        )
        return 1

    # -----------------------------------------------------------------------
    # Requested period
    # -----------------------------------------------------------------------

    requested_start, requested_end = requested_range(
        args.period
    )

    # We intentionally do not assume requested_end is a trading day.
    #
    # For example:
    #
    #     today       = 2026-09-01
    #     latest bar  = 2026-08-31
    #
    # August 31 is perfectly valid as the latest historical observation.

    repository = MarketDataRepository()

    yahoo = YahooChartClient(
        min_request_delay=max(
            args.delay,
            0.5,
        )
    )

    successful = 0
    skipped = 0
    failed = 0
    rows_written = 0

    print("=" * 80)
    print("FinQ MARKET DATA SEED")
    print("=" * 80)
    print(
        f"Tickers : {len(tickers)}"
    )
    print(
        f"Period  : {args.period}"
    )
    print(
        f"Range   : "
        f"{requested_start} -> {requested_end}"
    )
    print(
        f"Refresh : {args.refresh}"
    )
    print("=" * 80)

    try:

        for index, ticker in enumerate(
            tickers,
            start=1,
        ):

            print()
            print(
                f"[{index}/{len(tickers)}] {ticker}"
            )

            try:

                # ===========================================================
                # Read current database bounds
                # ===========================================================

                existing_start, existing_end = (
                    repository.get_bounds(
                        ticker
                    )
                )

                # ===========================================================
                # CASE 1
                # No cached history
                # ===========================================================

                if (
                    existing_start is None
                    or existing_end is None
                ):

                    print(
                        "  DB: empty"
                    )

                    repository.mark_attempt(
                        ticker
                    )

                    frame = yahoo.fetch(
                        ticker,
                        start_date=requested_start,
                        end_date=requested_end,
                    )

                    if (
                        frame is None
                        or frame.empty
                    ):

                        error = (
                            "Yahoo returned no usable "
                            "historical data."
                        )

                        repository.mark_attempt(
                            ticker,
                            error,
                        )

                        print(
                            f"  FAILED: {error}"
                        )

                        failed += 1
                        continue

                    rows = to_rows(
                        frame
                    )

                    written = (
                        repository.upsert_rows(
                            rows
                        )
                    )

                    repository.mark_success(
                        ticker
                    )

                    rows_written += written
                    successful += 1

                    print(
                        f"  STORED: {written} rows"
                    )

                    # Show actual available market range.
                    actual_start = frame["trade_date"].min()
                    actual_end = frame["trade_date"].max()

                    print(
                        f"  RANGE: "
                        f"{actual_start} -> {actual_end}"
                    )

                    continue

                # ===========================================================
                # CASE 2
                # Existing history
                # ===========================================================

                print(
                    f"  DB: "
                    f"{existing_start} -> "
                    f"{existing_end}"
                )

                # -----------------------------------------------------------
                # Determine whether the database already reaches the latest
                # available trading day.
                #
                # We do this with a tiny Yahoo request rather than assuming
                # that today is a trading day.
                # -----------------------------------------------------------

                latest_probe_start = max(
                    existing_end - timedelta(days=7),
                    requested_start,
                )

                latest_probe = yahoo.fetch(
                    ticker,
                    start_date=latest_probe_start,
                    end_date=requested_end,
                )

                latest_available_date = existing_end

                if (
                    latest_probe is not None
                    and not latest_probe.empty
                ):
                    latest_available_date = max(
                        existing_end,
                        latest_probe["trade_date"].max(),
                    )

                print(
                    f"  LATEST AVAILABLE: "
                    f"{latest_available_date}"
                )

                # -----------------------------------------------------------
                # Complete requested history already exists.
                # -----------------------------------------------------------

                if (
                    existing_start <= requested_start
                    and existing_end >= latest_available_date
                ):

                    if not args.refresh:

                        print(
                            "  SKIPPED: requested history "
                            "already cached"
                        )

                        skipped += 1
                        continue

                    # -------------------------------------------------------
                    # Explicit refresh requested.
                    #
                    # Refresh only the recent week. This allows corrections
                    # to recent Yahoo bars without downloading 3 years again.
                    # -------------------------------------------------------

                    refresh_start = max(
                        existing_end
                        - timedelta(days=7),
                        requested_start,
                    )

                    print(
                        f"  REFRESH: "
                        f"{refresh_start} -> "
                        f"{requested_end}"
                    )

                    repository.mark_attempt(
                        ticker
                    )

                    frame = yahoo.fetch(
                        ticker,
                        start_date=refresh_start,
                        end_date=requested_end,
                    )

                    if (
                        frame is None
                        or frame.empty
                    ):

                        print(
                            "  WARNING: refresh returned "
                            "no usable rows"
                        )

                        # No data is not necessarily a failure:
                        # the market may simply be closed.
                        repository.mark_success(
                            ticker
                        )

                        successful += 1
                        continue

                    rows = to_rows(
                        frame
                    )

                    written = (
                        repository.upsert_rows(
                            rows
                        )
                    )

                    repository.mark_success(
                        ticker
                    )

                    rows_written += written
                    successful += 1

                    print(
                        f"  UPSERTED: {written} rows"
                    )

                    continue

                # ===========================================================
                # CASE 3
                # Missing older history
                # ===========================================================

                if existing_start > requested_start:

                    left_start = requested_start

                    left_end = (
                        existing_start
                        - timedelta(days=1)
                    )

                    print(
                        f"  MISSING LEFT: "
                        f"{left_start} -> "
                        f"{left_end}"
                    )

                    repository.mark_attempt(
                        ticker
                    )

                    frame = yahoo.fetch(
                        ticker,
                        start_date=left_start,
                        end_date=left_end,
                    )

                    if (
                        frame is None
                        or frame.empty
                    ):

                        print(
                            "  WARNING: Yahoo returned "
                            "no older rows"
                        )

                    else:

                        rows = to_rows(
                            frame
                        )

                        written = (
                            repository.upsert_rows(
                                rows
                            )
                        )

                        rows_written += written

                        print(
                            f"  LEFT UPSERTED: "
                            f"{written} rows"
                        )

                # ===========================================================
                # IMPORTANT:
                #
                # Re-read the DB bounds AFTER filling the left side.
                #
                # The previous implementation checked the right side using
                # the OLD existing_end and therefore made an unnecessary
                # request even when the database already contained the latest
                # trading day.
                # ===========================================================

                existing_start, existing_end = (
                    repository.get_bounds(
                        ticker
                    )
                )

                print(
                    f"  DB AFTER LEFT FILL: "
                    f"{existing_start} -> "
                    f"{existing_end}"
                )

                # ===========================================================
                # CASE 4
                # Missing recent history
                # ===========================================================

                if (
                    existing_end is not None
                    and existing_end < latest_available_date
                ):

                    right_start = (
                        existing_end
                        - timedelta(days=2)
                    )

                    print(
                        f"  MISSING RIGHT: "
                        f"{right_start} -> "
                        f"{requested_end}"
                    )

                    repository.mark_attempt(
                        ticker
                    )

                    frame = yahoo.fetch(
                        ticker,
                        start_date=right_start,
                        end_date=requested_end,
                    )

                    if (
                        frame is None
                        or frame.empty
                    ):

                        print(
                            "  WARNING: Yahoo returned "
                            "no recent rows"
                        )

                    else:

                        rows = to_rows(
                            frame
                        )

                        written = (
                            repository.upsert_rows(
                                rows
                            )
                        )

                        rows_written += written

                        print(
                            f"  RIGHT UPSERTED: "
                            f"{written} rows"
                        )

                else:

                    print(
                        "  RIGHT: no missing trading-day data"
                    )

                # ===========================================================
                # Final verification
                # ===========================================================

                repository.mark_success(
                    ticker
                )

                final_start, final_end = (
                    repository.get_bounds(
                        ticker
                    )
                )

                # A database is considered complete when:
                #
                #   first DB date <= requested start
                #
                # and:
                #
                #   last DB date >= latest Yahoo trading date
                #
                # It is NOT necessary for:
                #
                #   last DB date == date.today()
                #
                # because today may be a weekend, exchange holiday, or the
                # daily Yahoo bar may not yet exist.

                if (
                    final_start is not None
                    and final_end is not None
                    and final_start <= requested_start
                    and final_end >= latest_available_date
                ):

                    print(
                        f"  OK: "
                        f"{final_start} -> "
                        f"{final_end}"
                    )

                    successful += 1

                else:

                    print(
                        f"  INCOMPLETE: "
                        f"{final_start} -> "
                        f"{final_end}"
                    )

                    failed += 1

            except Exception as exc:

                failed += 1

                error = (
                    f"{type(exc).__name__}: {exc}"
                )

                print(
                    f"  ERROR: {error}",
                    file=sys.stderr,
                )

                try:
                    repository.mark_attempt(
                        ticker,
                        error,
                    )
                except Exception:
                    pass

            # ---------------------------------------------------------------
            # Rate-limit protection
            # ---------------------------------------------------------------

            if index < len(tickers):
                time.sleep(
                    max(
                        args.delay,
                        0.5,
                    )
                )

    finally:

        repository.close()

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------

    print()
    print("=" * 80)
    print("SEED SUMMARY")
    print("=" * 80)
    print(
        f"Tickers requested : {len(tickers)}"
    )
    print(
        f"Successful        : {successful}"
    )
    print(
        f"Skipped           : {skipped}"
    )
    print(
        f"Failed            : {failed}"
    )
    print(
        f"Rows written      : {rows_written}"
    )
    print("=" * 80)

    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

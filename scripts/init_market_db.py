from __future__ import annotations

import os

from dotenv import load_dotenv

from ai_core.market_data.repository import MarketDataRepository


def main() -> None:
    load_dotenv()

    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise SystemExit(
            "DATABASE_URL is not set. "
            "Set it before initializing the market-data database."
        )

    repository = MarketDataRepository(database_url)
    try:
        repository.ensure_schema()
    finally:
        repository.close()

    print("FinQ market-data schema initialized successfully.")


if __name__ == "__main__":
    main()

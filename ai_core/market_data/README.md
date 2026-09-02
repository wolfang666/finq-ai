# FinQ market data

Persistent daily market history for local PostgreSQL or AWS RDS PostgreSQL.

Set `DATABASE_URL`, initialize the schema with `scripts/init_market_db.py`,
and let `MarketDataService` fetch only missing/refresh ranges from Yahoo
Chart API. Existing history is reused for subsequent portfolio analysis.

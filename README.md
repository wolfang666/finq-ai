# FinQ AI

FinQ AI is a financial analysis workspace for analysing stocks, comparing market signals, understanding sentiment, and evaluating watchlist/portfolio risk.

## Current architecture

```text
React + Vite
    |
    v
FastAPI
    |
    +--> Dynamic Yahoo Finance market data
    |      +--> trend / momentum / volatility
    |      +--> anomaly / market behaviour
    |      +--> OHLC chart history
    |
    +--> FinBERT + recent financial news
    |      +--> sentiment
    |      +--> confidence
    |      +--> positive / negative evidence
    |
    +--> LangGraph + Groq
    |      +--> research
    |      +--> sentiment synthesis
    |      +--> descriptive report
    |
    +--> Portfolio / diversification analytics
```

The runtime deliberately avoids Kafka, Redis, Feast, Chroma, MLflow, Spark, Kubernetes, and a separate feature-store service. Shared per-ticker analysis data is maintained in the application state/cache and reused by Main and Watchlist.

## Main features

- Natural-language ticker/company resolution.
- Single-stock and multi-stock analysis.
- Progressive per-ticker signal loading.
- Per-ticker market and sentiment evidence.
- Multi-stock comparison cards.
- Real Yahoo Finance OHLC candlestick data.
- FinBERT sentiment analysis with explicit unavailable states.
- Separate Main and Watchlist chat histories.
- Main chat receives the full multi-stock comparison context.
- Watchlist tracking, portfolio risk, diversification, allocation and performance insights.
- Descriptive analysis only; no price prediction or fabricated financial metrics.

## Run locally

### 1. API

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `GROQ_API_KEY` in `.env`, then:

```bash
uvicorn serving.api.main:app --reload --port 8000
```

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open the Vite URL shown in the terminal, normally `http://localhost:5173`.

## Production/demo direction

The planned deployment is intentionally basic and explainable:

```text
AWS EC2
  |
  +-- Docker Compose
  |     +-- Nginx
  |     +-- React static build
  |     +-- FastAPI
  |
  +-- Security Group
  +-- SSH
  +-- Environment variables
```

No Kubernetes/EKS/ECS layer is required for the current demo.

## Evaluation

The project keeps the FinBERT evaluation script and the next planned engineering phase is a small, reproducible evaluation suite for grounding, unsupported claims, structured outputs, and latency before introducing any additional guardrail framework.

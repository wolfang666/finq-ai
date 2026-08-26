"""Primary FastAPI application for FinQ AI."""

import logging
import os

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from serving.api.middleware.logging_middleware import RequestLoggingMiddleware
from serving.api.routers import analysis, chat, health, market, watchlist

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)


def create_app() -> FastAPI:
    app = FastAPI(
        title="FinQ AI API",
        description=(
            "Financial market analysis, sentiment, stock comparison, "
            "watchlist risk, diversification, and portfolio insights."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestLoggingMiddleware)

    app.include_router(health.router)
    app.include_router(analysis.router, prefix="/analyse", tags=["analysis"])
    app.include_router(chat.router, prefix="/api", tags=["chat"])
    app.include_router(watchlist.router, prefix="/api", tags=["watchlist"])
    app.include_router(market.router, prefix="/api", tags=["market"])

    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run(
        "serving.api.main:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")),
        workers=int(os.environ.get("WORKERS", "1")),
        reload=os.environ.get("ENVIRONMENT", "") == "development",
    )

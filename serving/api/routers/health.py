"""Health endpoints for the lightweight FinQ AI API."""

from datetime import datetime, timezone

from fastapi import APIRouter
from fastapi.responses import JSONResponse

router = APIRouter()


@router.get("/health", summary="System health check")
async def health() -> JSONResponse:
    return JSONResponse({
        "status": "healthy",
        "service": "FinQ AI API",
        "version": "1.0.0",
        "checked_at": datetime.now(timezone.utc).isoformat(),
    })


@router.get("/ready", summary="Readiness check")
async def ready() -> JSONResponse:
    return JSONResponse({"ready": True})

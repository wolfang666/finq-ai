"""
api/routers/analysis.py

Analysis endpoints — the primary consumer-facing routes.

POST /analyse/submit        → Submit analysis job (async, returns job_id in < 100ms)
GET  /analyse/stream/{id}   → Server-Sent Events stream of agent progress
GET  /analyse/result/{id}   → Poll for final structured result
GET  /analyse/history       → Recent analysis jobs for this session
DELETE /analyse/{id}        → Cancel a running job

Progress is stored locally and can be streamed through SSE when a client wants
real-time updates. The main React UI currently uses polling for simplicity.
"""
import asyncio
import json
import logging
import time
import uuid
import re
from datetime import datetime, timezone
from typing import Optional, AsyncIterator

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("finqai.api.analysis")

router = APIRouter()

# ── Request / Response models ─────────────────────────────────────────────────

class AnalysisRequest(BaseModel):
    query:   str       = Field(..., min_length=1, max_length=500,
                               example="Analyse NVDA for signs of overvaluation and earnings momentum")
    symbols: list[str] = Field(default_factory=list, max_length=10,
                               example=["NVDA"])
    mode:    str       = Field(default="full",
                               pattern="^(full|quick|anomaly_only)$",
                               description="full=agentic analysis, quick=short analysis, anomaly_only=market signals only")

class AnalysisJobResponse(BaseModel):
    job_id:     str
    status:     str
    poll_url:   str
    stream_url: str
    submitted_at: str


# ── Lightweight in-process job storage ───────────────────────────────────────
# The demo runs as a single FastAPI process. Keeping job state local avoids a
# A lightweight in-process job store keeps the demo self-contained.
_LOCAL_JOBS: dict[str, dict] = {}
_LOCAL_JOB_CREATED: dict[str, float] = {}
_LOCAL_JOB_LOCK = __import__("threading").RLock()
_LOCAL_JOB_TTL = 7200


def _cleanup_local_jobs() -> None:
    now = time.monotonic()
    with _LOCAL_JOB_LOCK:
        stale = [
            job_id for job_id, created in _LOCAL_JOB_CREATED.items()
            if now - created > _LOCAL_JOB_TTL
        ]
        for job_id in stale:
            _LOCAL_JOB_CREATED.pop(job_id, None)
            _LOCAL_JOBS.pop(job_id, None)


def _set_job_status(job_id: str, status: dict, ttl: int = 3600) -> None:
    del ttl  # retained for call-site compatibility
    _cleanup_local_jobs()
    with _LOCAL_JOB_LOCK:
        previous = _LOCAL_JOBS.get(job_id, {})
        _LOCAL_JOBS[job_id] = {**previous, **status}
        _LOCAL_JOB_CREATED.setdefault(job_id, time.monotonic())


def _get_job_status(job_id: str) -> Optional[dict]:
    _cleanup_local_jobs()
    with _LOCAL_JOB_LOCK:
        status = _LOCAL_JOBS.get(job_id)
        return dict(status) if status else None


def _publish_progress(job_id: str, agent: str, message: str, progress: float) -> None:
    """Store the latest progress event for polling/SSE clients."""
    _set_job_status(job_id, {
        "progress_event": {
            "job_id": job_id,
            "agent": agent,
            "message": message,
            "progress": progress,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
        "progress": progress,
    })


# ── Background job runner ─────────────────────────────────────────────────────

async def _run_analysis_job(
    job_id: str,
    query: str,
    symbols: list[str],
    mode: str,
) -> None:
    """
    Background coroutine that runs the LangGraph workflow and stores results locally.
    Publishes SSE progress events after each agent completes.
    """
    t0 = time.monotonic()
    _set_job_status(job_id, {
        "status": "running", "progress": 0.05,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "query": query, "symbols": symbols,
    })

    try:
        if mode == "anomaly_only":
            # Keep this mode lightweight: use the deterministic market-signal
            # deterministic market-signal analysis.
            _publish_progress(job_id, "MarketAgent", "Running market signal analysis...", 0.3)
            from real_data.market_tool import get_market_analysis

            loop = asyncio.get_running_loop()
            results = {}
            for sym in symbols:
                results[sym] = await loop.run_in_executor(None, get_market_analysis, sym)

            _publish_progress(job_id, "MarketAgent", "Market analysis complete", 1.0)
            _set_job_status(job_id, {
                "status": "complete", "progress": 1.0,
                "elapsed_s": round(time.monotonic() - t0, 2),
                "result": {"anomaly_results": results, "mode": "anomaly_only"},
                "started_at": datetime.now(timezone.utc).isoformat(),
            })
            return

        # Full LangGraph workflow
        from ai_core.orchestration.langgraph_workflow import build_workflow, make_initial_state

        # For a multi-stock Main-page request, the dashboard/report is scoped
        # to the primary ticker. The other tickers are analysed independently
        # through the shared signal endpoint. Passing the entire comparison
        # query into the primary research/report agents caused cross-ticker
        # evidence leakage (for example, NVIDIA headlines appearing in GOOG).
        workflow_query = query
        if len(symbols or []) > 1 and symbols[0]:
            workflow_query = f"Analyse {str(symbols[0]).upper()}'s sentiment and market behaviour"

        agent_progress = {
            "research": 0.15, "rag": 0.30, "sql": 0.45,
            "sentiment": 0.60, "anomaly": 0.75, "report": 0.95,
        }

        # Monkey-patch the supervisor to emit progress events
        # In production: use LangGraph callbacks / event streaming
        initial_state = make_initial_state(workflow_query, [symbols[0]] if symbols else symbols)
        workflow = build_workflow()

        # Stream through the workflow, emitting progress after each agent
        loop = asyncio.get_running_loop()

        def _run_with_progress():
            from langgraph.graph import END
            config = {"configurable": {"thread_id": job_id}, "recursion_limit": 50}

            for event in workflow.stream(initial_state, config=config, stream_mode="updates"):
                for node_name, node_output in event.items():
                    if node_name in agent_progress:
                        progress = agent_progress[node_name]
                        completed = node_output.get("completed_agents", [])
                        last = completed[-1] if completed else node_name
                        _publish_progress(
                            job_id, f"{last.title()}Agent",
                            f"{last.title()} Agent analysis complete",
                            progress,
                        )
                        _set_job_status(job_id, {
                            "status":    "running",
                            "progress":  progress,
                            "completed": completed,
                            "started_at": datetime.now(timezone.utc).isoformat(),
                        })
            return workflow.get_state(config).values

        final_state = await loop.run_in_executor(None, _run_with_progress)

        elapsed = time.monotonic() - t0

        # Keep deterministic market signals alongside the LLM report.
        # The report is intentionally concise, so the frontend should not
        # infer trend/volatility/anomaly values from prose.
        resolved_ticker = final_state.get("ticker") or (final_state.get("symbols") or [None])[0]

        market_analysis = {}
        try:
            from real_data.market_tool import get_market_analysis as _get_market_analysis
            if resolved_ticker:
                market_analysis = _get_market_analysis(resolved_ticker)
        except Exception as market_exc:
            logger.warning("Could not attach deterministic market analysis: %s", market_exc)

        # Guarantee a usable sentiment payload for the frontend even when the
        # LangGraph SentimentAgent failed to populate state. This is a fallback
        # only; the normal agent output remains authoritative when present.
        sentiment_analysis = final_state.get("sentiment_analysis") or {}
        if resolved_ticker and not sentiment_analysis.get("overall_sentiment"):
            try:
                from ai_core.tools.agent_tools import get_sentiment_context as _get_sentiment_context
                raw = _get_sentiment_context.invoke({"symbol": resolved_ticker, "max_articles": 5})
                data = json.loads(raw) if isinstance(raw, str) else raw
                if isinstance(data, dict) and data.get("available"):
                    features = data.get("features") if isinstance(data.get("features"), dict) else {}
                    score = data.get("sentiment_index")
                    if score is None:
                        score = features.get("sentiment_index", data.get("avg_sentiment_score", features.get("avg_sentiment_score")))
                    overall = data.get("overall_sentiment")
                    if overall is None and score is not None:
                        score = float(score)
                        overall = "positive" if score > 0.15 else "negative" if score < -0.15 else "neutral"
                    sentiment_analysis = {
                        "ticker": resolved_ticker,
                        "overall_sentiment": overall,
                        "sentiment_score": score,
                        "confidence": "medium",
                        "market_bias": "—",
                        "signal_relationship": "—",
                        "evidence_summary": "FinBERT sentiment evidence retrieved from the sentiment context service.",
                        "positive_signals": [],
                        "negative_signals": [],
                        "key_themes": [],
                        "sources": [],
                        "data_source": data.get("source_type", "FinBERT"),
                        "features": features,
                    }
            except Exception as sentiment_exc:
                logger.warning("Could not attach fallback sentiment: %s", sentiment_exc)

        _publish_progress(job_id, "ReportAgent", "Analysis complete ✓", 1.0)
        _set_job_status(job_id, {
            "status":    "complete",
            "progress":  1.0,
            "elapsed_s": round(elapsed, 2),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "result": {
                "ticker":             final_state.get("ticker") or (final_state.get("symbols") or [None])[0],
                "final_report":       final_state.get("final_report", {}),
                "sentiment_analysis": sentiment_analysis,
                "market_analysis":    market_analysis,
                "anomaly_results":    final_state.get("anomaly_results", {}),
                "research_findings":  final_state.get("research_findings", {}),
                "completed_agents":   final_state.get("completed_agents", []),
                "error_log":          final_state.get("error_log", []),
            },
        }, ttl=7200)

        logger.info("Job %s complete: %.1fs", job_id, elapsed)

    except Exception as exc:
        logger.error("Job %s failed: %s", job_id, exc, exc_info=True)
        _publish_progress(job_id, "System", f"Job failed: {str(exc)[:100]}", 0.0)
        _set_job_status(job_id, {
            "status": "failed", "progress": 0.0,
            "error": str(exc)[:500],
            "started_at": datetime.now(timezone.utc).isoformat(),
        })


def _normalize_default_analysis_query(query: str) -> str:
    """Make a bare stock/company token mean the standard full analysis."""
    q = query.strip()
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9.\-]{0,15}", q):
        return f"Analyse {q}'s sentiment and market behaviour"
    return q


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post(
    "/submit",
    response_model=AnalysisJobResponse,
    summary="Submit a financial analysis job",
)
async def submit_analysis(
    request: AnalysisRequest,
    background_tasks: BackgroundTasks,
) -> AnalysisJobResponse:
    """
    Submit an analysis request. Returns a job_id in < 100ms.
    Use the stream_url for real-time progress or poll_url for final result.
    """
    normalized_query = _normalize_default_analysis_query(request.query)

    job_id = uuid.uuid4().hex[:10]
    submitted_at = datetime.now(timezone.utc).isoformat()

    _set_job_status(job_id, {
        "status": "pending", "progress": 0.0,
        "query": normalized_query, "symbols": request.symbols,
        "started_at": submitted_at,
    })

    background_tasks.add_task(
        _run_analysis_job, job_id, normalized_query, request.symbols, request.mode
    )

    logger.info("Job submitted: %s | query=%s | symbols=%s | mode=%s",
                job_id, normalized_query[:60], request.symbols, request.mode)

    return AnalysisJobResponse(
        job_id=job_id,
        status="pending",
        poll_url=f"/analyse/result/{job_id}",
        stream_url=f"/analyse/stream/{job_id}",
        submitted_at=submitted_at,
    )


@router.get("/result/{job_id}", summary="Poll for analysis results")
async def get_result(job_id: str) -> JSONResponse:
    """
    Poll for the result of an analysis job.
    Returns status, progress (0.0–1.0), and the result when complete.
    """
    status = _get_job_status(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return JSONResponse(status)


@router.get("/stream/{job_id}", summary="Server-Sent Events stream of agent progress")
async def stream_progress(job_id: str, request: Request) -> StreamingResponse:
    """Stream the latest local job progress."""
    async def event_generator() -> AsyncIterator[str]:
        last_timestamp = None
        deadline = time.monotonic() + 360
        while time.monotonic() < deadline:
            if await request.is_disconnected():
                break
            status = _get_job_status(job_id)
            if status is None:
                yield f"data: {json.dumps({'error': f'Job {job_id} not found'})}\n\n"
                break
            event = status.get("progress_event")
            timestamp = event.get("timestamp") if isinstance(event, dict) else None
            if event and timestamp != last_timestamp:
                last_timestamp = timestamp
                yield f"data: {json.dumps(event)}\n\n"
            if status.get("status") in {"complete", "failed"}:
                yield f"data: {json.dumps({'agent': 'System', 'message': 'Stream complete', 'done': True})}\n\n"
                break
            await asyncio.sleep(0.5)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


@router.get("/history", summary="Recent analysis jobs")
async def get_history() -> JSONResponse:
    """Return recent jobs from the local process cache."""
    _cleanup_local_jobs()
    with _LOCAL_JOB_LOCK:
        jobs = []
        for job_id, data in _LOCAL_JOBS.items():
            jobs.append({
                "job_id": job_id,
                "status": data.get("status"),
                "progress": data.get("progress"),
                "symbols": data.get("symbols", []),
                "started_at": data.get("started_at"),
                "elapsed_s": data.get("elapsed_s"),
            })
    jobs.sort(key=lambda item: item.get("started_at", ""), reverse=True)
    return JSONResponse({"jobs": jobs[:20]})

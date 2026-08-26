import logging
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ai_core.orchestration.chat_agent import ask_chat

router = APIRouter(tags=["chat"])
logger = logging.getLogger("finqai.api.chat")


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    ticker: str = ""
    context: dict[str, Any] = {}
    history: list[dict[str, str]] = []


@router.post("/chat")
async def chat(request: ChatRequest):
    try:
        answer = ask_chat(
            question=request.question,
            context=request.context,
            history=request.history[-8:],
        )
        return {"answer": answer}
    except Exception as exc:
        logger.exception("Chat request failed")
        raise HTTPException(
            status_code=502,
            detail="Chat model request failed. Check the FastAPI logs for the provider error.",
        ) from exc

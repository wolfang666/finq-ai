"""Fail-open MLflow tracing helpers for FinQ AI.

Tracing is deliberately kept outside the business logic. If MLflow is disabled
or unavailable, FinQ AI continues to run normally.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Iterator

try:
    import mlflow
except Exception:  # pragma: no cover - protects the application from telemetry failures
    mlflow = None


_ENABLED = os.getenv("MLFLOW_ENABLED", "true").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}

_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "sqlite:///./mlflow.db",
)

_EXPERIMENT = os.getenv(
    "MLFLOW_EXPERIMENT",
    "FinQ-AI",
)

_INITIALIZED = False


def enabled() -> bool:
    """Return whether MLflow tracing is available and enabled."""
    return bool(_ENABLED and mlflow is not None)


def initialize() -> bool:
    """Configure MLflow once.

    MLflow is treated as an optional observability layer. If initialization
    fails, the application continues to run normally.
    """
    global _INITIALIZED

    if _INITIALIZED:
        return enabled()

    _INITIALIZED = True

    if not enabled():
        return False

    try:
        mlflow.set_tracking_uri(_TRACKING_URI)
        mlflow.set_experiment(_EXPERIMENT)
        return True
    except Exception:
        return False


@contextmanager
def trace_run(
    name: str,
    *,
    inputs: dict[str, Any] | None = None,
    tags: dict[str, Any] | None = None,
) -> Iterator[Any]:
    """Create an MLflow span without making tracing mandatory."""
    if not initialize():
        yield None
        return

    try:
        span_cm = mlflow.start_span(
            name=name,
            span_type="CHAIN",
        )
        span = span_cm.__enter__()
    except Exception:
        yield None
        return

    try:
        if inputs:
            span.set_inputs(inputs)

        if tags:
            # Keep tags on the active span instead of calling
            # update_current_trace(), which can warn when a manually-created
            # span is not registered as MLflow's current trace.
            for key, value in tags.items():
                try:
                    span.set_attribute(key, str(value))
                except Exception:
                    pass

        yield span

    except Exception:
        # Application exceptions must propagate normally. Telemetry must
        # never replace or mask an application exception.
        raise

    finally:
        try:
            span_cm.__exit__(None, None, None)
        except Exception:
            # Telemetry failures must never affect the application.
            pass


def set_span_output(span: Any, output: Any) -> None:
    """Safely attach structured output to an MLflow span."""
    if span is None:
        return

    try:
        span.set_outputs(output)
    except Exception:
        pass


def set_span_attributes(
    span: Any,
    attributes: dict[str, Any],
) -> None:
    """Safely attach attributes to an MLflow span."""
    if span is None:
        return

    try:
        for key, value in attributes.items():
            span.set_attribute(key, value)
    except Exception:
        pass


def extract_token_usage(message: Any) -> dict[str, int]:
    """Extract common LangChain token-usage shapes.

    Supports both usage_metadata and response_metadata formats without
    assuming a specific model provider.
    """
    usage: Any = getattr(
        message,
        "usage_metadata",
        None,
    )

    if not usage:
        metadata = getattr(
            message,
            "response_metadata",
            None,
        ) or {}

        usage = (
            metadata.get("token_usage")
            or metadata.get("usage")
            or {}
        )

    if not isinstance(usage, dict):
        return {}

    result: dict[str, int] = {}

    aliases = {
        "input_tokens": (
            "input_tokens",
            "prompt_tokens",
        ),
        "output_tokens": (
            "output_tokens",
            "completion_tokens",
        ),
        "total_tokens": (
            "total_tokens",
        ),
    }

    for target, keys in aliases.items():
        for key in keys:
            value = usage.get(key)

            if isinstance(value, (int, float)):
                result[target] = int(value)
                break

    return result
from __future__ import annotations

import logging
import os
from typing import List

logger = logging.getLogger("finqai.ner")

_MODEL_NAME = os.getenv(
    "FINQ_NER_MODEL",
    "dslim/bert-base-NER",
)

_pipeline = None


def _get_pipeline():
    global _pipeline

    if _pipeline is not None:
        return _pipeline

    try:
        from transformers import pipeline

        logger.info(
            "Loading NER model: %s",
            _MODEL_NAME,
        )

        _pipeline = pipeline(
            "ner",
            model=_MODEL_NAME,
            tokenizer=_MODEL_NAME,
            aggregation_strategy="simple",
        )

        logger.info(
            "NER model loaded successfully."
        )

        return _pipeline

    except Exception as exc:
        logger.warning(
            "NER unavailable: %s",
            exc,
        )
        return None


def extract_organizations(
    text: str,
) -> List[str]:
    """
    Extract organization entities from a natural-language query.

    Example:

        "Compare Tesla, Microsoft and Nvidia"

        -> ["Tesla", "Microsoft", "Nvidia"]

    NER only identifies entities. It never determines tickers.
    """

    text = (
        text or ""
    ).strip()

    if not text:
        return []

    ner = _get_pipeline()

    if ner is None:
        return []

    try:
        entities = ner(text)

    except Exception as exc:
        logger.warning(
            "NER inference failed: %s",
            exc,
        )
        return []

    organizations = []

    for entity in entities:

        label = str(
            entity.get(
                "entity_group",
                entity.get(
                    "entity",
                    "",
                ),
            )
        ).upper()

        if label != "ORG":
            continue

        value = str(
            entity.get(
                "word",
                "",
            )
        ).strip()

        if not value:
            continue

        if value not in organizations:
            organizations.append(
                value
            )

    return organizations

from __future__ import annotations

import json
from pathlib import Path

from dotenv import load_dotenv
from langsmith import Client


ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "evals" / "dataset.json"

load_dotenv(ROOT / ".env")


DATASET_NAME = "finq-ai-v2"


def main() -> None:
    with DATASET_PATH.open("r", encoding="utf-8") as f:
        cases = json.load(f)

    if not isinstance(cases, list):
        raise ValueError("dataset.json must contain a JSON list.")

    client = Client()

    # Avoid accidentally creating duplicate datasets.
    existing = list(client.list_datasets(dataset_name=DATASET_NAME))

    if existing:
        dataset = existing[0]
        print(f"Dataset already exists: {dataset.name}")
        print(f"Dataset ID: {dataset.id}")
        return

    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description=(
            "FinQ-AI V2 evaluation dataset for ticker resolution, "
            "agent routing, and financial analysis workflows."
        ),
    )

    examples = []

    for case in cases:
        examples.append(
            {
                "inputs": {
                    "query": case["query"],
                    "symbols": case.get("symbols", []),
                    "case_id": case["id"],
                },
                "outputs": {
                    "expected_ticker": case.get("expected_ticker"),
                    "expected_agents": case.get(
                        "expected_agents",
                        [],
                    ),
                },
            }
        )

    client.create_examples(
        dataset_id=dataset.id,
        examples=examples,
    )

    print("=" * 70)
    print("LANGSMITH DATASET CREATED")
    print("=" * 70)
    print(f"Name: {dataset.name}")
    print(f"ID:   {dataset.id}")
    print(f"Cases: {len(examples)}")


if __name__ == "__main__":
    main()
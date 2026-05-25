"""Exporter: stream JSONL → Arrow, optional HF Hub publish."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def write_jsonl(records: Iterable[dict], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def to_arrow(jsonl_path: Path, arrow_path: Path) -> None:
    """Convert JSONL to a single Arrow file via `datasets`."""
    from datasets import Dataset
    ds = Dataset.from_json(str(jsonl_path))
    ds.save_to_disk(str(arrow_path))


def publish(arrow_dir: Path, repo_id: str, private: bool = False) -> str:
    """Upload an arrow-dataset directory to HuggingFace Hub."""
    from datasets import load_from_disk
    ds = load_from_disk(str(arrow_dir))
    ds.push_to_hub(repo_id, private=private)
    return f"https://huggingface.co/datasets/{repo_id}"

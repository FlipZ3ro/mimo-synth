"""Generator: produce raw samples via `mimo-v2.5`."""

from __future__ import annotations

import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Iterator

from mimo_synth.client import MiMoClient
from mimo_synth.recipes import Recipe


@dataclass
class RawSample:
    payload: dict
    elapsed_s: float
    tokens: int
    model: str
    seed: str


SEED_HINTS = [
    "creative writing", "coding", "math", "everyday advice",
    "science explanation", "translation", "summarization",
    "step-by-step reasoning", "data analysis", "role-play",
    "linguistics", "history", "geography", "economics",
    "philosophy", "cooking", "fitness", "career advice",
]


class Generator:
    def __init__(
        self,
        recipe: Recipe,
        client: MiMoClient | None = None,
        model: str | None = None,
    ) -> None:
        self.recipe = recipe
        self.client = client or MiMoClient()
        self.model = model or os.environ.get("MIMO_GENERATOR_MODEL", "mimo-v2.5")
        self.temperature = float(os.environ.get("SYNTH_TEMPERATURE_GEN", "0.9"))

    def _one(self, seed: str) -> RawSample | None:
        t0 = time.perf_counter()
        try:
            reply = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.recipe.gen_system},
                    {"role": "user", "content": f"Topic hint: {seed}"},
                ],
                temperature=self.temperature,
                max_tokens=1024,
                response_format={"type": "json_object"},
            )
            payload = json.loads(reply.content)
        except Exception:
            return None
        for f in self.recipe.fields:
            if f not in payload:
                return None
        return RawSample(
            payload=payload,
            elapsed_s=time.perf_counter() - t0,
            tokens=reply.usage["total_tokens"],
            model=reply.model,
            seed=seed,
        )

    def stream(self, n: int, *, workers: int = 8) -> Iterator[RawSample]:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(self._one, random.choice(SEED_HINTS)) for _ in range(n)]
            for fut in as_completed(futures):
                sample = fut.result()
                if sample is not None:
                    yield sample

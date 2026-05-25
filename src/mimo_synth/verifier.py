"""Verifier: score each generated sample with `mimo-v2.5-pro`."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from mimo_synth.client import MiMoClient
from mimo_synth.generator import RawSample
from mimo_synth.recipes import Recipe


@dataclass
class Verdict:
    score: int  # 1-5
    reason: str
    tokens: int


class Verifier:
    def __init__(
        self,
        recipe: Recipe,
        client: MiMoClient | None = None,
        model: str | None = None,
    ) -> None:
        self.recipe = recipe
        self.client = client or MiMoClient()
        self.model = model or os.environ.get("MIMO_VERIFIER_MODEL", "mimo-v2.5-pro")
        self.temperature = float(os.environ.get("SYNTH_TEMPERATURE_VERIFY", "0"))

    def score(self, sample: RawSample) -> Verdict:
        prompt = (
            "Evaluate this sample. Output only JSON.\n\n"
            f"Sample:\n{json.dumps(sample.payload, ensure_ascii=False)[:4000]}"
        )
        reply = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": self.recipe.verify_system},
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
            max_tokens=512,
            response_format={"type": "json_object"},
        )
        try:
            parsed = json.loads(reply.content)
            score = int(parsed.get("score", 0))
            reason = str(parsed.get("reason", ""))
        except Exception:
            score = 0
            reason = f"parse error: {reply.content[:100]}"
        return Verdict(score=max(0, min(5, score)), reason=reason, tokens=reply.usage["total_tokens"])

"""Thin wrapper around the MiMo Open Platform (OpenAI-compatible)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential


@dataclass
class Reply:
    content: str
    usage: dict[str, int]
    model: str
    reasoning: str = ""


class MiMoClient:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("MIMO_API_KEY")
        if not self.api_key:
            raise RuntimeError("MIMO_API_KEY missing — see .env.example")
        self.base_url = base_url or os.environ.get(
            "MIMO_BASE_URL", "https://token-plan-sgp.xiaomimimo.com/v1"
        )
        self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(min=1, max=20))
    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 2048,
        response_format: dict[str, Any] | None = None,
    ) -> Reply:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        resp = self._client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        u = resp.usage
        return Reply(
            content=msg.content or "",
            usage={
                "prompt_tokens": u.prompt_tokens,
                "completion_tokens": u.completion_tokens,
                "total_tokens": u.total_tokens,
            },
            model=resp.model,
            reasoning=getattr(msg, "reasoning_content", "") or "",
        )

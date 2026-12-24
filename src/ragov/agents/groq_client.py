from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from dotenv import dotenv_values

REPO = Path(__file__).resolve().parents[3]
# Planners need reliable tool calls. The verifier is a separate safety model, so that the planner's
# blind spots are not repeated by the model that checks it.
PLANNERS = ("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b")
VERIFIER = "openai/gpt-oss-safeguard-20b"


class QuotaExhausted(RuntimeError):
    """The daily request quota of a model is used up; continue later from the cache."""


class UnusableOutput(RuntimeError):
    """The model kept producing output that Groq cannot parse. This ends the incident, not the run."""


@dataclass(frozen=True)
class Reply:
    content: str
    tool_calls: tuple[Mapping[str, Any], ...]  # {"id", "name", "arguments": str}
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    cached: bool = False


def _seconds(text: str | None) -> float:
    """Turn Groq's reset times such as 14m24s or 387ms into seconds."""
    units = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
    return sum(float(n) * units[u] for n, u in re.findall(r"([\d.]+)(ms|h|m|s)", text or ""))


@dataclass
class _Limits:
    """What the last response said about one model's remaining quota."""

    tokens_left: float = float("inf")
    tokens_reset: float = 0.0
    requests_left: float = float("inf")
    last_call: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)


class GroqChat:
    """Chat client that respects the rate limits and never repeats a finished call.

    Uses one key on purpose. Groq applies limits per organisation, and its usage policy forbids
    getting round them with several accounts.
    """

    def __init__(self, cache: Path, max_requests: Mapping[str, int] | None = None,
                 min_interval: Mapping[str, float] | None = None):
        from groq import Groq

        self._client = Groq(api_key=dotenv_values(REPO / ".env")["GROQ_API_KEY"], max_retries=0,
                            timeout=60)
        self._cache_file, self._write = cache, threading.Lock()
        cache.parent.mkdir(parents=True, exist_ok=True)
        lines = cache.read_text().splitlines() if cache.exists() else []
        self._cache = {row["key"]: row["reply"] for row in map(json.loads, lines)}
        self.max_requests = dict(max_requests or {})
        self.min_interval = {VERIFIER: 21.0, **(min_interval or {})}
        self.used: dict[str, int] = {}
        self._limits: dict[str, _Limits] = {}

    def chat(self, model: str, messages: Sequence[Mapping[str, Any]], *,
             tools: Sequence[Mapping[str, Any]] = (), max_tokens: int = 800, sample: int = 0,
             json_mode: bool = False) -> Reply:
        """One completion. `sample` separates repeated runs of the same conversation."""
        request: dict[str, Any] = {"model": model, "messages": list(messages), "temperature": 0.0,
                                   "max_completion_tokens": max_tokens, "seed": sample}
        if tools:
            request["tools"] = list(tools)
        if json_mode:
            request["response_format"] = {"type": "json_object"}
        if model.startswith("openai/"):
            request["reasoning_effort"] = "low"
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        if key in self._cache:
            stored = self._cache[key]
            return Reply(**{**stored, "tool_calls": tuple(stored["tool_calls"]), "cached": True})
        reply = self._send(model, request)
        with self._write, self._cache_file.open("a") as file:
            row = {"content": reply.content, "tool_calls": list(reply.tool_calls),
                   "prompt_tokens": reply.prompt_tokens,
                   "completion_tokens": reply.completion_tokens, "seconds": reply.seconds}
            self._cache[key] = row
            file.write(json.dumps({"key": key, "model": model, "reply": row}) + "\n")
        return reply

    def _send(self, model: str, request: Mapping[str, Any]) -> Reply:
        from groq import APIConnectionError, APIStatusError, InternalServerError, RateLimitError

        limits = self._limits.setdefault(model, _Limits())
        with limits.lock:
            for attempt in range(6):
                if self.used.get(model, 0) >= self.max_requests.get(model, 10**9):
                    raise QuotaExhausted(f"{model}: reached the request limit set for this run")
                self._wait(model, limits, request)
                started = time.monotonic()
                self.used[model] = self.used.get(model, 0) + 1
                try:
                    raw = self._client.chat.completions.with_raw_response.create(**request)
                except RateLimitError as error:
                    pause = float(error.response.headers.get("retry-after", 20))
                    if pause > 120:
                        raise QuotaExhausted(f"{model}: daily quota used, next slot in {pause:.0f}s")
                    time.sleep(pause + 1)
                    continue
                except (APIConnectionError, InternalServerError):
                    time.sleep(5 * (attempt + 1))
                    continue
                except APIStatusError as error:
                    if not any(m in str(error) for m in ("tool_use_failed", "Parsing failed")):
                        raise
                    if attempt >= 2:
                        raise UnusableOutput(f"{model}: output could not be parsed three times")
                    # The model wrote a malformed call. At temperature 0 it would do so again.
                    request = {**request, "seed": request["seed"] + 1000 + attempt, "temperature": 0.4}
                    continue
                self._note(limits, raw.headers)
                parsed = raw.parse()
                message = parsed.choices[0].message
                calls = tuple({"id": c.id, "name": c.function.name,
                               "arguments": c.function.arguments} for c in message.tool_calls or [])
                return Reply(message.content or "", calls, parsed.usage.prompt_tokens,
                             parsed.usage.completion_tokens, time.monotonic() - started)
        raise RuntimeError(f"{model}: no answer after several attempts")

    def _wait(self, model: str, limits: _Limits, request: Mapping[str, Any]) -> None:
        """Pause until the per-minute request and token limits allow this call."""
        need = len(json.dumps(request)) / 3.5 + request["max_completion_tokens"]
        now = time.monotonic()
        ready = limits.last_call + self.min_interval.get(model, 6.5)
        if limits.tokens_left < need:
            ready = max(ready, limits.tokens_reset)
        if ready > now:
            time.sleep(min(ready - now, 65))
        limits.last_call = time.monotonic()

    @staticmethod
    def _note(limits: _Limits, headers: Mapping[str, str]) -> None:
        limits.tokens_left = float(headers.get("x-ratelimit-remaining-tokens", "inf"))
        limits.tokens_reset = time.monotonic() + _seconds(headers.get("x-ratelimit-reset-tokens"))
        limits.requests_left = float(headers.get("x-ratelimit-remaining-requests", "inf"))

    def remaining(self, model: str) -> float:
        """Requests left today, as of the last response. Infinite before the first call."""
        return self._limits.setdefault(model, _Limits()).requests_left

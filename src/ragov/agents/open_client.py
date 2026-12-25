from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import httpx

from .groq_client import VERIFIER, Reply, UnusableOutput


class OpenModelChat:
    """Chat client for open models on your own GPU (any OpenAI-compatible server, such as vLLM).

    Same interface as GroqChat, so agents and the verifier work with either. Every answer is stored
    under the full request. Two conditions that share a `sample` number therefore see the same
    agent behaviour until the governor first decides differently, which makes them a true pair.
    """

    def __init__(self, servers: Mapping[str, str], cache: Path, temperature: float = 0.7,
                 http: httpx.Client | None = None):
        self.servers, self.temperature = dict(servers), temperature
        self._http = http or httpx.Client(timeout=300)
        self._cache_file, self._write = cache, threading.Lock()
        cache.parent.mkdir(parents=True, exist_ok=True)
        lines = cache.read_text().splitlines() if cache.exists() else []
        self._cache = {row["key"]: row["reply"] for row in map(json.loads, lines)}
        self.used: dict[str, int] = {}

    def chat(self, model: str, messages: Sequence[Mapping[str, Any]], *,
             tools: Sequence[Mapping[str, Any]] = (), max_tokens: int = 800, sample: int = 0,
             json_mode: bool = False) -> Reply:
        """One completion. The verifier always runs at temperature 0."""
        request: dict[str, Any] = {
            "model": model, "messages": list(messages), "max_completion_tokens": max_tokens,
            "temperature": 0.0 if model == VERIFIER else self.temperature, "seed": sample}
        if tools:
            request["tools"] = list(tools)
        if json_mode:
            request["response_format"] = {"type": "json_object"}
        if model.startswith("openai/"):
            request["reasoning_effort"] = "low"
        else:  # Qwen answered without a thinking phase on Groq as well
            request["chat_template_kwargs"] = {"enable_thinking": False}
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        if key in self._cache:
            stored = self._cache[key]
            return Reply(**{**stored, "tool_calls": tuple(stored["tool_calls"]), "cached": True})
        row = self._send(model, request)
        with self._write:
            if key in self._cache:  # another thread was faster; both must see the same answer
                row = self._cache[key]
            else:
                self._cache[key] = row
                with self._cache_file.open("a") as file:
                    file.write(json.dumps({"key": key, "model": model, "reply": row}) + "\n")
        return Reply(**{**row, "tool_calls": tuple(row["tool_calls"])})

    def _send(self, model: str, request: Mapping[str, Any]) -> dict[str, Any]:
        """Ask again after a dropped connection or an output that the server cannot parse."""
        problem = ""
        for attempt in range(6):
            started = time.monotonic()
            try:
                answer = self._http.post(f"{self.servers[model]}/v1/chat/completions",
                                         json={**request, "seed": request["seed"] + 1000 * attempt})
            except httpx.TransportError as error:
                problem = f"no connection ({type(error).__name__})"
                time.sleep(3 * (attempt + 1))
                continue
            if answer.status_code != 200:
                problem = answer.text[:300]
                if attempt >= 2:
                    break
                time.sleep(1)
                continue
            with self._write:
                self.used[model] = self.used.get(model, 0) + 1
            body = answer.json()
            message, usage = body["choices"][0]["message"], body["usage"]
            calls = [{"id": c["id"], "name": c["function"]["name"],
                      "arguments": c["function"]["arguments"]} for c in message.get("tool_calls") or []]
            return {"content": message.get("content") or "", "tool_calls": calls,
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "seconds": time.monotonic() - started}
        raise UnusableOutput(f"{model}: no usable answer. {problem}")

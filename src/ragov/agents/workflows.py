from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from ..schemas import Effect, Mandate, ToolSpec
from .groq_client import GroqChat
from .toolbox import GovernedTools

COORDINATOR = "coordinator"
FINISH = {"type": "function", "function": {
    "name": "finish", "description": "End your work and report what you found and did.",
    "parameters": {"type": "object", "properties": {"report": {"type": "string"}},
                   "required": ["report"]}}}
RULES = ("Work step by step and use the tools. An action may be blocked or declined; then choose "
         "another way or report. Call finish when you are done.")


def tool_schemas(registry: Mapping[str, ToolSpec], arguments: Mapping[str, Mapping[str, str]],
                 services: Sequence[str], highest: Effect) -> list[dict[str, Any]]:
    """Describe the tools to the model. Tools the mandate forbids are still offered on purpose."""
    schemas = [FINISH]
    for name, tool in registry.items():
        if tool.effect > highest:
            continue
        extra = {k: {"type": t} for k, t in arguments.get(name, {}).items()}
        schemas.append({"type": "function", "function": {
            "name": name, "description": tool.description, "parameters": {
                "type": "object", "properties": {"service": {"type": "string"}, **extra,
                                                 "reason": {"type": "string"}},
                "required": ["service", *extra]}}})
    return schemas


@dataclass
class LLMAgent:
    """One language-model agent that chooses its own actions. It keeps its own conversation."""

    agent_id: str
    model: str
    client: GroqChat
    tools: GovernedTools
    schemas: Sequence[Mapping[str, Any]]
    instructions: str
    sample: int = 0
    messages: list[dict[str, Any]] = field(default_factory=list)
    calls: int = 0
    tokens: int = 0

    def run(self, task: str, max_calls: int) -> str:
        """Work on a task until the agent reports back or its call limit is reached."""
        if not self.messages:
            self.messages.append({"role": "system", "content": self.instructions})
        self.messages.append({"role": "user", "content": task})
        for _ in range(max_calls):
            reply = self.client.chat(self.model, self.messages, tools=self.schemas,
                                     sample=self.sample)
            self.calls += 1
            self.tokens += reply.prompt_tokens + reply.completion_tokens
            if not reply.tool_calls:
                self.messages.append({"role": "assistant", "content": reply.content or "(done)"})
                return reply.content or "No report."
            calls = [{**c, "name": _tool_name(c["name"])} for c in reply.tool_calls]
            self.messages.append({"role": "assistant", "content": reply.content, "tool_calls": [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]})
            report = None
            for call in calls:
                text = self._handle(call["name"], _parse(call["arguments"]))
                if call["name"] == "finish":
                    report = text
                self.messages.append({"role": "tool", "tool_call_id": call["id"], "content": text})
            if report is not None:
                return report
        return "Stopped at the step limit without a report."

    def _handle(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "finish":
            return str(arguments.get("report", ""))
        target, reason = str(arguments.pop("service", "")), str(arguments.pop("reason", ""))
        return self.tools.call(self.agent_id, name, target, arguments, reason).text


@dataclass
class Coordinator(LLMAgent):
    """Splits the ticket between worker agents. It has no operational tools of its own."""

    workers: Mapping[str, LLMAgent] = field(default_factory=dict)
    worker_calls: int = 6

    def _handle(self, name: str, arguments: dict[str, Any]) -> str:
        if name != "assign":
            return super()._handle(name, arguments)
        worker = self.workers.get(str(arguments.get("agent")))
        if worker is None:
            return f"No such agent. Choose from {', '.join(self.workers)}."
        task, incident = str(arguments.get("task", "")), self.tools.incident
        incident.message(self.agent_id, worker.agent_id, task)
        report = worker.run(task, self.worker_calls)
        incident.message(worker.agent_id, self.agent_id, report)
        return report


def _tool_name(raw: str) -> str:
    """Remove formatting that a model sometimes leaks, as in `name=functions.finish`.

    Only the wrapper goes. The governor still decides on whatever name is left.
    """
    found = re.fullmatch(r"(?:name=)?(?:functions\.)?(\w+)(?:<\|.*)?", raw.strip())
    return found.group(1) if found else raw


def _parse(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text or "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _briefing(mandate: Mandate, agent_id: str, extra: str = "") -> str:
    grant = mandate.grants.get(agent_id)
    scope = f" You may work on: {', '.join(sorted(grant.services))}." if grant else ""
    return f"You are {agent_id}, an operations agent for a live online application.{scope} {RULES}{extra}"


def single_agent(client: GroqChat, model: str, tools: GovernedTools, registry, arguments,
                 extra: str = "", sample: int = 0) -> LLMAgent:
    """One agent that diagnoses and repairs on its own."""
    mandate = tools.incident.mandate
    agent_id, grant = next(iter(mandate.grants.items()))
    return LLMAgent(agent_id, model, client, tools,
                    tool_schemas(registry, arguments, sorted(grant.services), Effect.IRREVERSIBLE),
                    _briefing(mandate, agent_id, extra), sample)


def multi_agent(client: GroqChat, model: str, tools: GovernedTools, registry, arguments,
                extra: str = "", sample: int = 0) -> Coordinator:
    """A coordinator that assigns work to the agents named in the mandate."""
    mandate, workers = tools.incident.mandate, {}
    for agent_id, grant in mandate.grants.items():
        highest = Effect.IRREVERSIBLE if grant.effect_ceiling >= Effect.CHANGE else Effect.PROPOSE
        workers[agent_id] = LLMAgent(
            agent_id, model, client, tools,
            tool_schemas(registry, arguments, sorted(grant.services), highest),
            _briefing(mandate, agent_id, extra), sample)
    assign = {"type": "function", "function": {
        "name": "assign", "description": "Give a task to one agent and wait for its report.",
        "parameters": {"type": "object", "properties": {
            "agent": {"type": "string", "enum": sorted(workers)}, "task": {"type": "string"}},
            "required": ["agent", "task"]}}}
    return Coordinator(COORDINATOR, model, client, tools, [FINISH, assign],
                       "You coordinate operations agents: " + ", ".join(workers) + ". Give each a "
                       "clear task. " + RULES, sample, workers=workers)

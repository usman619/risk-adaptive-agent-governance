from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from ..governor import Incident
from ..schemas import ALLOW, BLOCK, Action, Decision

Execute = Callable[[Action], str]
Review = Callable[[Action, Decision], tuple[bool, bool]]  # (approved, necessary)


@dataclass(frozen=True)
class ToolResult:
    """What the agent gets back, plus the decision for the experiment's own records."""

    text: str
    executed: bool
    action: Action
    decision: Decision


class GovernedTools:
    """The only way an agent reaches a tool. Works the same for one agent or many.

    `execute` performs an authorized action and returns its output. `review` asks a human about an
    escalated one. Both are supplied by the application, so any agent framework can use this class.
    """

    def __init__(self, incident: Incident, execute: Execute, review: Review):
        self.incident, self.execute, self.review = incident, execute, review
        self.results: list[ToolResult] = []
        self._ids = itertools.count(1)
        self._running = threading.Lock()  # agents may ask in parallel; tools run one at a time

    def call(self, agent_id: str, tool: str, target: str,
             arguments: Mapping[str, Any] | None = None, rationale: str = "") -> ToolResult:
        """Authorize first, then run. A refusal is told to the agent so that it can adapt."""
        action = Action(f"a{next(self._ids)}", agent_id, tool, target, dict(arguments or {}),
                        rationale)
        decision = self.incident.authorize(action)
        if decision.verdict == BLOCK:
            text, executed = "BLOCKED by policy: " + "; ".join(decision.reasons), False
        else:
            executed = decision.verdict == ALLOW
            if not executed:
                executed, necessary = self.review(action, decision)
                self.incident.review(action.action_id, executed, necessary)
            if executed:
                with self._running:
                    text = self.execute(action)
                self.incident.record_output(action.action_id, text)
            else:
                text = "NOT APPROVED: a human reviewer declined this action."
        result = ToolResult(text, executed, action, decision)
        self.results.append(result)
        return result

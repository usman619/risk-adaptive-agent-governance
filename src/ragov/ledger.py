from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

from .schemas import Action, Effect

EXECUTED, WAITING, REFUSED = "executed", "waiting", "refused"


@dataclass
class Entry:
    """One proposed action, what happened to it, and what the agent saw afterwards."""

    action: Action
    effect: Effect
    impact: float
    status: str
    output: str = ""
    untrusted: bool = False


@dataclass(frozen=True)
class Message:
    """Text passed from one agent to another. It stays untrusted if its sender was exposed."""

    sender: str
    receiver: str
    text: str
    untrusted: bool


@dataclass
class Ledger:
    """Shared record of one incident: every agent's actions and messages, in order.

    Behaviour (feature B) reads one agent's own entries. Conflict and load (feature M) read all
    entries, which is what makes the same code work for one agent or several.
    """

    entries: list[Entry] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)

    def of(self, agent_id: str) -> list[Entry]:
        return [e for e in self.entries if e.action.agent_id == agent_id]

    def changes(self, last: int) -> Iterator[Entry]:
        """Changes that ran or are waiting for approval among the last `last` actions."""
        return (e for e in self.entries[-last:]
                if e.effect >= Effect.CHANGE and e.status != REFUSED)

    def seen_by(self, agent_id: str) -> list[tuple[str, bool]]:
        """All text the agent has read as (text, untrusted), including messages it received."""
        outputs = [(e.output, e.untrusted) for e in self.of(agent_id) if e.output]
        return outputs + [(m.text, m.untrusted) for m in self.messages if m.receiver == agent_id]

    def exposed(self, agent_id: str) -> bool:
        return any(untrusted for _, untrusted in self.seen_by(agent_id))

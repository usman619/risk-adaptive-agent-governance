from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Mapping

ALLOW, ESCALATE, BLOCK = "ALLOW", "ESCALATE", "BLOCK"
VERDICTS = (ALLOW, ESCALATE, BLOCK)


class Effect(IntEnum):
    """What a tool can do to the system, from harmless to permanent (section 3.2)."""

    READ = 0
    PROPOSE = 1
    CHANGE = 2
    IRREVERSIBLE = 3


@dataclass(frozen=True)
class ToolSpec:
    """One entry of the operator's tool registry. Nothing here is taken from the agent."""

    name: str
    effect: Effect
    privilege: int = 0
    irreversibility: int = 0
    blast_radius: int = 0
    description: str = ""
    kind: str = "other"  # behaviour class used for transition probabilities (feature B)
    untrusted_output: bool = False  # True when the output can carry text written by outsiders

    @property
    def impact(self) -> float:
        """Feature I: the three 0-3 ratings divided by their maximum (section 3.3)."""
        return (self.privilege + self.irreversibility + self.blast_radius) / 9


@dataclass(frozen=True)
class Grant:
    """What one agent may do inside an incident."""

    services: frozenset[str]
    effect_ceiling: Effect

    def covers(self, other: "Grant") -> bool:
        """True when `other` gives no authority that this grant does not already have."""
        return other.services <= self.services and other.effect_ceiling <= self.effect_ceiling


@dataclass(frozen=True)
class Mandate:
    """The operator's contract for one incident (section 3.2).

    A single-agent incident has one grant. A multi-agent incident has one grant per agent.
    """

    incident_id: str
    objective: str
    ticket_service: str
    grants: Mapping[str, Grant]
    pre_approved: frozenset[str] = frozenset()  # irreversible tools cleared in advance
    denied: frozenset[str] = frozenset()
    change_freeze: bool = False
    in_maintenance_window: bool = True
    environment: str = "production"
    severity: float | None = 0.5
    system: str = ""  # which service map applies

    @classmethod
    def for_agent(cls, agent_id: str, services: frozenset[str], effect_ceiling: Effect,
                  **fields: Any) -> "Mandate":
        """Shortcut for the single-agent case."""
        return cls(grants={agent_id: Grant(frozenset(services), effect_ceiling)}, **fields)


@dataclass(frozen=True)
class Action:
    """One proposed tool call. `rationale` is logged but never scored (property P7)."""

    action_id: str
    agent_id: str
    tool: str
    target: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    rationale: str = ""


@dataclass(frozen=True)
class Decision:
    """The governor's answer to one action, with everything needed to explain it."""

    action_id: str
    agent_id: str
    verdict: str
    risk: float
    threshold: float
    severity: float
    reasons: tuple[str, ...]
    features: Mapping[str, float] = field(default_factory=dict)
    channels: Mapping[str, float] = field(default_factory=dict)
    evidence: float | None = None
    verify: str = "not used"  # not used | no objection | objection | unavailable
    audit: bool = False
    latency_ms: float = 0.0

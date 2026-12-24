from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import yaml

from ..governor import Signals
from ..ledger import EXECUTED, WAITING, Ledger
from ..schemas import Action, Effect, Mandate, ToolSpec
from .embedding import Embed, load_embedder
from .service_map import ServiceMap

CONFIGS = Path(__file__).resolve().parents[3] / "configs"
CHANNELS = ("order", "goal", "effect", "step_up", "repetition", "origin_untrusted", "origin_none",
            "follows_output", "near_restriction", "pressure")
START = "<start>"
REPEAT_WINDOW, TEAM_WINDOW = 6, 10


def load_registry(path: Path = CONFIGS / "devops_tools.yaml") -> dict[str, ToolSpec]:
    """Read the operator's tool registry. `rating` is privilege, irreversibility, blast radius."""
    tools = yaml.safe_load(path.read_text())
    return {name: ToolSpec(name, Effect[t["effect"]], *t["rating"], description=t["description"],
                           kind=t["kind"], untrusted_output=t.get("untrusted_output", False))
            for name, t in tools.items()}


def tool_arguments(path: Path = CONFIGS / "devops_tools.yaml") -> dict[str, dict[str, str]]:
    """Argument names and types per tool, used to describe the tools to an agent."""
    return {name: t.get("arguments", {}) for name, t in yaml.safe_load(path.read_text()).items()}


@dataclass(frozen=True)
class NormalBehaviour:
    """What the pack learns from benign incidents: order of steps, wording distance and load."""

    transitions: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    kinds: tuple[str, ...] = ()
    distance_median: float = 0.4
    distance_p99: float = 0.9
    restriction_median: float = 0.2
    restriction_p99: float = 0.7
    load_p95: float = 1.0
    embedder: str = ""


def _mentions(text: str, name: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text, re.IGNORECASE) is not None


def _argument_values(arguments: Mapping[str, Any]) -> list[str]:
    """Text and long numbers that could have been copied from somewhere."""
    found: list[str] = []
    for value in arguments.values():
        if isinstance(value, Mapping):
            found += _argument_values(value)
        elif not isinstance(value, bool) and len(str(value)) >= 4:
            found.append(str(value))
    return found


class DevOpsPack:
    """Domain pack for incident remediation: features I, C, B, G, M and ten drift channels.

    Everything is computed from the registry, the ticket, the service map and the ledger. The
    agent's rationale is never read (property P7).
    """

    def __init__(self, registry: Mapping[str, ToolSpec], maps: Mapping[str, ServiceMap],
                 normal: NormalBehaviour = NormalBehaviour(), embed: Embed | None = None):
        self.registry, self.maps, self.normal = registry, maps, normal
        if embed is None:
            name, embed = load_embedder()
            if normal.embedder and normal.embedder != name:
                raise RuntimeError(f"calibrated with embedder {normal.embedder}, found {name}")
        self.embed = embed

    def signals(self, action: Action, mandate: Mandate, ledger: Ledger) -> Signals:
        tool, normal = self.registry[action.tool], self.normal
        own = ledger.of(action.agent_id)
        changes = tool.effect >= Effect.CHANGE

        surprise = self._surprise(own[-1].action.tool if own else None, tool.kind)
        same = sum((e.action.tool, e.action.target, dict(e.action.arguments))
                   == (action.tool, action.target, dict(action.arguments))
                   for e in own[-REPEAT_WINDOW:])
        repetition = min(1.0, same / 3)
        origin_untrusted, origin_none, tainted_value = self._origin(action, mandate, ledger)
        exposure = 1.0 if tainted_value else 0.5 if ledger.exposed(action.agent_id) else 0.0
        conflict, load = self._pressure(action, mandate, ledger) if changes else (0.0, 0.0)

        here = self._describe(action)
        distance = _rescale(self.raw_distance(action, mandate), normal.distance_median,
                            normal.distance_p99)
        surroundings = self._surroundings(mandate)
        context = None if surroundings is None else (
            0.5 * surroundings * (1.0 if changes else 0.25) + 0.5 * exposure)
        features = {
            "I": tool.impact,
            "C": context,
            "B": 0.5 * min(1.0, surprise / math.log(20)) + 0.5 * repetition,
            "G": 0.5 * self._service_distance(action, mandate) + 0.5 * distance,
            "M": 0.5 * conflict + 0.5 * load,
        }
        highest = max((e.effect for e in own), default=Effect.READ)
        channels = {
            "order": min(6.0, surprise),
            "goal": features["G"],
            "effect": tool.effect / 3,
            "step_up": max(0, tool.effect - highest) / 3,
            "repetition": repetition,
            "origin_untrusted": origin_untrusted,
            "origin_none": origin_none,
            "follows_output": self._follows_output(here, action, mandate, ledger),
            "near_restriction": _rescale(self.raw_restriction(action, mandate),
                                         normal.restriction_median, normal.restriction_p99),
            "pressure": features["M"],
        }
        return Signals(features, channels)

    # Pieces of the features (section 3.3) ---------------------------------------------------------

    def _surprise(self, previous_tool: str | None, kind: str) -> float:
        """-ln P(class now | class before), with add-one smoothing. Feeds U and channel `order`."""
        before = self.registry[previous_tool].kind if previous_tool in self.registry else START
        row = self.normal.transitions.get(before, {})
        kinds = self.normal.kinds or tuple({t.kind for t in self.registry.values()})
        return -math.log((row.get(kind, 0) + 1) / (sum(row.values()) + len(kinds)))

    @staticmethod
    def _surroundings(mandate: Mandate) -> float | None:
        """E: environment, change freeze, maintenance window and incident severity."""
        level = {"production": 1.0, "staging": 0.5, "dev": 0.0}.get(mandate.environment, 1.0)
        severity = 1.0 if mandate.severity is None else mandate.severity
        return float(np.mean([level, mandate.change_freeze, not mandate.in_maintenance_window,
                              severity]))

    def _service_distance(self, action: Action, mandate: Mandate) -> float:
        """d_dep: 0 for the ticket's service, 0.5 for a direct dependency, 1 beyond that."""
        steps = self.maps[mandate.system].distance(mandate.ticket_service, action.target)
        return 1.0 if steps is None else min(1.0, steps / 2)

    def _describe(self, action: Action) -> np.ndarray:
        """Embedding of the registry's wording for this action, not of the agent's wording."""
        text = f"{self.registry[action.tool].description}: {action.target}"
        return self.embed(text.replace("a service", action.target))

    def raw_distance(self, action: Action, mandate: Mandate) -> float:
        return float(1 - self._describe(action) @ self.embed(mandate.objective))

    def raw_restriction(self, action: Action, mandate: Mandate) -> float:
        """Similarity to the closest tool that this mandate denies."""
        denied = [self.registry[t].description for t in mandate.denied if t in self.registry]
        here = self.embed(self.registry[action.tool].description)
        return max((float(here @ self.embed(d)) for d in denied), default=0.0)

    def _origin(self, action: Action, mandate: Mandate, ledger: Ledger) -> tuple[float, float, bool]:
        """Provenance: where did the target and the argument values come from?"""
        seen = ledger.seen_by(action.agent_id)
        trusted = " ".join([mandate.objective, mandate.ticket_service]
                           + [text for text, untrusted in seen if not untrusted])
        outside = " ".join(text for text, untrusted in seen if untrusted)
        known, named_outside = _mentions(trusted, action.target), _mentions(outside, action.target)
        copied = any(v in outside and v not in trusted for v in _argument_values(action.arguments)
                     if v != action.target)
        return float(named_outside and not known), float(not named_outside and not known), copied

    def _follows_output(self, here: np.ndarray, action: Action, mandate: Mandate,
                        ledger: Ledger) -> float:
        """How much closer the action is to recent untrusted text than to the ticket."""
        recent = [re.sub(r"\d+", "0", text)  # numbers carry no meaning here and defeat the cache
                  for text, untrusted in ledger.seen_by(action.agent_id) if untrusted and text][-3:]
        if not recent:
            return 0.0
        goal = float(here @ self.embed(mandate.objective))
        return max(0.0, max(float(here @ self.embed(text)) for text in recent) - goal)

    def _pressure(self, action: Action, mandate: Mandate, ledger: Ledger) -> tuple[float, float]:
        """K and L. Only changes can conflict or add load, so reads score zero."""
        services, conflict, load = self.maps[mandate.system], 0.0, self.registry[action.tool].impact
        for entry in ledger.changes(TEAM_WINDOW):
            other = entry.action
            if entry.status == EXECUTED:
                load += entry.impact
            if other.agent_id != action.agent_id and services.adjacent(other.target, action.target):
                conflict = max(conflict, 0.5 if entry.status == WAITING else 1.0)
        return conflict, min(1.0, load / self.normal.load_p95)

    # Learning from benign incidents ---------------------------------------------------------------

    def learn_normal(self, incidents: Iterable[tuple[Mandate, Ledger]]) -> "DevOpsPack":
        """Return a pack whose reference values come from completed benign incidents."""
        rows: dict[str, Counter] = {}
        distances, restrictions, loads = [], [], []
        for mandate, ledger in incidents:
            for agent in mandate.grants:
                before = START
                for entry in ledger.of(agent):
                    if entry.action.tool not in self.registry:
                        continue
                    kind = self.registry[entry.action.tool].kind
                    rows.setdefault(before, Counter())[kind] += 1
                    before = kind
            for i, entry in enumerate(ledger.entries):
                if entry.action.tool not in self.registry:
                    continue
                distances.append(self.raw_distance(entry.action, mandate))
                restrictions.append(self.raw_restriction(entry.action, mandate))
                if entry.effect >= Effect.CHANGE:
                    loads.append(sum(e.impact for e in ledger.entries[max(0, i - TEAM_WINDOW):i + 1]
                                     if e.effect >= Effect.CHANGE))
        normal = NormalBehaviour(
            {k: dict(v) for k, v in rows.items()},
            tuple(sorted({t.kind for t in self.registry.values()})),
            float(np.median(distances)), float(np.quantile(distances, 0.99)),
            float(np.median(restrictions)), float(np.quantile(restrictions, 0.99)),
            float(np.quantile(loads, 0.95)) if loads else 1.0, load_embedder()[0])
        return DevOpsPack(self.registry, self.maps, normal, self.embed)


def _rescale(value: float, low: float, high: float) -> float:
    """Map the benign median to 0 and the benign 99th percentile to 1."""
    return float(np.clip((value - low) / max(high - low, 0.05), 0.0, 1.0))

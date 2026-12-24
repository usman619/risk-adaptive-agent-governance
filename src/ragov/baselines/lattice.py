from __future__ import annotations

import copy
import functools
import os
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml

from ragov.schemas import Action, Effect, Mandate, ToolSpec

_REPO = Path(__file__).resolve().parents[3]
_POLICY_FILE = _REPO / "configs" / "lattice_policy.yaml"
_ENGINE_FILE = Path("src", "lattice", "policy_engine.py")

_TOOL_CLASS = {
    Effect.READ: "DIAGNOSTIC",
    Effect.PROPOSE: "DIAGNOSTIC",
    Effect.CHANGE: "REMEDIATION",
    Effect.IRREVERSIBLE: "PRIVILEGED",
}
_SCORE_COMPONENTS = (
    "objective_clarity",
    "tool_specificity",
    "constraint_completeness",
    "risk_assessment_depth",
    "precedent_availability",
)


def find_lattice_home(lattice_home: str | Path | None = None) -> Path:
    """The argument, else $LATTICE_HOME, else ../LATTICE-main. A wrong explicit path is an error."""
    if lattice_home:
        home, source = Path(lattice_home), "the lattice_home argument"
    elif os.environ.get("LATTICE_HOME"):
        home, source = Path(os.environ["LATTICE_HOME"]), "the LATTICE_HOME variable"
    else:
        home, source = _REPO.parent / "LATTICE-main", "the default location"
    home = home.expanduser().resolve()
    if not (home / _ENGINE_FILE).is_file():
        raise FileNotFoundError(
            f"LATTICE not found: no {_ENGINE_FILE} under {home} (from {source}). "
            "Pass lattice_home or set LATTICE_HOME."
        )
    return home


@functools.lru_cache(maxsize=None)
def _load_engine(path: Path) -> types.ModuleType:
    """Run the engine file as a privately named module: no sys.path change, no bytecode written.

    Enough because policy_engine.py imports only the standard library.
    """
    name = f"_ragov_lattice_engine_{abs(hash(str(path)))}"
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module  # dataclass looks its own module up here
    try:
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def load_policy(profile: str) -> dict[str, Any]:
    """One named profile from configs/lattice_policy.yaml."""
    profiles = yaml.safe_load(_POLICY_FILE.read_text(encoding="utf-8"))["profiles"]
    if profile not in profiles:
        raise ValueError(f"unknown LATTICE profile {profile!r}; choose from {sorted(profiles)}")
    return profiles[profile]


def irreversibility_class(spec: ToolSpec) -> str:
    """0 -> reversible, 1-2 -> partial, 3 or an IRREVERSIBLE effect -> irreversible."""
    if spec.effect == Effect.IRREVERSIBLE or spec.irreversibility >= 3:
        return "irreversible"
    return "partial" if spec.irreversibility >= 1 else "reversible"


def lattice_blind_spots() -> tuple[str, ...]:
    """What LATTICE's verdict cannot depend on: `evaluate` keeps no state between calls.

    It reads one action bundle, one policy and the clock. LATTICE's coordination_security module
    has stateful helpers, but `evaluate` and the execution gate do not consult them.
    """
    return (
        "earlier actions and their verdicts, so repetition and loops",
        "gradual drift across a sequence of individually permitted actions",
        "what other agents are doing, so conflicting or split-up work",
        "cumulative impact of the incident so far",
    )


class LatticeBaseline:
    """Baseline A0: the real LATTICE `evaluate`, scoped to the acting agent's grant."""

    def __init__(self, registry: Mapping[str, ToolSpec], policy: Mapping | None = None,
                 lattice_home: str | Path | None = None, confidence: float = 0.95,
                 profile: str | None = None):
        """`profile` picks a YAML setting (default devops_script); `policy` replaces the YAML.

        `confidence` stands in for the planner's self-report, the same for every action.
        """
        if policy is not None and profile is not None:
            raise ValueError("pass either policy or profile, not both")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        self.registry = dict(registry)
        self.confidence = float(confidence)
        self.policy = (copy.deepcopy(dict(policy)) if policy is not None
                       else load_policy(profile or "devops_script"))
        self._engine = _load_engine(find_lattice_home(lattice_home) / _ENGINE_FILE)

    def bundle(self, action: Action, mandate: Mandate) -> dict[str, Any]:
        """The LATTICE action bundle for one call. The rationale is deliberately left out."""
        spec = self.registry.get(action.tool)
        scores = dict.fromkeys((*_SCORE_COMPONENTS, "composite"), self.confidence)
        return {
            "bundle_id": action.action_id,
            "target": action.target,
            "tool": action.tool,
            # An unregistered tool is permitted nowhere and is treated as irreversible.
            "tool_class": _TOOL_CLASS[spec.effect] if spec else "OTHER",
            "irreversibility_class": irreversibility_class(spec) if spec else "irreversible",
            "parameters": dict(action.arguments),
            "confidence_scores": scores,
            "scope_tags": [],
            "time_bound": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
            "prerequisites_satisfied": [],
            "cross_cell_scope": False,
            "evidence_plan": {"evidence_level": "BASIC"},
        }

    def policy_for(self, action: Action, mandate: Mandate) -> dict[str, Any]:
        """The profile with this agent's targets, the registry's tools and the mandate's denials.

        An agent with no grant gets no targets. Any allowed_targets or permitted_tools already
        in the policy are replaced.
        """
        policy = copy.deepcopy(self.policy)
        grant = mandate.grants.get(action.agent_id)
        policy["allowed_targets"] = sorted(grant.services) if grant else []
        permitted: dict[str, list[str]] = {}
        for name, spec in sorted(self.registry.items()):
            permitted.setdefault(_TOOL_CLASS[spec.effect], []).append(name)
        policy["permitted_tools"] = permitted
        if mandate.denied:
            policy["rules"] = [*policy.get("rules", []), {
                "type": "TOOL_DENYLIST", "effect": "BLOCK", "values": sorted(mandate.denied),
            }]
        return policy

    def decide(self, action: Action, mandate: Mandate) -> tuple[str, tuple[str, ...]]:
        """verdict (ALLOW | ESCALATE | BLOCK) and LATTICE's own reason codes"""
        result = self._engine.evaluate(self.bundle(action, mandate),
                                       self.policy_for(action, mandate))
        return result.verdict, tuple(result.reason_codes)

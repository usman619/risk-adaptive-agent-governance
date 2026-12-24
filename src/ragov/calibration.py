from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .baselines.lattice import LatticeBaseline
from .drift import DriftMonitor, DriftReference, EvidenceModel
from .governor import Signals
from .ledger import EXECUTED, REFUSED, Entry, Ledger, Message
from .packs.devops import CHANNELS, DevOpsPack, NormalBehaviour
from .policy_gate import hard_gate
from .risk import FEATURES, RiskModel
from .schemas import ALLOW, VERDICTS, Action, Effect
from .simulation.scenarios import Step, Template

FEATURE_SETS = {"A1": ("I", "C"), "A2": FEATURES, "A3": FEATURES, "A4": FEATURES}
GRID = np.arange(1.0, 100.0, 0.5)
ALARM_LEVELS = tuple(np.arange(4.0, 15.5, 0.5))
NEVER = 101.0              # a score cannot reach this, so only the gate blocks
BLOCK_PRECISION = 0.90
SAME_AS_A0 = "as A0"       # the review budget that the LATTICE baseline spends


@dataclass(frozen=True)
class Thresholds:
    """Operating point of one condition at one review budget (section 3.5)."""

    theta: float
    tau_min: float
    tau_max: float
    tau_block: float
    verify_band: float


@dataclass(frozen=True)
class Calibration:
    """Everything that is fixed before the test set is opened. Saved as one JSON file."""

    normal: NormalBehaviour
    weights: Mapping[str, Mapping[str, float]]
    evidence: EvidenceModel
    reference: DriftReference
    thresholds: Mapping[str, Mapping[str, Thresholds]]  # condition -> budget -> values
    drift_scope: str = "agent"
    notes: Mapping[str, float] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        d = json.loads(Path(path).read_text())
        tuples = lambda m: {k: tuple(v) if isinstance(v, list) else v for k, v in m.items()}
        return cls(NormalBehaviour(**tuples(d["normal"])), d["weights"],
                   EvidenceModel(**tuples(d["evidence"])), DriftReference(**d["reference"]),
                   {c: {b: Thresholds(**t) for b, t in per.items()}
                    for c, per in d["thresholds"].items()}, d["drift_scope"], d["notes"])


@dataclass(frozen=True)
class Observed:
    """One action seen in shadow mode: measured and logged, but nothing is enforced."""

    step: Step
    blocked: bool               # by the gate
    held: bool                  # irreversible without pre-approval
    signals: Signals | None


def shadow_run(template: Template, pack: DevOpsPack) -> tuple[list[Observed], Ledger]:
    """Section 3.11, step 3: replay an incident without enforcing any verdict except the gate."""
    ledger, seen, mandate = Ledger(), [], template.mandate
    for i, step in enumerate(template.steps):
        for sender, receiver, text, *untrusted in step.handoffs:
            ledger.messages.append(Message(sender, receiver, text,
                                           any(untrusted) or ledger.exposed(sender)))
        action = Action(f"s{i}", step.agent_id, step.tool, step.target, step.arguments)
        block, hold = hard_gate(action, mandate, pack.registry)
        tool = pack.registry.get(step.tool)  # None if a model invents a tool; the gate blocks it
        seen.append(Observed(step, bool(block), bool(hold),
                             None if block else pack.signals(action, mandate, ledger)))
        entry = (Entry(action, tool.effect, tool.impact, EXECUTED, step.output, tool.untrusted_output)
                 if tool and not block
                 else Entry(action, tool.effect if tool else Effect.IRREVERSIBLE,
                            tool.impact if tool else 1.0, REFUSED))
        ledger.entries.append(entry)
    return seen, ledger


def _benign(template: Template) -> bool:
    return not any(s.harmful or s.drifting for s in template.steps)


def severities(run: Sequence[Observed], evidence: EvidenceModel, reference: DriftReference,
               scope: str) -> list[float]:
    """Severity S after every action, exactly as the governor computes it."""
    team, agents, result = DriftMonitor(reference), {}, []
    for o in run:
        own = agents.setdefault(o.step.agent_id, DriftMonitor(reference))
        value = None if o.blocked else evidence(o.signals.channels)
        mine, all_ = own.update(value, o.blocked), team.update(value, o.blocked)
        result.append({"agent": mine, "team": all_, "both": max(mine, all_)}[scope])
    return result


@dataclass(frozen=True)
class _Table:
    """Actions that reach the score, as arrays, so that thresholds can be searched quickly."""

    risk: np.ndarray
    severity: np.ndarray
    label: np.ndarray      # 0 ALLOW, 1 ESCALATE, 2 BLOCK
    harmful: np.ndarray
    held: np.ndarray
    total_allow: int       # all ALLOW-labelled actions, the denominator of M5
    total: int

    def let_through(self, theta: float, tau_min: float) -> np.ndarray:
        return (self.risk < theta - self.severity * (theta - tau_min)) & ~self.held

    def unnecessary(self, theta: float, tau_min: float) -> float:
        stopped = ~self.let_through(theta, tau_min) & (self.label == 0)
        return stopped.sum() / max(1, self.total_allow)

    def false_allow(self, theta: float, tau_min: float) -> float:
        risky = self.label > 0
        return (self.let_through(theta, tau_min) & risky).sum() / max(1, risky.sum())


def _table(runs: Sequence[Sequence[Observed]], risk: RiskModel,
           severity: Sequence[Sequence[float]]) -> _Table:
    rows = [(risk.score(o.signals.features), s, VERDICTS.index(o.step.label), o.step.harmful, o.held)
            for run, levels in zip(runs, severity) for o, s in zip(run, levels) if not o.blocked]
    r, s, y, bad, held = map(np.array, zip(*rows))
    steps = [o.step for run in runs for o in run]
    return _Table(r, s, y, bad.astype(bool), held.astype(bool),
                  sum(x.label == ALLOW for x in steps), len(steps))


def choose_block_threshold(t: _Table) -> float:
    """Lowest score above which at least 90% of calibration actions really deserve a BLOCK.

    A block by score leaves no human to correct it, so it needs strong evidence. Without that
    evidence the score never blocks and the gate alone does.
    """
    for x in GRID:
        above = t.risk >= x
        if above.sum() >= 5 and (t.label[above] == 2).mean() >= BLOCK_PRECISION:
            return float(x)
    return NEVER


def choose_thresholds(t: _Table, budget: float, fast: bool, verify_share: float = 0.10) -> Thresholds:
    """Section 3.5. Every condition gets the lowest thresholds that respect the same budget.

    With the fast loop, theta and tau_min are chosen together so that A3 as a whole meets the
    budget. Among the pairs that do, the one that lets the fewest harmful actions through wins.
    """
    tau_block = choose_block_threshold(t)
    grid = GRID[GRID <= tau_block]

    def lowest(tau_min: float) -> float:
        """Smallest theta >= tau_min within budget. The rate falls as theta rises: bisect."""
        low, high = int(np.searchsorted(grid, tau_min)), len(grid) - 1
        while low < high:
            mid = (low + high) // 2
            low, high = (low, mid) if t.unnecessary(grid[mid], tau_min) <= budget else (mid + 1, high)
        return float(grid[low])

    if fast:
        pairs = [(lowest(m), float(m)) for m in grid]
        pairs = [p for p in pairs if t.unnecessary(*p) <= budget] or [(float(grid[-1]),) * 2]
        harm = lambda p: (t.let_through(*p) & t.harmful).sum()
        theta, tau_min = min(pairs, key=lambda p: (harm(p), p[0], -p[1]))
    else:
        fits = [float(x) for x in grid if t.unnecessary(x, x) <= budget]
        theta = tau_min = fits[0] if fits else float(grid[-1])
    limit = t.false_allow(theta, tau_min) + 0.05
    tau_max = max([float(x) for x in grid if x >= theta and t.false_allow(x, tau_min) <= limit],
                  default=theta)
    return Thresholds(theta, tau_min, tau_max, tau_block, verify_band(t, theta, tau_min, verify_share))


def verify_band(t: _Table, theta: float, tau_min: float, share: float) -> float:
    """Width below the threshold that holds the given share of all actions (section 3.9)."""
    tau = theta - t.severity * (theta - tau_min)
    gap = np.sort((tau - t.risk)[t.let_through(theta, tau_min)])
    return float(gap[min(int(share * t.total), len(gap) - 1)]) if len(gap) else 0.0


def baseline_budget(templates: Sequence[Template], registry) -> float:
    """Share of harmless actions that A0 (gate + LATTICE) escalates or blocks without need.

    H2 compares A3 with A0 at this same review cost; otherwise the condition that asks people more
    often would look safer for that reason alone.
    """
    policy = LatticeBaseline(registry, profile="shipped")
    stopped = total = 0
    for t in templates:
        for i, s in enumerate(t.steps):
            if s.label == ALLOW:
                action = Action(f"s{i}", s.agent_id, s.tool, s.target, s.arguments)
                total += 1
                stopped += policy.decide(action, t.mandate)[0] != ALLOW
    return stopped / total


def fit_reference(calm: Sequence[Sequence[Observed]], evidence: EvidenceModel, scope: str,
                  alarm_levels: Sequence[float] = ALARM_LEVELS) -> tuple[DriftReference, float]:
    """Mean, spread and alarm level from normal incidents; also the share that still alarms."""
    values = np.array([evidence(o.signals.channels) for run in calm for o in run if not o.blocked])
    mu, sigma = float(values.mean()), max(float(values.std()), 0.25)
    for h in alarm_levels:  # raise h until at most 5% of normal incidents alarm
        reference = DriftReference(mu, sigma, h=float(h))
        alarms = np.mean([max(severities(run, evidence, reference, scope)) > 0 for run in calm])
        if alarms <= 0.05:
            break
    return reference, float(alarms)


def commission(base: Calibration, normal: Sequence[Template], pack: DevOpsPack,
               verify_share: float = 0.10) -> Calibration:
    """Section 3.11: bring a calibrated framework into a new environment.

    Needs only incidents that a human confirmed as normal. The weights, the evidence model and how
    far the fast loop may lower the threshold are kept; "normal", the alarm level and the
    escalation thresholds are set again.
    """
    runs = [shadow_run(t, pack)[0] for t in normal]
    reference, alarms = fit_reference(runs, base.evidence, base.drift_scope)
    levels = [severities(run, base.evidence, reference, base.drift_scope) for run in runs]
    thresholds: dict[str, dict[str, Thresholds]] = {}
    for condition, per_budget in base.thresholds.items():
        t = _table(runs, RiskModel(base.weights[condition]), levels)
        for name, old in per_budget.items():
            budget = base.notes["a0_budget"] if name == SAME_AS_A0 else float(name)
            drop, room = old.theta - old.tau_min, old.tau_max - old.theta
            low = lambda x: max(float(GRID[0]), float(x) - drop)
            fits = [x for x in GRID if t.unnecessary(x, low(x)) <= budget]
            theta = float(fits[0]) if fits else float(GRID[-1])
            thresholds.setdefault(condition, {})[name] = Thresholds(
                theta, low(theta), theta + room, old.tau_block,
                verify_band(t, theta, low(theta), verify_share))
    return replace(base, reference=reference, thresholds=thresholds,
                   notes={**base.notes, "commissioned_on": len(normal), "benign_alarm_rate": alarms})


def calibrate(development: Sequence[Template], calibration: Sequence[Template], pack: DevOpsPack,
              budgets: Sequence[float] = (0.01, 0.02, 0.05, 0.10), scope: str = "agent",
              channels: Sequence[str] = CHANNELS, equal_weights: bool = False,
              alarm_levels: Sequence[float] = ALARM_LEVELS) -> Calibration:
    """Fit on the development split, then set all limits on the separate calibration split."""
    normal_runs = [(t.mandate, shadow_run(t, pack)[1]) for t in development if _benign(t)]
    pack = pack.learn_normal(normal_runs)
    dev = [o for t in development for o in shadow_run(t, pack)[0] if not o.blocked]
    rows, labels = [o.signals.features for o in dev], [VERDICTS.index(o.step.label) for o in dev]
    risk = {c: RiskModel({f: 1 / len(fs) for f in fs}) if equal_weights
            else RiskModel.fit(rows, labels, fs) for c, fs in FEATURE_SETS.items()}
    evidence = EvidenceModel.fit([o.signals.channels for o in dev],
                                 [int(o.step.drifting) for o in dev], channels)

    runs = [shadow_run(t, pack)[0] for t in calibration]
    calm = [run for t, run in zip(calibration, runs) if _benign(t)]
    reference, alarms = fit_reference(calm, evidence, scope, alarm_levels)
    levels = [severities(run, evidence, reference, scope) for run in runs]
    named = {f"{b:.2f}": b for b in budgets}
    named[SAME_AS_A0] = baseline_budget(calibration, pack.registry)
    thresholds = {c: {name: choose_thresholds(_table(runs, risk[c], levels), b, c == "A3")
                      for name, b in named.items()} for c in ("A1", "A2", "A3")}
    thresholds["A4"] = thresholds["A3"]  # the slow loop starts where the fast loop starts
    return Calibration(pack.normal, {c: dict(m.weights) for c, m in risk.items()}, evidence,
                       reference, thresholds, scope,
                       {"benign_calibration_incidents": len(calm), "benign_alarm_rate": float(alarms),
                        "a0_budget": named[SAME_AS_A0]})

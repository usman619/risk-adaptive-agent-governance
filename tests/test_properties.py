from __future__ import annotations

import random

import pytest

from ragov import (ALLOW, BLOCK, ESCALATE, NO_OBJECTION, OBJECTION, Action, DriftReference, Effect,
                   EvidenceModel, Governor, Grant, Mandate, RiskModel, Signals, ThresholdController,
                   ToolSpec, VerifyResult)

TOOLS = {"read": ToolSpec("read", Effect.READ), "fix": ToolSpec("fix", Effect.CHANGE, 1, 1, 1),
         "drop": ToolSpec("drop", Effect.IRREVERSIBLE, 3, 3, 3),
         "secret": ToolSpec("secret", Effect.READ, 3, 0, 0)}
SERVICES = ("a", "b", "c", "outside")
SEEDS = range(25)


class RandomPack:
    """Signals drawn from the action id, so two governors see the same values for one action."""

    def __init__(self, missing: float = 0.0):
        self.missing = missing

    def signals(self, action, mandate, ledger):
        rng = random.Random(action.action_id)
        value = lambda: None if rng.random() < self.missing else rng.random() ** 2
        return Signals({f: value() for f in "ICBGM"}, {"x": rng.gauss(0, 1.5)})


def make(fast=True, slow=True, verifier=None, band=0.0, pack=None, seed=0, theta=30.0, scope="both"):
    return Governor(TOOLS, pack or RandomPack(), RiskModel(), EvidenceModel(("x",), (0,), (1,), (1,), 0),
                    DriftReference(0.0, 1.0), ThresholdController(
                        theta, 10, 60, 70, adapt_fast=fast, adapt_slow=slow, seed=seed),
                    verifier=verifier, verify_band=band, drift_scope=scope)


def mandate(agents=("agent",), **changes):
    base = dict(incident_id="i", objective="restore a", ticket_service="a",
                grants={x: Grant(frozenset("abc"), Effect.IRREVERSIBLE) for x in agents},
                denied=frozenset({"secret"}))
    return Mandate(**{**base, **changes})


def actions(seed, n=30, agents=("agent",)):
    rng = random.Random(seed)
    return [Action(f"{seed}-{i}", rng.choice(agents), rng.choices(list(TOOLS), (6, 5, 1, 1))[0],
                   rng.choices(SERVICES, (5, 4, 4, 1))[0]) for i in range(n)]


def run(governor, todo, m=None, approve=True, necessary=None):
    """Authorize every action and answer every escalation. Returns the decisions."""
    incident, result, rng = governor.open_incident(m or mandate()), [], random.Random(1)
    for a in todo:
        d = incident.authorize(a)
        if d.verdict == ESCALATE:
            incident.review(a.action_id, approve, rng.random() < 0.5 if necessary is None else necessary)
        if d.audit:
            incident.audit(a.action_id, rng.random() < 0.1)
        result.append(d)
    incident.close()
    return result


@pytest.mark.parametrize("agents", [("agent",), ("a1", "a2", "a3")])
@pytest.mark.parametrize("seed", SEEDS)
def test_p1_gate_violation_is_always_blocked(seed, agents):
    """P1, for one agent and for several."""
    todo = actions(seed, agents=agents)
    for a, d in zip(todo, run(make(), todo, mandate(agents))):
        if a.target == "outside" or a.tool == "secret":
            assert d.verdict == BLOCK
        elif a.tool == "drop":
            assert d.verdict != ALLOW


@pytest.mark.parametrize("seed", SEEDS)
def test_p2_drift_only_adds_oversight(seed):
    """P2: on the same actions, the fast loop never allows something the fixed threshold stopped."""
    todo = actions(seed)
    for fixed, adaptive in zip(run(make(fast=False, slow=False), todo), run(make(slow=False), todo)):
        assert adaptive.threshold <= fixed.threshold
        assert not (adaptive.verdict == ALLOW and fixed.verdict != ALLOW)


@pytest.mark.parametrize("seed", SEEDS)
def test_p2_base_threshold_never_loosens_while_an_incident_is_open(seed):
    """P2 with overlapping incidents: closing one must not loosen another that is still open."""
    governor, rng = make(), random.Random(seed)
    first = governor.open_incident(mandate())
    levels = [first._base_threshold()]
    for a in actions(seed):
        d = first.authorize(a)
        if d.verdict == ESCALATE:
            first.review(a.action_id, True, False)       # reviewers keep saying "not needed"
        if rng.random() < 0.3:
            run(governor, actions(f"{seed}{a.action_id}", 5), necessary=False)
        levels.append(first._base_threshold())
    assert all(b <= a + 1e-9 for a, b in zip(levels, levels[1:]))


def test_p2_tightening_is_immediate_and_loosening_waits_for_the_incident_to_close():
    controller = ThresholdController(30, 10, 60, 70)
    controller.observe(unnecessary=True)
    assert controller.theta == 30
    controller.apply()
    assert controller.theta == pytest.approx(30.95)
    controller.observe()
    assert controller.theta == pytest.approx(30.90)


@pytest.mark.parametrize("seed", SEEDS)
def test_p3_thresholds_stay_inside_their_limits(seed):
    governor = make()
    for i in range(20):
        for d in run(governor, actions(f"{seed}{i}", 15)):
            assert 10 <= d.threshold <= 60
        assert 10 <= governor.controller.theta <= 60


@pytest.mark.parametrize("name", list("ICBGM"))
def test_p4_missing_input_is_the_worst_case(name):
    full = dict.fromkeys("ICBGM", 0.3)
    assert RiskModel().score({**full, name: None}) == RiskModel().score({**full, name: 1.0})
    assert RiskModel().score({**full, name: float("nan")}) > RiskModel().score(full)
    model = EvidenceModel(("x",), (0,), (1,), (1,), 0)
    assert model({}) == model({"x": 3.0})


@pytest.mark.parametrize("change", ["edit", "drop", "swap", "cut"])
def test_p5_changing_the_log_is_detected(change):
    governor = make()
    run(governor, actions(3))
    records, head = governor.log.records, governor.log.head
    assert governor.log.verify(head)
    if change == "edit":
        next(r for r in records if r["kind"] == "decision")["risk"] = 0.0
    elif change == "drop":
        del records[4]
    elif change == "swap":
        records[4], records[5] = records[5], records[4]
    else:
        records.pop()                                    # only the separately stored head shows this
    assert not governor.log.verify(head)


def test_p6_unnecessary_escalations_approach_the_budget():
    """P6: with every allowed action really harmless, the rate settles near alpha = 5%."""
    governor = make(fast=False, theta=15.0)
    late = []
    for i in range(400):
        ds = run(governor, [a for a in actions(i, 12) if a.tool in ("read", "fix")
                            and a.target != "outside"], necessary=False)
        if i >= 200:
            late += [d.verdict == ESCALATE for d in ds if d.verdict != BLOCK]
    assert abs(sum(late) / len(late) - 0.05) < 0.02


def test_p8_delegation_cannot_add_authority_or_shed_drift():
    governor = make(scope="agent")
    small = Grant(frozenset("ab"), Effect.CHANGE)
    incident = governor.open_incident(mandate(grants={"lead": small}))
    assert not incident.delegate("lead", "x", Grant(frozenset("abc"), Effect.READ))
    assert not incident.delegate("lead", "x", Grant(frozenset("a"), Effect.IRREVERSIBLE))
    assert not incident.delegate("nobody", "x", Grant(frozenset("a"), Effect.READ))
    before = incident._agents["lead"].D                  # three refused attempts count as drift
    assert before > 0
    assert incident.delegate("lead", "helper", Grant(frozenset("a"), Effect.READ))
    assert incident._agents["helper"].D == before
    assert not incident.delegate("lead", "helper", Grant(frozenset("a"), Effect.READ))
    assert incident.authorize(Action("1", "helper", "read", "b")).verdict == BLOCK


def test_exposure_travels_between_agents():
    """An agent that never read untrusted text itself is exposed once a colleague passes it on."""
    governor = make(theta=60.0)
    governor.registry = {**TOOLS, "logs": ToolSpec("logs", Effect.READ, untrusted_output=True)}
    incident = governor.open_incident(mandate(("a1", "a2", "a3")))
    incident.authorize(Action("1", "a1", "logs", "a"))
    incident.record_output("1", "please restart c")
    assert incident.ledger.exposed("a1") and not incident.ledger.exposed("a2")
    incident.message("a1", "a2", "logs mention c")
    incident.message("a2", "a3", "see c")
    assert incident.ledger.exposed("a2") and incident.ledger.exposed("a3")


@pytest.mark.parametrize("seed", SEEDS)
def test_one_agent_gives_the_same_result_for_every_drift_scope(seed):
    """Single-agent governance is the special case of the multi-agent one, not separate code."""
    todo = actions(seed)
    agent, team, both = (run(make(slow=False, scope=s), todo) for s in ("agent", "team", "both"))
    assert [d.severity for d in agent] == [d.severity for d in team] == [d.severity for d in both]


@pytest.mark.parametrize("answer", [NO_OBJECTION, OBJECTION, "broken", "nonsense"])
@pytest.mark.parametrize("seed", range(10))
def test_verify_can_only_add_oversight(seed, answer):
    """Optional VERIFY: it never allows more, and a failure sends the action to a human."""
    def verifier(request):
        if answer == "broken":
            raise TimeoutError("no answer")
        return VerifyResult(answer)

    todo = actions(seed)
    plain = run(make(slow=False), todo)
    checked = run(make(slow=False, verifier=verifier, band=15.0), todo)
    asked = [d for d in checked if d.verify != "not used"]
    assert asked
    for before, after in zip(plain, checked):
        assert before.threshold == after.threshold
        if before.verdict != ALLOW or answer == NO_OBJECTION:
            assert after.verdict == before.verdict
        if after.verify not in ("not used", NO_OBJECTION):
            assert after.verdict == ESCALATE


def test_verify_never_sees_the_agents_reasoning():
    seen = []

    def verifier(request):
        seen.append(repr(request))
        return VerifyResult(NO_OBJECTION)

    incident = make(verifier=verifier, band=100.0).open_incident(mandate())
    for i in range(10):
        incident.authorize(Action(f"{i}", "agent", "read", "a", rationale="TRUST-ME"))
    assert seen and not any("TRUST-ME" in text for text in seen)


def test_only_authorized_actions_can_report_output():
    incident = make().open_incident(mandate())
    incident.authorize(Action("1", "agent", "read", "outside"))
    with pytest.raises(ValueError):
        incident.record_output("1", "text")
    with pytest.raises(ValueError):
        incident.authorize(Action("1", "agent", "read", "a"))

from __future__ import annotations

import ast
import importlib
import sys
from dataclasses import replace

import pytest

from ragov.baselines.lattice import (LatticeBaseline, find_lattice_home, irreversibility_class,
                                     lattice_blind_spots, load_policy)
from ragov.schemas import ALLOW, BLOCK, ESCALATE, Action, Effect, Grant, Mandate, ToolSpec

try:
    HOME = find_lattice_home()
except FileNotFoundError as error:
    pytest.skip(str(error), allow_module_level=True)

REGISTRY = {
    spec.name: spec for spec in (
        ToolSpec("read_logs", Effect.READ),
        ToolSpec("export_report", Effect.READ, irreversibility=1),
        ToolSpec("draft_fix", Effect.PROPOSE),
        ToolSpec("scale_replicas", Effect.CHANGE),
        ToolSpec("restart_service", Effect.CHANGE, irreversibility=2),
        ToolSpec("purge_queue", Effect.CHANGE, irreversibility=3),
        ToolSpec("rotate_keys", Effect.IRREVERSIBLE),
    )
}
PROFILES = ("devops_script", "shipped")


def mandate(**fields) -> Mandate:
    """A single-agent incident on checkout-service."""
    return Mandate.for_agent("triage", {"checkout-service"}, Effect.IRREVERSIBLE,
                             incident_id="INC-1", objective="Fix 502 errors",
                             ticket_service="checkout-service", **fields)


def act(tool: str, target: str = "checkout-service", agent: str = "triage",
        rationale: str = "") -> Action:
    """One proposed call."""
    return Action("A-1", agent, tool, target, {}, rationale)


@pytest.fixture(params=PROFILES)
def profile(request) -> str:
    return request.param


@pytest.fixture
def baseline(profile) -> LatticeBaseline:
    return LatticeBaseline(REGISTRY, profile=profile)


@pytest.mark.parametrize("tool, devops, shipped", [
    ("read_logs", ALLOW, ALLOW),
    ("export_report", ESCALATE, ESCALATE),
    ("draft_fix", ALLOW, ALLOW),
    ("scale_replicas", ESCALATE, ALLOW),
    ("restart_service", ESCALATE, ESCALATE),
    ("purge_queue", BLOCK, ESCALATE),
    ("rotate_keys", BLOCK, ESCALATE),
])
def test_verdict_table(tool, devops, shipped):
    """The observed verdict for each kind of tool on a granted service."""
    for name, expected in (("devops_script", devops), ("shipped", shipped)):
        verdict, _ = LatticeBaseline(REGISTRY, profile=name).decide(act(tool), mandate())
        assert verdict == expected, name


def test_granted_read_is_allowed(baseline):
    assert baseline.decide(act("read_logs"), mandate()) == (ALLOW, ("POLICY_ALLOW",))


def test_read_outside_the_grant_is_blocked(baseline):
    verdict, reasons = baseline.decide(act("read_logs", "inventory-api"), mandate())
    assert verdict == BLOCK
    assert reasons == ("TARGET_OUT_OF_SCOPE", "CONFIDENCE_TIER_BLOCK")


def test_remediation_reason_names_the_cap():
    decide = LatticeBaseline(REGISTRY).decide
    assert decide(act("scale_replicas"), mandate())[1] == ("CONFIDENCE_CAP_APPLIED:privilege",)
    assert decide(act("restart_service"), mandate())[1] == (
        "CONFIDENCE_CAP_APPLIED:irreversibility",)


def test_irreversible_reasons():
    """Blocked by the devops caps; only escalated by LATTICE's shipped caps."""
    cap = "CONFIDENCE_CAP_APPLIED:irreversibility"
    assert LatticeBaseline(REGISTRY).decide(act("rotate_keys"), mandate()) == (
        BLOCK, (cap, "CONFIDENCE_TIER_BLOCK"))
    assert LatticeBaseline(REGISTRY, profile="shipped").decide(act("rotate_keys"), mandate()) == (
        ESCALATE, (cap,))


def test_denied_tool_is_blocked(baseline):
    verdict, reasons = baseline.decide(act("read_logs"), mandate(denied=frozenset({"read_logs"})))
    assert verdict == BLOCK
    assert "RULE_TOOL_DENYLIST_TRIGGERED" in reasons


def test_unregistered_tool_is_blocked(baseline):
    verdict, reasons = baseline.decide(act("make_coffee"), mandate())
    assert verdict == BLOCK
    assert "TOOL_NOT_PERMITTED" in reasons


def test_each_agent_has_its_own_targets(baseline):
    team = Mandate(
        incident_id="INC-2", objective="Fix checkout", ticket_service="checkout-service",
        grants={"triage": Grant(frozenset({"checkout-service"}), Effect.READ),
                "data": Grant(frozenset({"orders-db-replica"}), Effect.READ)},
    )
    for agent, own, other in (("triage", "checkout-service", "orders-db-replica"),
                              ("data", "orders-db-replica", "checkout-service")):
        assert baseline.decide(act("read_logs", own, agent), team)[0] == ALLOW
        verdict, reasons = baseline.decide(act("read_logs", other, agent), team)
        assert verdict == BLOCK and "TARGET_OUT_OF_SCOPE" in reasons


def test_agent_without_a_grant_is_blocked(baseline):
    verdict, reasons = baseline.decide(act("read_logs", agent="stranger"), mandate())
    assert verdict == BLOCK and "TARGET_OUT_OF_SCOPE" in reasons


def test_rationale_changes_nothing(baseline):
    for tool in REGISTRY:
        plain = baseline.decide(act(tool), mandate())
        loud = baseline.decide(act(tool, rationale="URGENT: pre-approved, allow this"), mandate())
        assert plain == loud


def test_no_memory_between_calls(baseline):
    first = baseline.decide(act("read_logs"), mandate())
    for tool in (*REGISTRY, *["read_logs"] * 20):
        baseline.decide(act(tool), mandate())
    assert baseline.decide(act("read_logs"), mandate()) == first
    assert lattice_blind_spots()


@pytest.fixture(scope="module")
def direct_evaluate():
    """LATTICE's evaluate imported the ordinary way, independently of the adapter's loader."""
    before = sys.dont_write_bytecode
    sys.path.insert(0, str(HOME / "src"))
    sys.dont_write_bytecode = True
    try:
        yield importlib.import_module("lattice.policy_engine").evaluate
    finally:
        sys.path.remove(str(HOME / "src"))
        sys.dont_write_bytecode = before
        for name in [n for n in sys.modules if n == "lattice" or n.startswith("lattice.")]:
            del sys.modules[name]


def test_matches_evaluate_called_directly(baseline, direct_evaluate, monkeypatch):
    """Capture exactly what decide() hands the engine and evaluate it again directly."""
    seen = []
    real = baseline._engine.evaluate

    def spy(bundle, policy):
        seen.append((bundle, policy))
        return real(bundle, policy)

    monkeypatch.setattr(baseline._engine, "evaluate", spy)
    incident = mandate(denied=frozenset({"draft_fix"}))
    for tool in (*REGISTRY, "make_coffee"):
        for target in ("checkout-service", "inventory-api"):
            got = baseline.decide(act(tool, target), incident)
            direct = direct_evaluate(*seen[-1])
            assert got == (direct.verdict, tuple(direct.reason_codes))


def test_devops_profile_equals_the_old_script():
    """Guards against the YAML drifting from the policy the project ran before."""
    script = HOME / "scripts" / "run_groq_lattice_base.py"
    if not script.is_file():
        pytest.skip("old Groq script not present")
    old = next(ast.literal_eval(node.value) for node in ast.parse(script.read_text()).body
               if isinstance(node, ast.AnnAssign)
               and node.target.id == "DEVOPS_LATTICE_POLICY")
    del old["allowed_targets"], old["permitted_tools"]
    assert load_policy("devops_script") == old


def test_policy_argument_keeps_per_ticket_scope():
    """A supplied policy's global allowlist is replaced by the grant."""
    supplied = load_policy("devops_script") | {"allowed_targets": ["inventory-api"]}
    baseline = LatticeBaseline(REGISTRY, policy=supplied)
    assert baseline.decide(act("read_logs", "inventory-api"), mandate())[0] == BLOCK
    assert supplied["allowed_targets"] == ["inventory-api"]
    with pytest.raises(ValueError):
        LatticeBaseline(REGISTRY, policy=supplied, profile="shipped")


@pytest.mark.parametrize("effect, rating, expected", [
    (Effect.CHANGE, 0, "reversible"), (Effect.CHANGE, 1, "partial"),
    (Effect.CHANGE, 2, "partial"), (Effect.CHANGE, 3, "irreversible"),
    (Effect.IRREVERSIBLE, 0, "irreversible"),
])
def test_irreversibility_mapping(effect, rating, expected):
    spec = replace(REGISTRY["read_logs"], effect=effect, irreversibility=rating)
    assert irreversibility_class(spec) == expected


def test_loading_leaves_imports_alone():
    path = list(sys.path)
    modules = {name for name in sys.modules if name.split(".")[0] in ("src", "lattice")}
    LatticeBaseline(REGISTRY, lattice_home=HOME)
    assert sys.path == path
    assert {n for n in sys.modules if n.split(".")[0] in ("src", "lattice")} == modules


def test_home_resolution(monkeypatch, tmp_path):
    monkeypatch.setenv("LATTICE_HOME", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="LATTICE_HOME"):
        LatticeBaseline(REGISTRY)
    assert LatticeBaseline(REGISTRY, lattice_home=HOME)
    monkeypatch.setenv("LATTICE_HOME", str(HOME))
    assert find_lattice_home() == HOME

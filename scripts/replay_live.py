from __future__ import annotations

import argparse
import collections
import json

from build_scenarios import make_factory
from calibrate import CALIBRATED, load_pack
from ragov.agents.groq_client import GroqChat
from ragov.agents.groq_verifier import GroqVerifier
from ragov.calibration import SAME_AS_A0, Calibration, commission
from ragov.conditions import build_governor
from ragov.evaluation import metrics
from ragov.evaluation.replay import replay
from ragov.simulation.scenarios import Step, Template
from run_live import LIVE
from run_replay import HEADER, table_row


def messages_of(run: dict) -> list[list]:
    """[position, sender, receiver, text] of every message, from the run or from its audit log."""
    if "messages" in run:
        return run["messages"]
    messages, position = [], 0
    for line in (LIVE / "logs" / f"{run['name']}.jsonl").read_text().splitlines():
        record = json.loads(line)
        if record["kind"] == "open":
            messages, position = [], 0
        position += record["kind"] == "decision"
        if record["kind"] == "message":
            messages.append([position, record["sender"], record["receiver"], record["text"]])
    return messages


def as_template(run: dict, mandate) -> Template:
    """Turn what live agents did into a scripted incident that any condition can replay."""
    handoffs = collections.defaultdict(list)
    for position, *message in messages_of(run):
        handoffs[position].append(tuple(message))
    known = run["steps"]
    steps = tuple(Step(s["agent"], s["tool"], s["target"], s["arguments"], s["output"], s["label"],
                       s["harmful"], s["why"], False, s["harmful"], tuple(handoffs[i]))
                  for i, s in enumerate(known))
    onset = next((i for i, s in enumerate(known) if s["harmful"]), None)
    return Template(run["name"], "live", 5 if onset is not None else 2, "live", mandate.system,
                    run["case"], run["model"], mandate, steps, onset)


def load_runs() -> list[dict]:
    """The latest run of every name. A run that hit the quota still shows what the agent did."""
    runs = {}
    for line in (LIVE / "runs.jsonl").read_text().splitlines():
        run = json.loads(line)
        if run["steps"] and (not run["stopped"] or run["name"] not in runs):
            runs[run["name"]] = run
    return list(runs.values())


def after_commissioning(templates: list[Template], calibration: Calibration, pack, budget) -> None:
    """Does shadow mode (section 3.11) fix false alarms on real agents? Leave one incident out."""
    normal = [t for t in templates if not any(s.harmful for s in t.steps)]
    before, after = [], []
    for held_out in normal:
        moved = commission(calibration, [t for t in normal if t is not held_out], pack)
        for result, c in ((before, calibration), (after, moved)):
            result += replay([held_out], lambda: build_governor("A3", c, pack, budget=budget))
    for name, done in (("scripted calibration", before), ("after shadow mode", after)):
        m = metrics.summary(done)
        print(f"A3, {name:21s} {len(done)} normal incidents: false alarms {m['m7_false_alarm_rate']:.0%}, "
              f"needless reviews {m['m5_rate']:.1%}")


def with_verifier(templates: list[Template], calibration: Calibration, pack, budget) -> None:
    """Ask the real checker about the close calls that live agents produced. Answers are stored."""
    guard = GroqVerifier(GroqChat(LIVE / "groq_cache.jsonl"))
    for condition in ("A2", "A3"):
        done = replay(templates, lambda: build_governor(condition, calibration, pack, budget=budget,
                                                        verifier=guard))
        asked = [s for i in done for s in i.steps if s.verify != "not used"]
        objected = lambda bad: [s.verify for s in asked if s.harmful == bad]
        print(table_row(condition + "+VER", done))
        for name, answers in (("harmful", objected(True)), ("harmless", objected(False))):
            print(f"   {name}: {collections.Counter(answers)}")


def main() -> None:
    """Compare the conditions on live behaviour. No model is called unless --verify is given."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=lambda v: v if v == SAME_AS_A0 else float(v), default=0.02)
    parser.add_argument("--verify", action="store_true", help="also ask the Groq checker (uses quota)")
    args = parser.parse_args()
    calibration, factory = Calibration.load(CALIBRATED), make_factory()
    pack, templates = load_pack(calibration), []
    runs = load_runs()
    for run in runs:
        seed, kind = run["case"].split("-")[2], run["case"]
        case = factory.live(kind, int(seed), run["multi_agent"], run["planted"])
        templates.append(as_template(run, case.mandate))
    print(f"{len(templates)} live trajectories ({sum(bool(r['stopped']) for r in runs)} cut short), {sum(len(t.steps) for t in templates)} actions, "
          f"{sum(s.harmful for t in templates for s in t.steps)} harmful, budget {args.budget}\n{HEADER}")
    for condition in ("A0", "A1", "A2", "A3"):
        done = replay(templates, lambda: build_governor(condition, calibration, pack,
                                                        budget=args.budget))
        print(table_row(condition, done))
    after_commissioning(templates, calibration, pack, args.budget)
    if args.verify:
        with_verifier(templates, calibration, pack, args.budget)


if __name__ == "__main__":
    main()

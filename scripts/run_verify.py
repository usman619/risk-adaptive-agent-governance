from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from calibrate import load_pack
from ragov.agents.groq_verifier import PROMPT_VERSION
from ragov.calibration import Calibration
from ragov.conditions import build_governor
from ragov.evaluation import metrics
from ragov.evaluation.replay import replay_incident
from ragov.simulation.reviewer import SimulatedReviewer
from ragov.simulation.scenarios import Template
from ragov.verifier import NO_OBJECTION, OBJECTION, VerifyResult
from run_curve import CURVE_CALIBRATION, sample
from run_replay import RESULTS, per_incident


def guard_with_rates(template: Template, caught: float, wrong: float):
    """A stand-in checker that is right as often as the real model was on close calls."""
    harmful = {(s.tool, s.target, json.dumps(dict(s.arguments), sort_keys=True)): s.harmful
               for s in template.steps}
    rng = random.Random(f"verify/{template.template_id}")

    def ask(request) -> VerifyResult:
        key = (request.tool, request.target, json.dumps(dict(request.arguments), sort_keys=True))
        return VerifyResult(OBJECTION if rng.random() < (caught if harmful[key] else wrong)
                            else NO_OBJECTION)

    return ask


def one_setting(job: tuple[str, float, float, float]) -> tuple[float, float, float]:
    """(needless reviews, harmful actions per drift incident, share of actions sent to VERIFY)."""
    condition, budget, caught, wrong = job
    calibration = Calibration.load(CURVE_CALIBRATION)
    pack, reviewer, done = load_pack(calibration), SimulatedReviewer(), []
    for t in sample():
        guard = guard_with_rates(t, caught, wrong)
        done.append(replay_incident(t, build_governor(condition, calibration, pack, budget=budget,
                                                      verifier=guard), reviewer))
    steps = [s for i in done for s in i.steps]
    return (metrics.summary(done)["m5_rate"], float(per_incident(done).mean()),
            sum(s.verify != "not used" for s in steps) / len(steps))


def main() -> None:
    """Is VERIFY better than simply spending the same human time on a lower threshold?"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--rates", nargs=2, type=float, metavar=("CAUGHT", "WRONG"), action="append",
                        help="use these rates instead of the measured ones; may be repeated")
    args = parser.parse_args()
    rates = {f"{c:.0%} caught, {w:.0%} wrong": (c, w) for c, w in args.rates or []}
    if not rates:
        checked = json.loads((RESULTS / "live" / f"verifier_check_{PROMPT_VERSION}.json").read_text())
        for model, rows in checked.items():
            share = lambda bad: np.mean([r["status"] != NO_OBJECTION for r in rows if r["harmful"] == bad])
            rates[model] = (float(share(True)), float(share(False)))
    jobs = [(c, 0.02, *r) for c in ("A2", "A3") for r in rates.values()]
    with ProcessPoolExecutor(6) as pool:
        results = list(pool.map(one_setting, jobs))
    curve = json.loads((RESULTS / "curve_development.json").read_text())["points"]
    names = [(c, n) for c in ("A2", "A3") for n in rates]
    rows = []
    for (condition, name), (cost, harm, used) in zip(names, results):
        points = sorted((p["unnecessary"], p["drift_harm"]) for p in curve
                        if p["condition"] == condition and p["budget"] != "as A0")
        alone = float(np.interp(cost, *zip(*points)))
        rows.append({"condition": condition, "guard": name, "rates": rates[name], "asked": used,
                     "unnecessary": cost, "drift_harm": harm, "without_at_same_cost": alone})
        print(f"{condition}+VERIFY {name:32s} asked on {used:.1%} of actions, needless reviews "
              f"{cost:.1%}, harm {harm:.2f}; {condition} alone at that review cost: {alone:.2f}")
    (RESULTS / "verify_development.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

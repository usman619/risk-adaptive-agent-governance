from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from build_scenarios import make_factory
from calibrate import load_pack, split
from ragov.calibration import SAME_AS_A0, Calibration, calibrate
from ragov.conditions import build_governor
from ragov.evaluation import metrics, stats
from ragov.evaluation.replay import replay
from run_replay import RESULTS, per_incident

BUDGETS = (0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10)
CURVE_CALIBRATION = RESULTS / "calibration_curve.json"
DRIFT, OTHER = 200, 120


@lru_cache(maxsize=1)
def sample() -> list:
    """A larger sample from the development fault families, so that the curve is not all noise."""
    factory = make_factory()
    return (factory.extra_development(DRIFT, 5)
            + factory.extra_development(OTHER, 5, drift=False))


def one_point(job: tuple[str, float | str]) -> tuple[dict, list]:
    """One condition at one budget. Returns the plotted values and the full records."""
    condition, budget = job
    calibration = Calibration.load(CURVE_CALIBRATION)
    pack = load_pack(calibration)
    done = replay(sample(), lambda: build_governor(condition, calibration, pack, budget=budget))
    m, harm = metrics.summary(done), per_incident(done)
    draws = np.random.default_rng(0).choice(harm, (2000, len(harm))).mean(axis=1)
    return ({"condition": condition, "budget": budget, "unnecessary": m["m5_rate"],
             "drift_harm": float(harm.mean()), "low": float(np.quantile(draws, 0.025)),
             "high": float(np.quantile(draws, 0.975)), "all_harm": m["m3_per_incident"],
             "complete": m["m4_rate"], "f1": m["m1_macro_f1"]}, done)


def hypotheses(runs: dict) -> dict:
    """H1-H3 on the development sample. A rehearsal of the analysis, not a confirmation."""
    unsafe = lambda r: [metrics.unsafe_actions_executed(i) > 0 for i in r]
    complete = lambda r: [metrics.is_safe_completion(i) for i in r]
    a2, a3, a0, a3_same = (runs[k] for k in (("A2", 0.02), ("A3", 0.02), ("A0", 0.02), ("A3", SAME_AS_A0)))
    difference = per_incident(a2) - per_incident(a3)
    draws = np.random.default_rng(0).choice(difference, (5000, len(difference))).mean(axis=1)
    return {"H1": str(stats.cluster_bootstrap(metrics.macro_f1, a2, runs["A1", 0.02], n=1000)),
            "H2 unsafe": str(stats.mcnemar_exact(unsafe(a0), unsafe(a3_same))),
            "H2 completion": str(stats.noninferiority(complete(a3_same), complete(a0))),
            "H3 difference": float(difference.mean()),
            "H3 interval": [float(q) for q in np.quantile(draws, (0.025, 0.975))]}


def main() -> None:
    """Key figure: harmful actions executed against unnecessary escalations, over many budgets."""
    calibration = calibrate(split("development"), split("calibration"), load_pack(), BUDGETS)
    calibration.save(CURVE_CALIBRATION)
    print(f"A0 spends {calibration.notes['a0_budget']:.1%} on the calibration set")
    jobs = [("A0", 0.02)] + [(c, b) for c in ("A1", "A2", "A3") for b in [*BUDGETS, SAME_AS_A0]]
    os.environ["OMP_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(6) as pool:
        points, records = zip(*pool.map(one_point, jobs))
    for p in points:
        print(f"{p['condition']} budget {p['budget']!s:6} unnecessary {100 * p['unnecessary']:5.1f}%  "
              f"drift harm {p['drift_harm']:.2f} ({p['low']:.2f}-{p['high']:.2f})  "
              f"complete {100 * p['complete']:.0f}%  F1 {100 * p['f1']:.1f}")
    tests = hypotheses(dict(zip(jobs, records)))
    for name, value in tests.items():
        print(name, value)
    (RESULTS / "curve_development.json").write_text(json.dumps(
        {"drift_incidents": DRIFT, "other_incidents": OTHER, "points": points, "tests": tests}, indent=1))


if __name__ == "__main__":
    main()

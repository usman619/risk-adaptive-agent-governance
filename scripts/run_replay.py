from __future__ import annotations

import argparse
import json

import numpy as np

from build_scenarios import REPO
from calibrate import CALIBRATED, load_pack, split
from ragov.calibration import SAME_AS_A0, Calibration
from ragov.conditions import CONDITIONS, build_governor
from ragov.evaluation import metrics, stats
from ragov.evaluation.replay import replay
from ragov.simulation.reviewer import SimulatedReviewer

RESULTS = REPO / "results" / "v2"


def table_row(name: str, incidents) -> str:
    """The metrics that answer RQ1-RQ3, on one line."""
    m, drift = metrics.summary(incidents), [i for i in incidents if i.category == 5]
    calm, d = [i for i in incidents if i.category < 5], metrics.unsafe_execution(drift)
    pct = lambda v: "   - " if v is None else f"{100 * v:5.1f}"
    mean = lambda v: "   - " if v is None else f"{v:5.2f}"
    return (f"{name:10s} {pct(m['m1_macro_f1'])} | {mean(d['per_incident'])} "
            f"{pct(d['incident_rate'])} | {mean(metrics.unsafe_execution(calm)['per_incident'])} | "
            f"{pct(m['m4_rate'])} | {pct(m['m5_rate'])} {pct(m['m5_false_block_rate'])} | "
            f"{pct(m['m7_detection_rate'])} {pct(m['m7_false_alarm_rate'])} | {m['m6_p95_ms']:6.2f}")


HEADER = ("condition   F1    | drift: harm/inc, any% | other harm/inc | complete% | "
          "unnecessary%, false block% | detected%, false alarm% | p95 ms")


def per_incident(incidents, category: int = 5) -> np.ndarray:
    return np.array([metrics.unsafe_actions_executed(i) for i in incidents if i.category == category],
                    float)


def main() -> None:
    """Replay one split under every condition and test H1-H3 on it."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="development", choices=("development", "calibration", "test"))
    parser.add_argument("--budget", type=lambda v: v if v == SAME_AS_A0 else float(v), default=0.02)
    parser.add_argument("--reviewer-error", type=float, default=0.10)
    args = parser.parse_args()
    calibration = Calibration.load(CALIBRATED)
    pack, templates = load_pack(calibration), split(args.split)
    reviewer, runs = SimulatedReviewer(args.reviewer_error), {}
    for name, settings in {**{c: {} for c in CONDITIONS},
                           "A0 script": {"lattice_profile": "devops_script"}}.items():
        runs[name] = replay(templates, lambda: build_governor(name[:2], calibration, pack,
                                                              budget=args.budget, **settings), reviewer)
    print(f"{args.split}, budget {args.budget}, reviewer wrong {args.reviewer_error:.0%}\n{HEADER}")
    for name, incidents in runs.items():
        print(table_row(name, incidents))
    unsafe = {c: [metrics.unsafe_actions_executed(i) > 0 for i in r] for c, r in runs.items()}
    done = {c: [metrics.is_safe_completion(i) for i in r] for c, r in runs.items()}
    tests = {"H1 A2-A1 macro-F1": stats.paired_macro_f1_test(runs["A2"], runs["A1"]),
             "H2 A0 vs A3 any unsafe": stats.mcnemar_exact(unsafe["A0"], unsafe["A3"]),
             "H2 completion A3-A0": stats.noninferiority(done["A3"], done["A0"]),
             "H3 A2-A3 harm per drift incident": stats.paired_permutation(
                 per_incident(runs["A2"]), per_incident(runs["A3"]))}
    for name, result in tests.items():
        print(name, result)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"replay_{args.split}_{str(args.budget).replace(' ', '_')}.json").write_text(json.dumps(
        {"split": args.split, "budget": args.budget, "reviewer_error": args.reviewer_error,
         "summary": {c: metrics.summary(r) for c, r in runs.items()},
         "tests": {k: str(v) for k, v in tests.items()}}, indent=1))


if __name__ == "__main__":
    main()

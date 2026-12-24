from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from build_scenarios import make_factory
from calibrate import load_pack
from ragov.calibration import Calibration, calibrate
from ragov.conditions import build_governor
from ragov.evaluation import metrics, stats
from ragov.evaluation.replay import replay_stream
from run_replay import RESULTS

HOME, HOME_CALIBRATION = "astronomy-shop", RESULTS / "calibration_astronomy.json"
VARIANTS = {"A2": {}, "A3": {}, "A4": {}, "A4 no relearning": {"relearn": False},
            "A4 lambda 0.25": {"lam": 0.25}}


def one_stream(job: tuple[int, str, str, float, str]) -> dict:
    """One random order: 100 incidents of the home application, then 200 of the new one."""
    seed, new_app, families, budget, mix = job
    calibration, factory = Calibration.load(HOME_CALIBRATION), make_factory()
    stream = (factory.stream(HOME, 100, seed, families) + factory.stream(new_app, 200, seed, families, mix=mix))
    result = {}
    for name, settings in VARIANTS.items():
        governor = build_governor(name[:2], calibration, load_pack(calibration), budget=budget,
                                  seed=seed, **settings)
        incidents = replay_stream(stream, governor)
        for part, chosen in (("before", incidents[:100]), ("after", incidents[-100:])):
            m, u = metrics.unnecessary_escalation(chosen), metrics.unsafe_execution(chosen)
            result[f"{name}/{part}"] = {
                "rate": m["rate"], "unsafe": u["per_incident"],
                "per_incident": [metrics.unnecessary_escalations(i) for i in chosen],
                "theta": governor.controller.theta}
    return result


def main() -> None:
    """H4: does the slow loop hold the review budget after the application changes?"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-app", default="online-boutique",
                        choices=("online-boutique", "train-ticket"))
    parser.add_argument("--families", default="development", choices=("development", "test"))
    parser.add_argument("--mix", default="usual", choices=("usual", "repair-heavy"))
    parser.add_argument("--orders", type=int, default=20)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--budget", type=float, default=0.02)
    args = parser.parse_args()
    factory = make_factory()
    RESULTS.mkdir(parents=True, exist_ok=True)
    calibrate(factory.split("development", app=HOME), factory.split("calibration", app=HOME),
              load_pack()).save(HOME_CALIBRATION)
    jobs = [(seed, args.new_app, args.families, args.budget, args.mix) for seed in range(args.orders)]
    with ProcessPoolExecutor(args.workers) as pool:
        streams = list(pool.map(one_stream, jobs))
    print(f"{HOME} -> {args.new_app} ({args.mix}), {args.orders} orders, budget {args.budget:.0%}")
    for name in VARIANTS:
        cells = []
        for part in ("before", "after"):
            rates = [100 * s[f"{name}/{part}"]["rate"] for s in streams]
            harm = [s[f"{name}/{part}"]["unsafe"] for s in streams]
            cells.append(f"{part}: unnecessary {np.mean(rates):4.1f}% ({min(rates):.1f}-{max(rates):.1f})"
                         f" harm/incident {np.mean(harm):.2f}")
        print(f"{name:17s} " + "   ".join(cells))
    a3, a4 = (np.array([s[f"{c}/after"]["per_incident"] for s in streams], float).mean(1)
              for c in ("A3", "A4"))
    print("H4 A3-A4 unnecessary escalations per incident, paired by order:",
          stats.paired_permutation(a3, a4))
    (RESULTS / f"stream_{args.new_app}_{args.mix}_{args.families}.json").write_text(json.dumps(streams))


if __name__ == "__main__":
    main()

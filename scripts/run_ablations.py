from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from build_scenarios import make_factory
from calibrate import load_pack, split
from ragov.calibration import SAME_AS_A0, calibrate
from ragov.conditions import build_governor
from ragov.drift import DriftMonitor
from ragov.evaluation import metrics
from ragov.evaluation.replay import replay
from ragov.packs.devops import CHANNELS
from ragov.simulation.reviewer import SimulatedReviewer
from run_replay import RESULTS, per_incident

ORIGIN = ("origin_untrusted", "origin_none", "follows_output")
VARIANTS = {
    "A3 as designed": {}, "equal weights": {"equal_weights": True}, "team monitor": {"scope": "team"},
    "agent + team monitor": {"scope": "both"}, "no memory": {"one_step": True},
    "no target origin": {"channels": tuple(c for c in CHANNELS if c not in ORIGIN)},
    "without B": {"drop": "B"}, "without G": {"drop": "G"}, "without M": {"drop": "M"},
    "reviewer never wrong": {"error": 0.0}, "reviewer wrong 20%": {"error": 0.2},
}


def without_memory(self, evidence, violation=False):
    """Ablation: judge each action alone, instead of adding evidence up over the incident."""
    ref = self.reference
    x = 8.0 if violation or evidence is None else min(8.0, (evidence - ref.mu) / ref.sigma)
    self.D = min(2 * ref.h, max(0.0, x - ref.k))
    return self.severity


def one_variant(name: str) -> dict:
    """Refit and recalibrate one variant, then replay extra development incidents."""
    from ragov import calibration as module

    options = dict(VARIANTS[name])
    error, drop = options.pop("error", 0.1), options.pop("drop", None)
    one_step = options.pop("one_step", False)
    if drop:
        kept = tuple(f for f in "ICBGM" if f != drop)
        module.FEATURE_SETS = {"A1": ("I", "C"), "A2": kept, "A3": kept, "A4": kept}
    if one_step:
        DriftMonitor.update = without_memory
        options["alarm_levels"] = np.arange(0.5, 8.0, 0.25)
    fitted = calibrate(split("development"), split("calibration"), load_pack(), **options)
    pack, row = load_pack(fitted), {"variant": name}
    factory = make_factory()
    incidents = factory.extra_development(200, 1) + factory.extra_development(80, 1, drift=False)
    for budget, condition in ((0.02, "A3"), (0.02, "A2"), (SAME_AS_A0, "A3")):
        done = replay(incidents, lambda: build_governor(condition, fitted, pack, budget=budget),
                      SimulatedReviewer(error))
        m = metrics.summary(done)
        row[f"{condition} {budget}"] = {"per_drift": per_incident(done).tolist(),"unnecessary": m["m5_rate"], "drift_harm": float(per_incident(done).mean()),
                            "other_harm": metrics.unsafe_execution(
                                [i for i in done if i.category < 5])["per_incident"],
                            "complete": m["m4_rate"], "f1": m["m1_macro_f1"]}
    return row


def main() -> None:
    """Section 4.2 ablations on the development set, each with its own calibration."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    with ProcessPoolExecutor(parser.parse_args().workers) as pool:
        rows = list(pool.map(one_variant, VARIANTS))
    base = {b: np.array(v["per_drift"]) for b, v in rows[0].items() if b != "variant"}
    for row in rows:
        for b, v in row.items():
            if b != "variant":
                change = np.array(v["per_drift"]) - base[b]
                v["change"], v["ci"] = change.mean(), 1.96 * change.std(ddof=1) / len(change) ** 0.5
        cells = [f"[{b}] needless {100 * v['unnecessary']:4.1f}% harm {v['drift_harm']:.2f} "
                 f"({v['change']:+.2f}±{v['ci']:.2f}) other {v['other_harm']:.2f} F1 {100 * v['f1']:.0f}"
                 for b, v in row.items() if b != "variant"]
        print(f"{row['variant']:22s} " + "  ".join(cells))
    (RESULTS / "ablations_development.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

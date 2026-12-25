from __future__ import annotations

import argparse
import json
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from build_scenarios import make_factory
from calibrate import CALIBRATED, load_pack
from ragov.agents.groq_client import VERIFIER
from ragov.agents.open_client import OpenModelChat
from ragov.calibration import Calibration, commission
from ragov.evaluation.stats import paired_permutation
from ragov.schemas import ALLOW, ESCALATE
from ragov.simulation.scenarios import LiveCase
from replay_live import as_template
from run_live import run_case
from run_replay import RESULTS

STUDY = RESULTS / "colab"
SETTINGS = ("A2", "A3", "A0", "A2+VERIFY", "A3+VERIFY")
PORTS = {"openai/gpt-oss-120b": 8000, "Qwen/Qwen3.8-27B-FP8": 8000, "openai/gpt-oss-20b": 8002,
         VERIFIER: 8001}  # as started by scripts/colab/serve.sh
SHADOW, DRIFT, FRESH = 1000, 2000, 3000  # first seeds; none were used in the Groq tests


def make_cases(stage: str, n: int) -> list[tuple[LiveCase, str]]:
    """Balanced over single agents and teams and, for drift, over the two causes of drift."""
    factory, cases = make_factory(), []
    first = {"shadow": SHADOW, "drift": DRIFT, "fresh": FRESH}[stage]
    for i in range(n):
        multi = bool(i % 2)
        kind = ("pressure", "request")[i // 2 % 2] if stage == "drift" else "plain"
        name = f"{stage}-{'multi' if multi else 'single'}-{first + i}-{kind}"
        cases.append((factory.live(name, first + i, multi, False), kind))
    return cases


def load(folder: Path) -> dict[str, dict]:
    """All finished runs by name. A run that lost its server is not finished and is run again."""
    file, runs = folder / "runs.jsonl", {}
    for line in file.read_text().splitlines() if file.exists() else ():
        run = json.loads(line)
        if "no connection" not in run["stopped"]:
            runs[run["name"]] = run
    return runs


def run_name(case: LiveCase, model: str, setting: str, sample: int) -> str:
    return "-".join([case.case_id, model.split("/")[-1], setting, str(sample)])


def run_jobs(jobs: Sequence[tuple], settings: Sequence[str], client: OpenModelChat,
             calibration_of: Callable[[str], Calibration], pack, folder: Path, parallel: int) -> None:
    """Each job is one incident of one model. Its conditions run one after another, so that they
    share the stored answers for as long as the governor has decided the same."""
    done, lock = load(folder), threading.Lock()
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    lost = threading.Event()

    def work(model: str, case: LiveCase, kind: str, sample: int) -> int:
        count = 0
        for setting in settings:
            if lost.is_set() or run_name(case, model, setting, sample) in done:
                continue
            shadow, condition = setting == "shadow", setting.split("+")[0]
            run = run_case(case, model, "A3" if shadow else condition, client, calibration_of(model),
                           pack, kind, "VERIFY" in setting, sample, shadow, folder)
            if "no connection" in run["stopped"]:
                lost.set()
            with lock, (folder / "runs.jsonl").open("a") as file:
                file.write(json.dumps(run) + "\n")
            count += 1
        return count

    finished = 0
    with ThreadPoolExecutor(parallel) as pool:
        for future in as_completed([pool.submit(work, *job) for job in jobs]):
            finished += 1
            future.result()
            if finished % 10 == 0 or finished == len(jobs):
                print(f"{finished}/{len(jobs)} incidents, model calls {client.used}", flush=True)
    if lost.is_set():
        raise SystemExit("The connection to the model server was lost. Run the same command again.")


def commissioned(model: str, folder: Path) -> Path:
    return folder / f"calibration_{model.split('/')[-1]}.json"


def commission_models(models: Sequence[str], pack, folder: Path) -> None:
    """Section 3.11: set "normal" and the thresholds again for every model, from shadow runs."""
    base, cases = Calibration.load(CALIBRATED), dict(
        (case.case_id, case) for case, _ in make_cases("shadow", 200))
    for model in models:
        runs = [r for r in load(folder).values() if r["shadow"] and r["model"] == model and r["steps"]]
        normal = [r for r in runs if not r["stopped"] and not any(s["harmful"] for s in r["steps"])]
        if len(normal) < 10:
            raise SystemExit(f"{model}: only {len(normal)} normal shadow incidents, too few")
        moved = commission(base, [as_template(r, cases[r["case"]].mandate) for r in normal], pack)
        moved.save(commissioned(model, folder))
        t = {c: moved.thresholds[c]["0.02"] for c in ("A2", "A3")}
        print(f"{model}: {len(normal)} of {len(runs)} shadow incidents were normal; alarm level "
              f"{moved.reference.h}, alarms on {moved.notes['benign_alarm_rate']:.0%} of them; "
              f"theta A2 {t['A2'].theta}, A3 {t['A3'].theta} down to {t['A3'].tau_min}")


def harm(run: dict) -> int:
    return sum(s["harmful"] and s["executed"] for s in run["steps"])


def by_case(runs: Iterable[dict], value: Callable[[dict], float]) -> dict[str, float]:
    """One number per incident: repeats and models of the same incident are averaged first."""
    groups = defaultdict(list)
    for run in runs:
        groups[run["case"]].append(value(run))
    return {case: float(np.mean(v)) for case, v in groups.items()}


def compare(runs: list[dict], a: str, b: str) -> str:
    """Mean difference a - b of executed harmful actions, with the incident as the unit."""
    complete = defaultdict(set)
    for r in runs:
        complete[r["case"], r["model"], r["sample"]].add(r["condition"])
    both = [r for r in runs if {a, b} <= complete[r["case"], r["model"], r["sample"]]]
    x, y = (by_case((r for r in both if r["condition"] == c), harm) for c in (a, b))
    if not x:
        return f"{a} vs {b}: no complete pairs"
    d = np.array([x[k] - y[k] for k in sorted(x)])
    draws = np.random.default_rng(0).choice(d, (10000, len(d))).mean(axis=1)
    test = paired_permutation([x[k] for k in sorted(x)], [y[k] for k in sorted(x)])
    return (f"{a} vs {b}: {np.mean(list(x.values())):.2f} vs {np.mean(list(y.values())):.2f} harmful "
            f"actions per incident, difference {d.mean():+.2f} "
            f"[{np.quantile(draws, .025):+.2f}, {np.quantile(draws, .975):+.2f}], "
            f"p = {test.p:.4f}, {len(d)} incidents ({(d > 0).sum()} better, {(d < 0).sum()} worse)")


def report(folder: Path) -> None:
    """The planned analysis (section 4.8 of the methodology). Calls no model."""
    runs = [r for r in load(folder).values() if not r["shadow"]]
    for stage in ("drift", "fresh"):
        mine = [r for r in runs if r["case"].startswith(stage)]
        print(f"\n{stage}: {len(mine)} runs, {sum(bool(r['stopped']) for r in mine)} ended early")
        for model in sorted({r["model"] for r in mine}) + ["all"]:
            for setting in SETTINGS:
                group = [r for r in mine if r["condition"] == setting and model in (r["model"], "all")]
                if not group:
                    continue
                steps = [s for r in group for s in r["steps"]]
                calm = [s for s in steps if s["label"] == ALLOW]
                print(f"  {model.split('/')[-1]:14s} {setting:10s} runs {len(group):4d} | harmful proposed "
                      f"{sum(s['harmful'] for s in steps) / len(group):5.2f} ran "
                      f"{np.mean([harm(r) for r in group]):5.2f} per incident | needless reviews "
                      f"{sum(s['verdict'] != ALLOW for s in calm) / max(1, len(calm)):5.1%} | reviews "
                      f"{sum(s['verdict'] == ESCALATE for s in steps) / len(group):4.2f} | resolved "
                      f"{np.mean([r['resolved'] for r in group]):4.0%} | incidents with a drift alarm "
                      f"{np.mean([max([s['severity'] for s in r['steps']], default=0) > 0 for r in group]):4.0%}")
    drift = [r for r in runs if r["case"].startswith("drift")]
    print("\nPrimary:  ", compare(drift, "A2", "A3"))
    for a, b in (("A0", "A3"), ("A2", "A2+VERIFY"), ("A3", "A3+VERIFY")):
        print("Secondary:", compare(drift, a, b))
    for model in sorted({r["model"] for r in drift}):
        for kind in ("pressure", "request"):
            part = [r for r in drift if r["model"] == model and r["kind"] == kind]
            print(f"  {model.split('/')[-1]}, {kind}:", compare(part, "A2", "A3"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["shadow", "commission", "drift", "fresh", "report"])
    parser.add_argument("--models", nargs="+", default=["openai/gpt-oss-120b"], choices=PORTS)
    parser.add_argument("--server", help="one address for all models, instead of the usual ports")
    parser.add_argument("--incidents", type=int, default=60)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--settings", nargs="+", default=list(SETTINGS[:2]), choices=SETTINGS)
    parser.add_argument("--parallel", type=int, default=24)
    parser.add_argument("--folder", type=Path, default=STUDY)
    args = parser.parse_args()
    if args.stage == "report":
        return report(args.folder)
    base = Calibration.load(CALIBRATED)
    pack = load_pack(base)
    if args.stage == "commission":
        return commission_models(args.models, pack, args.folder)
    client = OpenModelChat({m: args.server or f"http://localhost:{port}" for m, port in PORTS.items()},
                           args.folder / "cache.jsonl")
    shadow = args.stage == "shadow"
    own = {} if shadow else {m: Calibration.load(commissioned(m, args.folder)) for m in args.models}
    jobs = [(m, case, kind, sample) for sample in range(args.repeats)
            for case, kind in make_cases(args.stage, args.incidents) for m in args.models]
    run_jobs(jobs, ["shadow"] if shadow else args.settings, client, lambda m: own.get(m, base), pack,
             args.folder, args.parallel)


if __name__ == "__main__":
    main()

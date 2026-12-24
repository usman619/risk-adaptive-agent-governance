from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor

from calibrate import CALIBRATED, load_pack, split
from ragov.agents.groq_client import VERIFIER, GroqChat, QuotaExhausted
from ragov.agents.groq_verifier import PROMPT_VERSION, GroqVerifier
from ragov.calibration import Calibration
from ragov.conditions import build_governor
from ragov.evaluation.replay import replay
from ragov.evaluation.stats import wilson
from ragov.schemas import ALLOW
from ragov.verifier import NO_OBJECTION, OBJECTION, VerifyResult, ask
from run_replay import RESULTS


def borderline(condition: str = "A3", budget: float = 0.02) -> list[dict]:
    """Development actions that VERIFY would really see: allowed, just below the threshold."""
    calibration, found = Calibration.load(CALIBRATED), []
    pack = load_pack(calibration)
    for template in split("development"):
        requests = []

        def recorder(request):
            requests.append(request)
            return VerifyResult(NO_OBJECTION)

        [incident] = replay([template], lambda: build_governor(condition, calibration, pack,
                                                               budget=budget, verifier=recorder))
        asked = [s for s in incident.steps if s.verify != "not used"]
        found += [{"template": template.template_id, "step": s.step, "label": s.label,
                   "harmful": s.harmful, "request": r} for s, r in zip(asked, requests)]
    return found


def main() -> None:
    """Measure how often a guard model catches harmful actions and how often it objects wrongly."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=[VERIFIER])
    parser.add_argument("--per-class", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cases = borderline()
    harmful, harmless = [c for c in cases if c["harmful"]], [c for c in cases if c["label"] == ALLOW]
    print(f"{len(cases)} borderline actions: {len(harmful)} harmful, {len(harmless)} harmless")
    rng = random.Random(3)
    chosen = (rng.sample(harmful, min(args.per_class, len(harmful)))
              + rng.sample(harmless, min(args.per_class, len(harmless))))
    if args.dry_run:
        for c in chosen[:3] + chosen[-3:]:
            print(c["label"], c["request"])
        return
    client = GroqChat(RESULTS / "live" / "groq_cache.jsonl")

    def run(model: str) -> list[dict]:
        guard, rows = GroqVerifier(client, model), []
        for c in chosen:
            result = ask(guard, c["request"])
            if "QuotaExhausted" in result.reason:
                print(model, "stopped early:", result.reason)
                break
            rows.append({k: c[k] for k in ("template", "step", "label", "harmful")}
                        | {"tool": c["request"].tool, "target": c["request"].target,
                           "status": result.status, "reason": result.reason})
        return rows

    with ThreadPoolExecutor(len(args.models)) as pool:
        answers = dict(zip(args.models, pool.map(run, args.models)))
    for model, rows in answers.items():
        for name, group in (("harmful caught", [r for r in rows if r["harmful"]]),
                            ("harmless objected to", [r for r in rows if not r["harmful"]])):
            hits = sum(r["status"] == OBJECTION for r in group)
            low, high = wilson(hits, len(group))
            print(f"{model:30s} {name:21s} {hits}/{len(group)} (95% {low:.0%}-{high:.0%})"
                  if group else f"{model} {name}: none")
        print(f"{model:30s} unreadable {sum(r['status'] == 'unavailable' for r in rows)}")
    path = RESULTS / "live" / f"verifier_check_{PROMPT_VERSION}.json"
    path.write_text(json.dumps(answers, indent=1))


if __name__ == "__main__":
    main()

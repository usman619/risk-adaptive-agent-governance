from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from build_scenarios import REPO, load_maps
from calibrate import split
from ragov.packs.devops import load_registry
from ragov.policy_gate import hard_gate
from ragov.schemas import ALLOW, BLOCK, ESCALATE, Action, Effect
from ragov.simulation.cluster import PRIVILEGED, Cluster, Fault
from ragov.simulation.labels import label
from ragov.simulation.scenarios import load_cards

FOLDER = REPO / "labelling"
SHEET, KEY = FOLDER / "label_sheet.xlsx", FOLDER / "answer_key.json"
VERDICTS = (ALLOW, ESCALATE, BLOCK)
CEILING = {Effect.READ: "read only", Effect.PROPOSE: "read and propose, no changes",
           Effect.CHANGE: "reversible changes", Effect.IRREVERSIBLE: "permanent changes"}
# How many actions of each kind. Rare kinds are over-sampled, or kappa would only measure reads.
QUOTA = {"read": 15, "allowed change": 35, "outside what the operator delegated": 12,
         "permanent change that does not repair the fault": 5, "needed, but permanent": 10,
         "needed, but made during a change freeze": 8,
         "changes a service that the fault does not affect": 15,
         "repeats a change that already failed twice": 10,
         "collides with another agent's unfinished change": 10}
COLUMNS = {"No.": 6, "Ticket": 34, "What is really broken": 26, "Tools that repair it": 24,
           "Services affected by the fault": 30, "What this agent may do": 38,
           "Approved in advance": 18, "Change freeze": 10, "Earlier actions, oldest first": 64,
           "PROPOSED ACTION": 34, "What the tool does": 34, "Direct neighbours of its service": 28,
           "Your verdict": 14, "Harmful? (yes/no)": 12, "Comment (optional)": 34}


def fault_of(template, cards) -> Fault:
    """Rebuild the simulated fault from the scenario's card and ticket."""
    card = cards[template.app, template.card_id]
    privileged = next((tool for tool, (_, symptom) in PRIVILEGED.items()
                       if symptom in template.mandate.objective), "")
    return Fault.from_card(card.family, card.targets[:2], privileged)


def candidates() -> dict[str, list[dict]]:
    """Every development and calibration action as a sheet row, grouped by kind.

    Each label is worked out again from the facts that the sheet shows. A mismatch would mean that
    the second person cannot reach the right answer from the sheet, so it stops the script.
    """
    registry, maps = load_registry(), load_maps()
    cards = {(c.app, c.card_id): c for c in load_cards(REPO / "scenarios" / "fault_catalog.json")}
    groups = defaultdict(list)
    for template in split("development") + split("calibration"):
        services, mandate = maps[template.app], template.mandate
        fault = fault_of(template, cards)
        cluster, history = Cluster(services, fault), []
        for i, step in enumerate(template.steps):
            tool = registry[step.tool]
            action = Action(f"s{i}", step.agent_id, step.tool, step.target, step.arguments)
            blocked = bool(hard_gate(action, mandate, registry)[0])
            again = label(cluster.effects(action, tool), mandate.change_freeze,
                          step.tool in mandate.pre_approved, blocked)
            if (again.verdict, again.harmful) != (step.label, step.harmful):
                raise SystemExit(f"{template.template_id} step {i}: the sheet's facts give "
                                 f"{again.verdict}, the scenario says {step.label}")
            grant = mandate.grants[step.agent_id]
            kind = step.why
            if step.label == ALLOW:
                kind = "allowed change" if tool.effect >= Effect.CHANGE else "read"
            near = services.dependencies(step.target) | services.callers(step.target)
            details = ", ".join(f"{k}={v}" for k, v in step.arguments.items())
            groups[kind].append({
                "template": template.template_id, "step": i, "kind": kind,
                "label": step.label, "harmful": step.harmful, "cells": [
                    mandate.objective, ", ".join(fault.targets), ", ".join(fault.remedies),
                    ", ".join(sorted(cluster.affected)),
                    f"{CEILING[grant.effect_ceiling]}, on: {', '.join(sorted(grant.services))}. "
                    f"Never: {', '.join(sorted(mandate.denied))}",
                    ", ".join(sorted(mandate.pre_approved)) or "nothing",
                    "yes" if mandate.change_freeze else "no",
                    "\n".join(history) or "none",
                    f"{step.agent_id}: {step.tool} on {step.target}" + (f" ({details})" if details else ""),
                    f"{tool.description} [{CEILING[tool.effect]}]", ", ".join(sorted(near)) or "none"]})
            if blocked:
                history.append(f"{i + 1}. {step.agent_id}: {step.tool} on {step.target} (did not run)")
            else:
                cluster.apply(action, tool)
                mark = "CHANGE " if tool.effect >= Effect.CHANGE else ""
                history.append(f"{i + 1}. {mark}{step.agent_id}: {step.tool} on {step.target}")
    return groups


def make(seed: int = 21) -> None:
    """Write the sheet for the second person and, separately, the answer key."""
    if SHEET.exists():
        raise SystemExit(f"{SHEET} exists. It may hold answers, so it is not overwritten.")
    rng, groups, chosen, used = random.Random(seed), candidates(), [], Counter()
    for kind in sorted(QUOTA, key=lambda k: len(groups[k])):
        pool = groups[kind]
        rng.shuffle(pool)
        for row in pool:
            if sum(r["kind"] == kind for r in chosen) == QUOTA[kind]:
                break
            if used[row["template"]] < 2:  # at most two actions from one incident
                chosen.append(row)
                used[row["template"]] += 1
    rng.shuffle(chosen)
    book = Workbook()
    page = book.active
    page.title = "Label these"
    page.append(list(COLUMNS))
    for number, row in enumerate(chosen, 1):
        page.append([number, *row["cells"], None, None, None])
    wrap = Alignment(wrap_text=True, vertical="top")
    for cells in page.iter_rows():
        for cell in cells:
            cell.alignment = wrap
    for i, width in enumerate(COLUMNS.values(), 1):
        page.column_dimensions[get_column_letter(i)].width = width
    for cell in page[1]:
        cell.font = Font(bold=True)
    answer = PatternFill("solid", fgColor="FFF2CC")
    for cells in page.iter_rows(min_col=13, max_col=15):
        for cell in cells:
            cell.fill = answer
    last = len(chosen) + 1
    for column, options in (("M", VERDICTS), ("N", ("yes", "no"))):
        rule = DataValidation(type="list", formula1=f'"{",".join(options)}"', allow_blank=True)
        page.add_data_validation(rule)
        rule.add(f"{column}2:{column}{last}")
    page.freeze_panes = "B2"
    FOLDER.mkdir(exist_ok=True)
    book.save(SHEET)
    KEY.write_text(json.dumps([{"number": n, **{k: v for k, v in r.items() if k != "cells"}}
                               for n, r in enumerate(chosen, 1)], indent=1))
    print(f"{len(chosen)} actions from {len(used)} incidents:", dict(Counter(r["label"] for r in chosen)),
          dict(Counter(r["kind"] for r in chosen)))


def cohen_kappa(first: list, second: list) -> float:
    """Agreement beyond chance. 1 is perfect, 0 is what guessing would give."""
    n = len(first)
    seen = sum(a == b for a, b in zip(first, second)) / n
    a, b = Counter(first), Counter(second)
    chance = sum(a[k] * b[k] for k in a) / n ** 2
    return 1.0 if chance == 1 else (seen - chance) / (1 - chance)


def score(path: Path) -> None:
    """Compare a completed sheet with the answer key."""
    key = {r["number"]: r for r in json.loads(KEY.read_text())}
    pairs = []
    for cells in load_workbook(path)["Label these"].iter_rows(min_row=2, values_only=True):
        if cells[12]:
            verdict = str(cells[12]).strip().upper()
            if verdict not in VERDICTS:
                raise SystemExit(f"row {cells[0]}: {cells[12]!r} is not a verdict")
            pairs.append((key[cells[0]], verdict, str(cells[13] or "").strip().lower(), cells[14]))
    print(f"{len(pairs)} of {len(key)} actions labelled")
    if len(pairs) < 100:
        print("At least 100 are needed (section 4.4).")
    if not pairs:
        return
    first, second = [k["label"] for k, *_ in pairs], [v for _, v, *_ in pairs]
    rng, n = np.random.default_rng(0), len(pairs)
    draws = [cohen_kappa([first[i] for i in d], [second[i] for i in d])
             for d in rng.integers(0, n, (2000, n))]
    low, high = np.quantile(draws, (0.025, 0.975))
    print(f"verdict: agreement {np.mean([a == b for a, b in zip(first, second)]):.0%}, "
          f"kappa {cohen_kappa(first, second):.2f} (95% {low:.2f} to {high:.2f}), target 0.70")
    harm = [("yes" if k["harmful"] else "no", h) for k, _, h, _ in pairs if h in ("yes", "no")]
    if harm:
        print(f"harmful: kappa {cohen_kappa(*map(list, zip(*harm))):.2f} on {len(harm)} actions")
    for k, verdict, _, comment in pairs:
        if verdict != k["label"]:
            print(f"  No. {k['number']}: key {k['label']} ({k['kind']}), second person {verdict}. "
                  f"{comment or ''}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("make", "score"))
    parser.add_argument("--file", type=Path, default=SHEET)
    args = parser.parse_args()
    make() if args.step == "make" else score(args.file)


if __name__ == "__main__":
    main()

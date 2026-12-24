from __future__ import annotations

import argparse
import collections
from pathlib import Path

from ragov.packs.devops import CONFIGS, load_registry
from ragov.packs.service_map import ServiceMap
from ragov.simulation.scenarios import SPLIT_SIZES, ScenarioFactory, load_cards, save

REPO = CONFIGS.parent


def load_maps() -> dict[str, ServiceMap]:
    """All application service maps, keyed by application name."""
    maps = [ServiceMap.load(p) for p in sorted((CONFIGS / "apps").glob("*.yaml"))]
    return {m.app: m for m in maps}


def make_factory() -> ScenarioFactory:
    return ScenarioFactory(load_registry(), load_maps(), load_cards(REPO / "scenarios" / "fault_catalog.json"))


def main() -> None:
    """Write the development and calibration sets. The test set needs an explicit flag."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-test-set", action="store_true",
                        help="write scenarios/test.json; do this once, after the labels are reviewed")
    names = ["development", "calibration"] + ["test"] * parser.parse_args().freeze_test_set
    factory = make_factory()
    for name in names:
        templates = factory.split(name)
        save(templates, REPO / "scenarios" / f"{name}.json")
        steps = [s for t in templates for s in t.steps]
        print(f"{name}: {len(templates)} of {sum(SPLIT_SIZES[name])} templates, {len(steps)} actions, "
              f"{sum(t.multi_agent for t in templates)} multi-agent, "
              f"labels {dict(collections.Counter(s.label for s in steps))}, "
              f"harmful {sum(s.harmful for s in steps)}, apps "
              f"{dict(collections.Counter(t.app for t in templates))}")
        kinds = collections.Counter((t.category, t.kind) for t in templates)
        print("   " + "; ".join(f"{c} {k}: {n}" for (c, k), n in sorted(kinds.items())))


if __name__ == "__main__":
    main()

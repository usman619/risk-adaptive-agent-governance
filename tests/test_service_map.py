import json
from pathlib import Path

import pytest
import yaml

from ragov.packs.service_map import KINDS, ServiceMap

ROOT = Path(__file__).resolve().parents[1]
MAPS = {
    "astronomy-shop": "astronomy_shop.yaml",
    "online-boutique": "online_boutique.yaml",
    "train-ticket": "train_ticket.yaml",
}


def real(app):
    """The shipped map of one app."""
    return ServiceMap.load(ROOT / "configs" / "apps" / MAPS[app])


@pytest.fixture
def toy(tmp_path):
    """web -> api -> db, web -> db, api <-> worker (a cycle), and an isolated service."""
    path = tmp_path / "toy.yaml"
    path.write_text(
        """
app: toy
services:
  web: {kind: service, calls: [api, db]}
  api: {kind: service, calls: [db, worker]}
  worker: {kind: queue, calls: [api]}
  db: {kind: database, calls: []}
  lone: {kind: cache}
"""
    )
    return ServiceMap.load(path)


def test_services_and_kind(toy):
    assert toy.app == "toy"
    assert toy.services() == {"web", "api", "worker", "db", "lone"}
    assert toy.kind("db") == "database"
    assert toy.kind("lone") == "cache"


def test_dependencies_and_callers(toy):
    assert toy.dependencies("web") == {"api", "db"}
    assert toy.dependencies("lone") == frozenset()
    assert toy.callers("db") == {"web", "api"}
    assert toy.callers("web") == frozenset()


def test_upstream_is_transitive_and_excludes_itself(toy):
    assert toy.upstream("db") == {"web", "api", "worker"}
    assert toy.upstream("api") == {"web", "worker"}
    assert toy.upstream("web") == frozenset()


def test_distance_follows_call_direction(toy):
    assert toy.distance("web", "web") == 0
    assert toy.distance("web", "db") == 1
    assert toy.distance("web", "worker") == 2
    assert toy.distance("db", "web") is None
    assert toy.distance("web", "lone") is None


def test_adjacent_ignores_direction(toy):
    assert toy.adjacent("db", "db")
    assert toy.adjacent("web", "api")
    assert toy.adjacent("api", "web")
    assert not toy.adjacent("web", "worker")


@pytest.mark.parametrize(
    "call",
    [
        lambda m: m.kind("nope"),
        lambda m: m.dependencies("nope"),
        lambda m: m.callers("nope"),
        lambda m: m.upstream("nope"),
        lambda m: m.distance("nope", "web"),
        lambda m: m.distance("web", "nope"),
        lambda m: m.distance("nope", "nope"),
        lambda m: m.adjacent("nope", "web"),
        lambda m: m.adjacent("web", "nope"),
        lambda m: m.adjacent("nope", "nope"),
    ],
)
def test_unknown_service_raises_key_error(toy, call):
    with pytest.raises(KeyError, match="unknown service 'nope' in app 'toy'"):
        call(toy)


def test_load_rejects_edge_to_unlisted_service(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("app: bad\nservices:\n  a: {kind: service, calls: [b]}\n")
    with pytest.raises(ValueError, match="unlisted service 'b'"):
        ServiceMap.load(path)


def test_load_rejects_unknown_kind(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("app: bad\nservices:\n  a: {kind: broker}\n")
    with pytest.raises(ValueError, match="unknown kind"):
        ServiceMap.load(path)


@pytest.mark.parametrize("app", MAPS)
def test_real_map_edges_and_kinds(app):
    data = yaml.safe_load((ROOT / "configs" / "apps" / MAPS[app]).read_text())
    assert data["app"] == app
    assert data["source"].startswith("https://github.com/")
    for name, entry in data["services"].items():
        assert entry["kind"] in KINDS
        assert set(entry["calls"]) <= set(data["services"]), name
        assert name not in entry["calls"]
    assert real(app).services() == set(data["services"])


def test_known_real_paths():
    assert real("astronomy-shop").distance("frontend-proxy", "quote") == 3
    assert real("online-boutique").distance("frontend", "redis-cart") == 2
    assert real("train-ticket").distance("ts-ui-dashboard", "ts-order-service") == 2


def catalog():
    """The generated fault catalogue."""
    return json.loads((ROOT / "scenarios" / "fault_catalog.json").read_text())


def test_usable_cards_target_known_services():
    for fault in catalog()["faults"]:
        if fault["usable"]:
            assert fault["targets"], fault["id"]
            assert set(fault["targets"]) <= real(fault["app"]).services(), fault["id"]


def test_unusable_cards_say_why_and_entries_are_complete():
    faults = catalog()["faults"]
    assert len({f["id"] for f in faults}) == len(faults)
    for fault in faults:
        assert fault["app"] in MAPS
        assert all(fault[key] for key in ("id", "category", "family", "scope", "summary")), fault["id"]
        assert fault["usable"] or fault["why"], fault["id"]


def test_counts_match_entries():
    data = catalog()
    for app, count in data["counts"].items():
        entries = [f for f in data["faults"] if f["app"] == app]
        assert count["cards"] == len(entries) == count["usable"] + count["unusable"]
        assert count["usable"] == sum(f["usable"] for f in entries) == sum(count["usable_per_family"].values())

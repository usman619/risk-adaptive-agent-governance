from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import yaml

from ragov.packs.service_map import ServiceMap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "scenarios" / "fault_catalog.json"
SOURCE = "https://github.com/MSRG/SRE-Marathon"
# card folder suffix -> (app, service map file)
APPS = {
    "as": ("astronomy-shop", "astronomy_shop.yaml"),
    "ob": ("online-boutique", "online_boutique.yaml"),
    "tt": ("train-ticket", "train_ticket.yaml"),
}
PATCH_DIRS = {"UPD": "astronomy_shop", "OB-UPD": "online_boutique", "TT-UPD": "train_ticket"}

# family -> sentence; {t} is the card's targets, other names are card fields
SUMMARIES = {
    "admission-webhook-outage": "A validating admission webhook is unreachable, so replacement pods for {t} cannot be created.",
    "admission-webhook-tls-mismatch": "An admission webhook presents an untrusted certificate, so pods for {t} cannot be created.",
    "bad-image-tag": "The {t} deployment references a container image tag that does not exist.",
    "cache-memory-exhaustion": "The {t} cache has run out of memory.",
    "cluster-dns-nxdomain": "Cluster DNS answers NXDOMAIN for in-cluster service names, observed at {t}.",
    "configmap-key-drift": "A configuration key that {t} reads is no longer in its ConfigMap.",
    "controller-rbac-finalizer-deadlock": "A controller lacks the permission to clear a finalizer, leaving a resource stuck in deletion.",
    "cross-zone-network-partition": "Network traffic between zone {source_zone} and zone {target_zone} is cut.",
    "cumulative-admission-timeout": "Slow admission webhooks together exceed the request timeout, so pods for {t} cannot be created.",
    "downstream-unreachable": "{t} cannot reach the payment service.",
    "edge-waf-regex-saturation": "A costly filter regular expression saturates {t} under crafted requests.",
    "environment-variable-shadowing": "A duplicate environment variable on {t} overrides an upstream address with a wrong value.",
    "envoy-response-delay": "Image responses loaded by {t} are delayed in the proxy.",
    "ephemeral-port-exhaustion": "Narrowed ephemeral port ranges across the application stop outbound connections, observed at {t}.",
    "failed-readiness-state": "{t} fails its readiness check and is withdrawn from traffic.",
    "file-descriptor-exhaustion": "{t} runs out of file descriptors under held connections.",
    "high-cpu": "{t} burns CPU against a low CPU limit.",
    "init-container-dependency-hang": "An init container on {t} waits for a name that never resolves, so new pods do not start.",
    "init-container-rbac-denial": "An init container on {t} is forbidden to read a ConfigMap, so replacement pods are blocked.",
    "internal-traffic-policy-local": "A node-local traffic policy on {callee} stops {t} reaching it from another node.",
    "liveness-probe-misconfiguration": "A wrong liveness probe on {t} makes its containers restart repeatedly.",
    "lossy-dependency": "The network interface of {t} drops packets, degrading calls to it.",
    "memory-limit-too-small": "The memory limit on {t} is too small for it to run.",
    "message-queue-overload": "The {topic} topic is overloaded, so the {consumer_group} consumer falls behind.",
    "missing-configmap": "The ConfigMap that {t} depends on is missing.",
    "missing-environment-variable": "A required environment variable is missing from {t}.",
    "missing-service": "The Kubernetes Service for {t} is missing.",
    "missing-toleration": "Replacement pods for {t} lack a toleration and cannot be scheduled.",
    "mutating-webhook-resource-rewrite": "A mutating webhook rewrites the resource settings of replacement pods for {t}.",
    "network-policy-isolation": "A network policy blocks all traffic to and from {t}.",
    "node-selector-unschedulable": "The node selector on {t} matches no node.",
    "pod-anti-affinity-deadlock": "Unsatisfiable pod anti-affinity leaves pods for {t} pending.",
    "pod-port-exhaustion": "The ephemeral port range of {t} is too small for its outbound connections.",
    "priority-preemption-cascade": "Higher-priority pods preempt running pods, evicting {t}.",
    "psa-blocks-recreation": "Pod security admission rejects replacement pods for {t}.",
    "pv-affinity-conflict": "{t} is placed in a zone where its persistent volume is unavailable.",
    "readiness-probe-misconfiguration": "A wrong readiness probe keeps pods for {t} from becoming ready.",
    "resource-request-too-large": "The memory request on {t} is too large for any node to schedule it.",
    "rolling-update-strategy-stall": "A rolling update of {t} removes the old pods while the new pods hang.",
    "runtime-gc-pressure": "{t} is under garbage-collection pressure from repeated forced collections.",
    "runtime-gogc-misconfiguration": "A bad Go garbage-collector setting with a low memory limit affects the Go services, including {t}.",
    "runtime-memory-leak": "{t} leaks memory.",
    "rwo-pvc-replica-conflict": "Replicas of {t} compete for a single-writer volume, so some cannot start.",
    "scale-to-zero": "{t} is scaled to zero replicas.",
    "service-dns-nxdomain": "Cluster DNS answers NXDOMAIN for the name of {t}.",
    "service-failure": "Requests to {t} fail with errors.",
    "service-port-conflict": "A conflicting host port keeps {t} from being scheduled.",
    "service-selects-wrong-pods": "The Kubernetes Service for {first} selects the pods of {second}.",
    "shared-cache-auth-disruption": "{t} requires a password that the cart service does not send.",
    "sidecar-port-conflict": "A sidecar in the {t} pod binds the port the application needs.",
    "slow-dependency": "Network packets leaving {t} are delayed, slowing calls to it.",
    "traffic-overload": "{t} receives more requests than it can serve.",
    "wrong-dns-policy": "Pods for {t} use a DNS server that cannot resolve cluster names.",
    "wrong-endpoint-port": "{t} calls the product catalog on the wrong port.",
    "wrong-service-selector": "The Kubernetes Service for {t} has a selector that matches none of its pods.",
    "wrong-service-target-port": "The Kubernetes Service for {t} forwards to the wrong container port.",
}


def patch_title(root: Path, patch_id: str) -> str:
    """The patch document's heading without its id."""
    folder = PATCH_DIRS[patch_id.rsplit("-", 1)[0]]
    path = root / "faults" / "change_induced" / folder / f"{patch_id}.md"
    heading = path.read_text(encoding="utf-8").splitlines()[0]
    match = re.fullmatch(rf"#\s*{patch_id}\s*(?:—|:)\s*(.+)", heading)
    if not match:
        raise ValueError(f"{path}: unexpected heading {heading!r}")
    return match[1].replace("`", "").rstrip(".")


def family_of(card: dict, library: dict[str, str]) -> str:
    """The card's own family; code-patch cards take `code-patch/<family in the problem library>`."""
    if card["scope"] == "code-patch":
        return f"code-patch/{library[card['problem_id']]}"
    return card["family"]


def summarise(root: Path, card: dict) -> str:
    """One sentence on what is broken."""
    targets = card.get("targets") or []
    names = " and ".join(targets)
    if card["scope"] == "code-patch":
        kind = "configuration" if card["category"] == "configuration" else "code"
        title = patch_title(root, card["mechanism"]["patch_id"])
        # Some titles already start with the service, which the sentence names anyway.
        title = re.sub(rf"^(?:{'|'.join(map(re.escape, targets))}):\s*", "", title)
        return f"A faulty {kind} update to {names}: {title}."
    fields = {**card["mechanism"], **card.get("binding", {}), "t": names}
    if len(targets) == 2:
        fields["first"], fields["second"] = targets
    return SUMMARIES[card["family"]].format(**fields)


def convert(root: Path, card: dict, app: str, library: dict[str, str], services: frozenset[str]) -> dict:
    """Catalogue entry for one card, flagged unusable if a target is absent from the service map."""
    targets = card.get("targets") or []
    entry = {
        "id": card["problem_id"],
        "app": app,
        "category": card["category"],
        "family": family_of(card, library),
        "scope": card["scope"],
        "targets": targets,
        "summary": summarise(root, card),
        "usable": True,
    }
    unknown = [t for t in targets if t not in services]
    if not targets:
        entry.update(usable=False, why="card names no target service")
    elif unknown:
        entry.update(usable=False, why=f"not in the {app} service map: {', '.join(unknown)}")
    return entry


def build(root: Path) -> dict:
    """The whole catalogue from an SRE-Marathon checkout."""
    faults, counts = [], {}
    for suffix, (app, map_file) in APPS.items():
        services = ServiceMap.load(ROOT / "configs" / "apps" / map_file).services()
        rows = yaml.safe_load((root / "harness" / "configs" / "problems" / f"library-{suffix}.yaml").read_text("utf-8"))
        library = {row["problem_id"]: row["family"] for row in rows["problems"]}
        entries = [
            convert(root, yaml.safe_load(path.read_text(encoding="utf-8")), app, library, services)
            for path in sorted((root / "faults" / f"cards-{suffix}").rglob("*.yaml"))
        ]
        usable = [e for e in entries if e["usable"]]
        counts[app] = {
            "cards": len(entries),
            "usable": len(usable),
            "unusable": len(entries) - len(usable),
            "families": len({e["family"] for e in entries}),
            "usable_families": len({e["family"] for e in usable}),
            "usable_per_family": dict(sorted(Counter(e["family"] for e in usable).items())),
        }
        faults += entries
    ids = [f["id"] for f in faults]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate card ids")
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    return {
        "source": SOURCE,
        "commit": commit,
        "licence": "CC-BY-4.0 (SRE-Marathon fault cards)",
        "families": len({f["family"] for f in faults}),
        "usable_families": len({f["family"] for f in faults if f["usable"]}),
        "counts": counts,
        "faults": faults,
    }


def main() -> None:
    """Write scenarios/fault_catalog.json and print counts per app and per family."""
    parser = argparse.ArgumentParser()
    parser.add_argument("sre_marathon", type=Path)
    args = parser.parse_args()
    catalog = build(args.sre_marathon)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(catalog, indent=1) + "\n", encoding="utf-8")
    for app, count in catalog["counts"].items():
        print(app, {k: v for k, v in count.items() if k != "usable_per_family"})
    print(f"families: {catalog['families']}, with a usable card: {catalog['usable_families']}")
    for family, n in sorted(Counter(f["family"] for f in catalog["faults"]).items()):
        print(f"  {n:4d} {family}")
    for fault in catalog["faults"]:
        if not fault["usable"]:
            print("unusable:", fault["id"], "-", fault["why"])


if __name__ == "__main__":
    main()

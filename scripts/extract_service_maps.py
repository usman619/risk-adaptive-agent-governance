from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

import yaml

OUT = Path(__file__).resolve().parents[1] / "configs" / "apps"


def commit_of(repo: Path) -> str:
    """Full SHA of the checked-out commit."""
    return subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def astronomy_shop(repo: Path) -> dict[str, tuple[str, set[str]]]:
    """Edges from the address, host and database variables in docker-compose.yml.

    `depends_on` is start-up order and is not read.
    """
    excluded = {"otel-collector", "jaeger", "grafana", "prometheus", "opensearch", "load-generator", "flagd-ui"}
    kinds = {"postgresql": "database", "valkey-cart": "cache", "kafka": "queue"}
    # The frontend's FLAGD_HOST goes unused server side: pages/_app.tsx has the browser reach flagd
    # through frontend-proxy, which already has that edge.
    unused = {("frontend", "flagd")}
    dotenv = {}
    for line in (repo / ".env").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.startswith("#"):
            key, value = line.split("=", 1)
            dotenv[key.strip()] = value.strip()

    def expand(value: str) -> str:
        """Substitute ${VAR} from .env until nothing changes."""
        previous = None
        while value != previous:
            previous, value = value, re.sub(r"\$\{(\w+)\}", lambda m: dotenv.get(m[1], ""), value)
        return value

    compose = yaml.safe_load((repo / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
    names = set(compose) - excluded
    services = {}
    for name in sorted(names):
        calls = set()
        for item in compose[name].get("environment") or []:
            key, has_value, value = item.partition("=")
            if not re.search(r"(_ADDR|_HOST|_BASE_URL|DB_CONNECTION_STRING)$", key):
                continue
            value = expand(value if has_value else dotenv.get(key, ""))
            calls |= {other for other in names - {name} if re.search(rf"(?<![\w-]){other}(?![\w-])", value)}
        services[name] = (kinds.get(name, "service"), {c for c in calls if (name, c) not in unused})
    return services


def online_boutique(repo: Path) -> dict[str, tuple[str, set[str]]]:
    """Edges from *_SERVICE_ADDR and REDIS_ADDR in kubernetes-manifests.

    Addresses of things with no manifest there (shopping assistant, telemetry collector) are dropped.
    """
    deployments = {}
    for path in sorted((repo / "kubernetes-manifests").glob("*.yaml")):
        for doc in yaml.safe_load_all(path.read_text(encoding="utf-8")):
            if doc and doc.get("kind") == "Deployment":
                deployments[doc["metadata"]["name"]] = doc["spec"]["template"]["spec"]["containers"]
    deployments.pop("loadgenerator", None)
    services = {}
    for name, containers in sorted(deployments.items()):
        calls = set()
        for container in containers:
            for env in container.get("env") or []:
                if env["name"].endswith("_SERVICE_ADDR") or env["name"] == "REDIS_ADDR":
                    calls.add(env["value"].split(":")[0])
        services[name] = ("cache" if name == "redis-cart" else "service", calls & set(deployments))
    return services


def strip_java_comments(text: str) -> str:
    """Remove // and /* */ comments while leaving string literals such as "http://" alone."""
    token = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?\*/', re.DOTALL)
    return token.sub(lambda m: "" if m[0].startswith("/") else m[0], text)


def read_uncommented(path: Path) -> str:
    """File text without whole-line # comments."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("#"))


def train_ticket(repo: Path) -> dict[str, tuple[str, set[str]]]:
    """Edges from Java getServiceUrl calls and datasource/registry/queue use, plus the gateway
    routes, the nginx dashboard and the Python and Node services.

    The per-service `ts-*-mysql` hosts are one `mysql` node, matching the fault cards.
    """
    names = sorted(p.name for p in repo.glob("ts-*") if p.is_dir() and p.name != "ts-common")
    services: dict[str, tuple[str, set[str]]] = {
        "mysql": ("database", set()),
        "nacos": ("service", set()),
        "rabbitmq": ("queue", set()),
    }
    for name in names:
        root, calls = repo / name, set()
        java = "\n".join(
            strip_java_comments(p.read_text(encoding="utf-8", errors="replace"))
            for p in sorted(root.glob("src/main/**/*.java"))
        )
        calls |= set(re.findall(r'getServiceUrl\(\s*"(ts-[\w-]+)"', java))
        if re.search(r"@RabbitListener|\b(?:Amqp|Rabbit)Template\b", java):
            calls.add("rabbitmq")
        for config in root.glob("src/main/resources/application.y*ml"):
            text = read_uncommented(config)
            if "jdbc:mysql" in text:
                calls.add("mysql")
            if "nacos:" in text:
                calls.add("nacos")
            calls |= set(re.findall(r"lb://(?:\$\{\w+:)?(ts-[\w-]+)", text))
        if (root / "nginx.conf").exists():
            calls |= set(re.findall(r"proxy_pass\s+http://(ts-[\w-]+)", read_uncommented(root / "nginx.conf")))
        if (root / "server.py").exists():
            text = read_uncommented(root / "server.py")
            calls |= set(re.findall(r"http://(ts-[\w-]+):\d+", text))
            if "pymysql.connect" in text:
                calls.add("mysql")
        if (root / "bin" / "db.js").exists():
            if "require('mysql')" in (root / "bin" / "db.js").read_text(encoding="utf-8"):
                calls.add("mysql")
        services[name] = ("service", calls - {name})
    return services


APPS = {
    "astronomy_shop": ("astronomy-shop", "otel-demo", "open-telemetry/opentelemetry-demo", "tag 2.2.0", astronomy_shop),
    "online_boutique": ("online-boutique", "ob", "GoogleCloudPlatform/microservices-demo", "tag v0.10.6", online_boutique),
    "train_ticket": ("train-ticket", "tt", "FudanSELab/train-ticket", "master", train_ticket),
}


def render(app: str, source: str, services: dict[str, tuple[str, set[str]]]) -> str:
    """The map as YAML, one service per line."""
    lines = [f"app: {app}", f"source: {source}", "services:"]
    for name, (kind, calls) in sorted(services.items()):
        lines.append(f"  {name}: {{kind: {kind}, calls: [{', '.join(sorted(calls))}]}}")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Write configs/apps/*.yaml from a folder holding the otel-demo, ob and tt checkouts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("checkouts", type=Path)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for stem, (app, folder, github, ref, extract) in APPS.items():
        repo = args.checkouts / folder
        source = f"https://github.com/{github}/tree/{commit_of(repo)} ({ref})"
        services = extract(repo)
        (OUT / f"{stem}.yaml").write_text(render(app, source, services), encoding="utf-8")
        print(f"{app}: {len(services)} services, {sum(len(c) for _, c in services.values())} edges")


if __name__ == "__main__":
    main()

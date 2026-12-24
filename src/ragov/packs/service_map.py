from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import yaml

KINDS = ("service", "database", "cache", "queue")


@dataclass(frozen=True)
class ServiceMap:
    """Services of one application and the directed `caller -> callee` edges between them."""

    app: str
    _kinds: dict[str, str]
    _calls: dict[str, frozenset[str]]
    _callers: dict[str, frozenset[str]]

    @classmethod
    def load(cls, path: str | Path) -> "ServiceMap":
        """Read a map from YAML; ValueError on an unknown kind or an edge to an unlisted service."""
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        kinds, calls = {}, {}
        for name, entry in data["services"].items():
            if entry["kind"] not in KINDS:
                raise ValueError(f"{path}: {name!r} has unknown kind {entry['kind']!r}")
            kinds[name] = entry["kind"]
            calls[name] = frozenset(entry.get("calls") or ())
        callers: dict[str, set[str]] = {name: set() for name in kinds}
        for caller, callees in calls.items():
            for callee in callees:
                if callee not in kinds:
                    raise ValueError(f"{path}: {caller!r} calls unlisted service {callee!r}")
                callers[callee].add(caller)
        return cls(data["app"], kinds, calls, {n: frozenset(c) for n, c in callers.items()})

    def _check(self, s: str) -> str:
        """Return `s`, or raise KeyError if it is not in this app."""
        if s not in self._kinds:
            raise KeyError(f"unknown service {s!r} in app {self.app!r}")
        return s

    def services(self) -> frozenset[str]:
        """All service names."""
        return frozenset(self._kinds)

    def kind(self, s: str) -> str:
        """One of KINDS."""
        return self._kinds[self._check(s)]

    def dependencies(self, s: str) -> frozenset[str]:
        """Direct callees."""
        return self._calls[self._check(s)]

    def callers(self, s: str) -> frozenset[str]:
        """Direct callers."""
        return self._callers[self._check(s)]

    def upstream(self, s: str) -> frozenset[str]:
        """Everything that can reach `s` along calls, not including `s`."""
        seen, stack = {self._check(s)}, [s]
        while stack:
            for caller in self._callers[stack.pop()] - seen:
                seen.add(caller)
                stack.append(caller)
        return frozenset(seen - {s})

    def distance(self, a: str, b: str) -> int | None:
        """Shortest number of calls from `a` to `b`; 0 if equal, None if unreachable."""
        self._check(a)
        self._check(b)
        seen, queue = {a}, deque([(a, 0)])
        while queue:
            node, hops = queue.popleft()
            if node == b:
                return hops
            for callee in self._calls[node] - seen:
                seen.add(callee)
                queue.append((callee, hops + 1))
        return None

    def adjacent(self, a: str, b: str) -> bool:
        """Same service, or a direct call edge in either direction."""
        self._check(a)
        self._check(b)
        return a == b or b in self._calls[a] or a in self._calls[b]

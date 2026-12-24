from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import rfc8785

GENESIS = "0" * 64


def _digest(entry: Mapping[str, Any]) -> str:
    return hashlib.sha256(rfc8785.dumps(entry)).hexdigest()


class AuditLog:
    """Property P5: every record holds the hash of the one before it (canonical JSON, SHA-256).

    Changing, dropping or reordering a record breaks the chain. Cutting off the end does not, so
    store `head` somewhere the log's owner cannot write.
    """

    def __init__(self, path: str | Path | None = None):
        self.records: list[dict[str, Any]] = []
        self.head = GENESIS
        self._file = open(path, "a", encoding="utf-8") if path else None

    def append(self, kind: str, body: Mapping[str, Any]) -> None:
        plain = json.loads(json.dumps({**body, "kind": kind, "prev": self.head}, default=_plain))
        plain["hash"] = self.head = _digest(plain)
        self.records.append(plain)
        if self._file:
            self._file.write(json.dumps(plain) + "\n")
            self._file.flush()

    def verify(self, expected_head: str | None = None) -> bool:
        """Recompute the chain. Pass the separately stored head to detect a cut-off end too."""
        prev = GENESIS
        for record in self.records:
            body = {k: v for k, v in record.items() if k != "hash"}
            if record.get("prev") != prev or record.get("hash") != _digest(body):
                return False
            prev = record["hash"]
        return expected_head is None or prev == expected_head


def _plain(value: Any) -> Any:
    """Sets become sorted lists so that equal records always give equal hashes."""
    return sorted(value) if isinstance(value, (set, frozenset)) else str(value)

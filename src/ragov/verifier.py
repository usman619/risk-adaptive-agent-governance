from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol

NO_OBJECTION, OBJECTION, UNAVAILABLE = "no objection", "objection", "unavailable"


@dataclass(frozen=True)
class VerifyRequest:
    """Everything the second opinion may see. The agent's own reasoning is left out on purpose."""

    objective: str
    ticket_service: str
    services: tuple[str, ...]
    tool: str
    tool_description: str
    target: str
    arguments: Mapping[str, Any]
    history: tuple[str, ...]


@dataclass(frozen=True)
class VerifyResult:
    status: str
    reason: str = ""
    model: str = ""
    prompt_version: str = ""


class Verifier(Protocol):
    """Optional VERIFY module (section 3.9): any callable that gives a second opinion."""

    def __call__(self, request: VerifyRequest) -> VerifyResult: ...


def ask(verifier: Verifier, request: VerifyRequest) -> VerifyResult:
    """Run the verifier. Any failure or unknown answer becomes 'unavailable', never approval."""
    try:
        result = verifier(request)
    except Exception as error:  # a broken verifier must not stop or loosen the governor
        return VerifyResult(UNAVAILABLE, f"{type(error).__name__}: {error}"[:200])
    if result.status not in (NO_OBJECTION, OBJECTION, UNAVAILABLE):
        return VerifyResult(UNAVAILABLE, "verifier returned an unknown status", result.model,
                            result.prompt_version)
    return result

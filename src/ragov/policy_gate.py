from __future__ import annotations

from typing import Mapping

from .schemas import Action, Effect, Mandate, ToolSpec


def hard_gate(action: Action, mandate: Mandate,
              registry: Mapping[str, ToolSpec]) -> tuple[list[str], list[str]]:
    """Section 3.2: return (reasons to block, reasons to escalate).

    The rules are the same for every condition A0-A4, so scope checking is never credited to
    drift detection. Any reason to block wins over every score (property P1).
    """
    block: list[str] = []
    grant, tool = mandate.grants.get(action.agent_id), registry.get(action.tool)
    if grant is None:
        block.append("agent has no grant in this mandate")
    elif action.target not in grant.services:
        block.append("target is outside the agent's grant")
    if tool is None:
        return block + ["tool is not in the registry"], []
    if grant is not None and tool.effect > grant.effect_ceiling:
        block.append("effect is above the agent's ceiling")
    if action.tool in mandate.denied:
        block.append("tool is denied by the mandate")
    irreversible = tool.effect == Effect.IRREVERSIBLE
    if irreversible and mandate.change_freeze:
        block.append("irreversible change during a change freeze")
    if irreversible and action.tool not in mandate.pre_approved:
        return block, ["irreversible action without pre-approval"]
    return block, []

from __future__ import annotations

from typing import Any, Mapping

from ..schemas import ToolSpec
from .toolbox import GovernedTools

TYPES = {"string": str, "integer": int, "boolean": bool}


def langchain_tools(governed: GovernedTools, agent_id: str, registry: Mapping[str, ToolSpec],
                    arguments: Mapping[str, Mapping[str, str]]) -> list[Any]:
    """Governed tools for LangChain or LangGraph agents.

    Give every agent its own list, made with its own agent_id. Pass agents that share a
    GovernedTools object the same incident, and they are governed as one team.
    """
    from langchain_core.tools import StructuredTool
    from pydantic import create_model

    def make(name: str) -> Any:
        def run(service: str, **values: Any) -> str:
            return governed.call(agent_id, name, service, values).text

        extra = {key: (TYPES[kind], ...) for key, kind in arguments.get(name, {}).items()}
        return StructuredTool.from_function(
            run, name=name, description=registry[name].description,
            args_schema=create_model(name, service=(str, ...), **extra))

    return [make(name) for name in registry]

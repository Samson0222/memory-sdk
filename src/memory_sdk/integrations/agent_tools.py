"""
Agent-tool integration wrappers for the Memory SDK.

Exposes SDK functionality as OpenAI function-calling / LangGraph compatible
tool schemas.  Each tool is defined as a plain Python dict (OpenAI format)
plus an async utility function that unpacks the tool arguments and routes
the call to a ``MemoryClient`` instance.

Tools:
  Search_Personal_History  — hybrid archive search for relevant memories.
  Delete_Memory            — permanent deletion of a specific memory record.

Usage example (OpenAI tool-use loop):
    tools = [SEARCH_PERSONAL_HISTORY_SCHEMA, DELETE_MEMORY_SCHEMA]
    # ... send to model, receive tool call ...
    result = await search_personal_history(client, user_id, tool_call.arguments)

Usage example (bound toolkit):
    toolkit = MemoryAgentToolkit(client, user_id)
    result = await toolkit.search_history(tool_call.arguments)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from memory_sdk.schemas import ExtractedFact

if TYPE_CHECKING:
    from memory_sdk.client import MemoryClient


# ── OpenAI function-calling schemas ──────────────────────────────────────────


SEARCH_PERSONAL_HISTORY_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "Search_Personal_History",
        "description": (
            "Search the user's personal memory archive for relevant historical information. "
            "Returns exact, high-fidelity records — never summaries."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language search string describing the information to retrieve.",
                },
                "before_date": {
                    "type": "string",
                    "description": (
                        "Return only records created before this date. Format: YYYY-MM-DD."
                    ),
                },
                "after_date": {
                    "type": "string",
                    "description": (
                        "Return only records created after this date. Format: YYYY-MM-DD."
                    ),
                },
            },
            "required": ["query"],
        },
    },
}

DELETE_MEMORY_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "Delete_Memory",
        "description": (
            "Permanently delete a specific memory record from the Deep Archive. "
            "This action is irreversible."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "memory_id": {
                    "type": "string",
                    "description": "The unique identifier (UUID) of the memory record to delete.",
                },
            },
            "required": ["memory_id"],
        },
    },
}


# ── Utility routing functions ─────────────────────────────────────────────────


def _parse_arguments(arguments: dict[str, Any] | str) -> dict[str, Any]:
    if isinstance(arguments, str):
        import json

        parsed = json.loads(arguments)
    else:
        parsed = arguments
    if not isinstance(parsed, dict):
        raise ValueError(
            f"Tool arguments must be a JSON object/dict, got {type(parsed).__name__}"
        )
    return parsed


async def search_personal_history(
    client: "MemoryClient",
    user_id: str,
    arguments: dict[str, Any] | str,
) -> list[ExtractedFact]:
    """Unpack tool arguments and route to ``MemoryClient.search()``.

    Args:
        client: Authenticated ``MemoryClient`` instance.
        user_id: Caller-supplied user identifier for scoping the search.
        arguments: Dict or JSON string of tool arguments as returned by the model.
            Must contain ``'query'``; ``'before_date'`` and ``'after_date'``
            are optional (each a ``YYYY-MM-DD`` string).

    Returns:
        Ranked list of ``ExtractedFact`` objects from the archive.
    """
    parsed_args = _parse_arguments(arguments)
    if "query" not in parsed_args:
        raise ValueError("Tool argument 'query' is required but missing.")
    query: str = parsed_args["query"]
    before_date: str | None = parsed_args.get("before_date")
    after_date: str | None = parsed_args.get("after_date")

    from datetime import datetime, timezone

    before: datetime | None = None
    after: datetime | None = None

    if before_date:
        dt = datetime.fromisoformat(before_date)
        before = (
            dt.astimezone(timezone.utc)
            if dt.tzinfo is not None
            else dt.replace(tzinfo=timezone.utc)
        )
    if after_date:
        dt = datetime.fromisoformat(after_date)
        after = (
            dt.astimezone(timezone.utc)
            if dt.tzinfo is not None
            else dt.replace(tzinfo=timezone.utc)
        )

    return await client.search(user_id=user_id, query=query, before=before, after=after)


async def delete_memory(
    client: "MemoryClient",
    user_id: str,
    arguments: dict[str, Any] | str,
) -> bool:
    """Unpack tool arguments and route to ``MemoryClient.delete_memory()``.

    Args:
        client: Authenticated ``MemoryClient`` instance.
        user_id: Caller-supplied user identifier (must own the record).
        arguments: Dict or JSON string of tool arguments as returned by the model.
            Must contain ``'memory_id'``.

    Returns:
        ``True`` if the record was found and deleted; ``False`` otherwise.
    """
    parsed_args = _parse_arguments(arguments)
    if "memory_id" not in parsed_args:
        raise ValueError("Tool argument 'memory_id' is required but missing.")
    memory_id: str = parsed_args["memory_id"]
    return await client.delete_memory(user_id=user_id, memory_id=memory_id)


# ── Bound toolkit ─────────────────────────────────────────────────────────────


class MemoryAgentToolkit:
    """Bound agent toolkit that scopes all tool calls to a single (client, user_id) pair.

    Eliminates the need to thread ``user_id`` through every tool-calling step in
    an orchestration node — initialise once, call freely.

    Args:
        client: Authenticated ``MemoryClient`` instance.
        user_id: The user identifier to scope all calls to.

    Example::

        toolkit = MemoryAgentToolkit(client, user_id)
        result = await toolkit.search_history({"query": "Python debugging"})
    """

    def __init__(self, client: "MemoryClient", user_id: str) -> None:
        self._client = client
        self._user_id = user_id

    @property
    def tool_schemas(self) -> list[dict[str, Any]]:
        """Return all tool schemas registered on this toolkit."""
        return [SEARCH_PERSONAL_HISTORY_SCHEMA, DELETE_MEMORY_SCHEMA]

    async def search_history(
        self, arguments: dict[str, Any] | str
    ) -> list[ExtractedFact]:
        """Route a ``Search_Personal_History`` tool call to the archive.

        Args:
            arguments: Tool arguments from the model (dict or JSON string).  Must contain ``'query'``;
                ``'before_date'`` and ``'after_date'`` are optional.

        Returns:
            Ranked list of ``ExtractedFact`` objects.
        """
        return await search_personal_history(self._client, self._user_id, arguments)

    async def delete_memory(self, arguments: dict[str, Any] | str) -> bool:
        """Route a ``Delete_Memory`` tool call to the archive.

        Args:
            arguments: Tool arguments from the model (dict or JSON string).  Must contain ``'memory_id'``.

        Returns:
            ``True`` if the record was deleted; ``False`` if not found.
        """
        return await delete_memory(self._client, self._user_id, arguments)

"""
Phase 5 — agent_tools integration wrapper tests.

Coverage:
  - SEARCH_PERSONAL_HISTORY_SCHEMA: name, description, parameters, required fields.
  - DELETE_MEMORY_SCHEMA: name, description, parameters, required fields.
  - search_personal_history(): unpacks args and routes to client.search().
  - delete_memory(): unpacks args and routes to client.delete_memory().
  - MemoryAgentToolkit: bound (client, user_id) convenience wrapper.

All MemoryClient calls are mocked — no real storage or credentials required.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from memory_sdk.integrations.agent_tools import (
    DELETE_MEMORY_SCHEMA,
    SEARCH_PERSONAL_HISTORY_SCHEMA,
    MemoryAgentToolkit,
    _parse_arguments,
    delete_memory,
    search_personal_history,
)
from memory_sdk.schemas import ExtractedFact


# ── Helpers ───────────────────────────────────────────────────────────────────


def _make_fact() -> ExtractedFact:
    return ExtractedFact(
        user_id="user1",
        session_id="sess1",
        fact_text="FastAPI replaced Flask as the backend framework.",
        importance_score=0.9,
    )


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def mock_client() -> AsyncMock:
    client = AsyncMock()
    client.search.return_value = []
    client.delete_memory.return_value = True
    return client


# ── SEARCH_PERSONAL_HISTORY_SCHEMA ────────────────────────────────────────────


def test_search_schema_has_correct_name() -> None:
    """Schema name must be exactly 'Search_Personal_History'."""
    assert (
        SEARCH_PERSONAL_HISTORY_SCHEMA["function"]["name"] == "Search_Personal_History"
    )


def test_search_schema_has_description() -> None:
    """Schema must include a non-empty description."""
    assert "description" in SEARCH_PERSONAL_HISTORY_SCHEMA["function"]
    assert len(SEARCH_PERSONAL_HISTORY_SCHEMA["function"]["description"]) > 0


def test_search_schema_has_parameters() -> None:
    """Schema must define a parameters object."""
    assert "parameters" in SEARCH_PERSONAL_HISTORY_SCHEMA["function"]


def test_search_schema_parameters_type_is_object() -> None:
    """The parameters section must declare type='object'."""
    assert SEARCH_PERSONAL_HISTORY_SCHEMA["function"]["parameters"]["type"] == "object"


def test_search_schema_has_query_property() -> None:
    """Schema properties must include 'query'."""
    props = SEARCH_PERSONAL_HISTORY_SCHEMA["function"]["parameters"]["properties"]
    assert "query" in props


def test_search_schema_query_type_is_string() -> None:
    """'query' property must be typed as string."""
    props = SEARCH_PERSONAL_HISTORY_SCHEMA["function"]["parameters"]["properties"]
    assert props["query"]["type"] == "string"


def test_search_schema_requires_query() -> None:
    """'query' must appear in the required array."""
    required = SEARCH_PERSONAL_HISTORY_SCHEMA["function"]["parameters"].get(
        "required", []
    )
    assert "query" in required


def test_search_schema_has_before_date_property() -> None:
    """Schema properties must include 'before_date'."""
    props = SEARCH_PERSONAL_HISTORY_SCHEMA["function"]["parameters"]["properties"]
    assert "before_date" in props


def test_search_schema_has_after_date_property() -> None:
    """Schema properties must include 'after_date'."""
    props = SEARCH_PERSONAL_HISTORY_SCHEMA["function"]["parameters"]["properties"]
    assert "after_date" in props


def test_search_schema_before_date_is_optional() -> None:
    """'before_date' must NOT appear in the required array."""
    required = SEARCH_PERSONAL_HISTORY_SCHEMA["function"]["parameters"].get(
        "required", []
    )
    assert "before_date" not in required


def test_search_schema_after_date_is_optional() -> None:
    """'after_date' must NOT appear in the required array."""
    required = SEARCH_PERSONAL_HISTORY_SCHEMA["function"]["parameters"].get(
        "required", []
    )
    assert "after_date" not in required


def test_search_schema_before_date_has_description() -> None:
    """'before_date' property must have a description."""
    props = SEARCH_PERSONAL_HISTORY_SCHEMA["function"]["parameters"]["properties"]
    assert "description" in props["before_date"]


def test_search_schema_after_date_has_description() -> None:
    """'after_date' property must have a description."""
    props = SEARCH_PERSONAL_HISTORY_SCHEMA["function"]["parameters"]["properties"]
    assert "description" in props["after_date"]


def test_search_schema_no_date_filter_property() -> None:
    """The old composite 'date_filter' field must NOT appear in the schema."""
    props = SEARCH_PERSONAL_HISTORY_SCHEMA["function"]["parameters"]["properties"]
    assert "date_filter" not in props


# ── DELETE_MEMORY_SCHEMA ──────────────────────────────────────────────────────


def test_delete_schema_has_correct_name() -> None:
    """Schema name must be exactly 'Delete_Memory'."""
    assert DELETE_MEMORY_SCHEMA["function"]["name"] == "Delete_Memory"


def test_delete_schema_has_description() -> None:
    """Schema must include a non-empty description."""
    assert "description" in DELETE_MEMORY_SCHEMA["function"]
    assert len(DELETE_MEMORY_SCHEMA["function"]["description"]) > 0


def test_delete_schema_has_parameters() -> None:
    """Schema must define a parameters object."""
    assert "parameters" in DELETE_MEMORY_SCHEMA["function"]


def test_delete_schema_parameters_type_is_object() -> None:
    """The parameters section must declare type='object'."""
    assert DELETE_MEMORY_SCHEMA["function"]["parameters"]["type"] == "object"


def test_delete_schema_has_memory_id_property() -> None:
    """Schema properties must include 'memory_id'."""
    props = DELETE_MEMORY_SCHEMA["function"]["parameters"]["properties"]
    assert "memory_id" in props


def test_delete_schema_memory_id_type_is_string() -> None:
    """'memory_id' property must be typed as string."""
    props = DELETE_MEMORY_SCHEMA["function"]["parameters"]["properties"]
    assert props["memory_id"]["type"] == "string"


def test_delete_schema_requires_memory_id() -> None:
    """'memory_id' must appear in the required array."""
    required = DELETE_MEMORY_SCHEMA["function"]["parameters"].get("required", [])
    assert "memory_id" in required


# ── search_personal_history() routing ────────────────────────────────────────


@pytest.mark.asyncio
async def test_search_routes_to_client_search(mock_client: AsyncMock) -> None:
    """search_personal_history() must call client.search exactly once."""
    await search_personal_history(mock_client, "user1", {"query": "FastAPI migration"})
    mock_client.search.assert_called_once()


@pytest.mark.asyncio
async def test_search_passes_query_text(mock_client: AsyncMock) -> None:
    """The query string from arguments is forwarded to client.search."""
    await search_personal_history(mock_client, "user1", {"query": "Python debugging"})
    call = mock_client.search.call_args
    all_vals = list(call.args) + list(call.kwargs.values())
    assert "Python debugging" in all_vals


@pytest.mark.asyncio
async def test_search_passes_user_id(mock_client: AsyncMock) -> None:
    """The user_id parameter is forwarded to client.search."""
    await search_personal_history(mock_client, "alice", {"query": "test"})
    call = mock_client.search.call_args
    all_vals = list(call.args) + list(call.kwargs.values())
    assert "alice" in all_vals


@pytest.mark.asyncio
async def test_search_passes_before_date(mock_client: AsyncMock) -> None:
    """before_date is assembled into a 'before:' date_filter and forwarded to client.search."""
    await search_personal_history(
        mock_client, "user1", {"query": "test", "before_date": "2024-06-01"}
    )
    call = mock_client.search.call_args
    assert call.kwargs["before"].strftime("%Y-%m-%d") == "2024-06-01"


@pytest.mark.asyncio
async def test_search_passes_after_date(mock_client: AsyncMock) -> None:
    """after_date is assembled into an 'after:' date_filter and forwarded to client.search."""
    await search_personal_history(
        mock_client, "user1", {"query": "test", "after_date": "2024-01-01"}
    )
    call = mock_client.search.call_args
    assert call.kwargs["after"].strftime("%Y-%m-%d") == "2024-01-01"


@pytest.mark.asyncio
async def test_search_works_without_date_filter(mock_client: AsyncMock) -> None:
    """date_filter is optional — no error when absent from arguments."""
    await search_personal_history(mock_client, "user1", {"query": "test"})
    mock_client.search.assert_called_once()


@pytest.mark.asyncio
async def test_search_returns_results_from_client(mock_client: AsyncMock) -> None:
    """search_personal_history() propagates the list returned by client.search."""
    fact = _make_fact()
    mock_client.search.return_value = [fact]
    result = await search_personal_history(mock_client, "user1", {"query": "test"})
    assert result == [fact]


@pytest.mark.asyncio
async def test_search_returns_empty_list_when_no_results(
    mock_client: AsyncMock,
) -> None:
    """search_personal_history() returns [] when client.search returns []."""
    mock_client.search.return_value = []
    result = await search_personal_history(mock_client, "user1", {"query": "test"})
    assert result == []


# ── delete_memory() routing ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_delete_routes_to_client_delete_memory(mock_client: AsyncMock) -> None:
    """delete_memory() must call client.delete_memory exactly once."""
    await delete_memory(mock_client, "user1", {"memory_id": "mem-123"})
    mock_client.delete_memory.assert_called_once()


@pytest.mark.asyncio
async def test_delete_passes_user_id(mock_client: AsyncMock) -> None:
    """The user_id parameter is forwarded to client.delete_memory."""
    await delete_memory(mock_client, "alice", {"memory_id": "mem-456"})
    call = mock_client.delete_memory.call_args
    all_vals = list(call.args) + list(call.kwargs.values())
    assert "alice" in all_vals


@pytest.mark.asyncio
async def test_delete_passes_memory_id(mock_client: AsyncMock) -> None:
    """The memory_id from arguments is forwarded to client.delete_memory."""
    await delete_memory(mock_client, "user1", {"memory_id": "mem-789"})
    call = mock_client.delete_memory.call_args
    all_vals = list(call.args) + list(call.kwargs.values())
    assert "mem-789" in all_vals


@pytest.mark.asyncio
async def test_delete_returns_true_on_success(mock_client: AsyncMock) -> None:
    """delete_memory() propagates True returned by client.delete_memory."""
    mock_client.delete_memory.return_value = True
    result = await delete_memory(mock_client, "user1", {"memory_id": "mem-123"})
    assert result is True


@pytest.mark.asyncio
async def test_delete_returns_false_when_not_found(mock_client: AsyncMock) -> None:
    """delete_memory() propagates False when the record does not exist."""
    mock_client.delete_memory.return_value = False
    result = await delete_memory(mock_client, "user1", {"memory_id": "nonexistent"})
    assert result is False


# ── MemoryAgentToolkit ────────────────────────────────────────────────────────


@pytest.fixture
def toolkit(mock_client: AsyncMock) -> MemoryAgentToolkit:
    return MemoryAgentToolkit(mock_client, "alice")


def test_toolkit_tool_schemas_contains_search(toolkit: MemoryAgentToolkit) -> None:
    """tool_schemas must include the Search_Personal_History schema."""
    names = [s["function"]["name"] for s in toolkit.tool_schemas]
    assert "Search_Personal_History" in names


def test_toolkit_tool_schemas_contains_delete(toolkit: MemoryAgentToolkit) -> None:
    """tool_schemas must include the Delete_Memory schema."""
    names = [s["function"]["name"] for s in toolkit.tool_schemas]
    assert "Delete_Memory" in names


@pytest.mark.asyncio
async def test_toolkit_search_history_routes_to_client(
    toolkit: MemoryAgentToolkit, mock_client: AsyncMock
) -> None:
    """toolkit.search_history() must call client.search exactly once."""
    await toolkit.search_history({"query": "test"})
    mock_client.search.assert_called_once()


@pytest.mark.asyncio
async def test_toolkit_search_history_uses_bound_user_id(
    toolkit: MemoryAgentToolkit, mock_client: AsyncMock
) -> None:
    """toolkit.search_history() uses the user_id bound at construction."""
    await toolkit.search_history({"query": "test"})
    call = mock_client.search.call_args
    all_vals = list(call.args) + list(call.kwargs.values())
    assert "alice" in all_vals


@pytest.mark.asyncio
async def test_toolkit_search_history_returns_results(
    toolkit: MemoryAgentToolkit, mock_client: AsyncMock
) -> None:
    """toolkit.search_history() propagates results from client.search."""
    fact = _make_fact()
    mock_client.search.return_value = [fact]
    result = await toolkit.search_history({"query": "test"})
    assert result == [fact]


@pytest.mark.asyncio
async def test_toolkit_delete_memory_routes_to_client(
    toolkit: MemoryAgentToolkit, mock_client: AsyncMock
) -> None:
    """toolkit.delete_memory() must call client.delete_memory exactly once."""
    await toolkit.delete_memory({"memory_id": "mem-abc"})
    mock_client.delete_memory.assert_called_once()


@pytest.mark.asyncio
async def test_toolkit_delete_memory_uses_bound_user_id(
    toolkit: MemoryAgentToolkit, mock_client: AsyncMock
) -> None:
    """toolkit.delete_memory() uses the user_id bound at construction."""
    await toolkit.delete_memory({"memory_id": "mem-abc"})
    call = mock_client.delete_memory.call_args
    all_vals = list(call.args) + list(call.kwargs.values())
    assert "alice" in all_vals


@pytest.mark.asyncio
async def test_toolkit_delete_memory_returns_true(
    toolkit: MemoryAgentToolkit, mock_client: AsyncMock
) -> None:
    """toolkit.delete_memory() propagates True from client.delete_memory."""
    mock_client.delete_memory.return_value = True
    result = await toolkit.delete_memory({"memory_id": "mem-abc"})
    assert result is True


@pytest.mark.asyncio
async def test_search_accepts_json_string_arguments(mock_client: AsyncMock) -> None:
    """search_personal_history() can parse a JSON string arguments payload."""
    import json

    args_json = json.dumps({"query": "FastAPI migration", "before_date": "2024-06-01"})
    await search_personal_history(mock_client, "user1", args_json)
    mock_client.search.assert_called_once()
    call = mock_client.search.call_args
    assert call.kwargs["before"].strftime("%Y-%m-%d") == "2024-06-01"


@pytest.mark.asyncio
async def test_delete_accepts_json_string_arguments(mock_client: AsyncMock) -> None:
    """delete_memory() can parse a JSON string arguments payload."""
    import json

    args_json = json.dumps({"memory_id": "mem-123"})
    await delete_memory(mock_client, "user1", args_json)
    mock_client.delete_memory.assert_called_once()
    call = mock_client.delete_memory.call_args
    assert "mem-123" in str(call)


# ── _parse_arguments validation ───────────────────────────────────────────────


def test_parse_arguments_rejects_json_array() -> None:
    """_parse_arguments raises ValueError when given a JSON array string."""
    with pytest.raises(ValueError, match="dict"):
        _parse_arguments('["a", "b"]')


def test_parse_arguments_rejects_json_scalar() -> None:
    """_parse_arguments raises ValueError when given a JSON scalar string."""
    with pytest.raises(ValueError, match="dict"):
        _parse_arguments("42")


def test_parse_arguments_rejects_json_null() -> None:
    """_parse_arguments raises ValueError when given a JSON null string."""
    with pytest.raises(ValueError, match="dict"):
        _parse_arguments("null")


def test_parse_arguments_accepts_dict() -> None:
    """_parse_arguments passes through a valid dict."""
    result = _parse_arguments({"query": "test"})
    assert result == {"query": "test"}


def test_parse_arguments_accepts_json_object_string() -> None:
    """_parse_arguments parses a valid JSON object string."""
    import json

    result = _parse_arguments(json.dumps({"query": "test"}))
    assert result == {"query": "test"}

"""
Phase 5 — MemoryClient tests.

Coverage:
  - RUN_MODE='server' rejects empty / whitespace user_id on every public method.
  - RUN_MODE='local' allows valid user_id through without error.
  - ingest() routes payload to worker.consolidate() and returns its result.
  - search() builds a SearchQuery and routes it to archive.hybrid_search().
  - get_state() routes to substrate.get_sections() with correct args.
  - delete_memory() routes to archive.delete() and returns its result.
  - Client reads run_mode from the injected MemoryConfig.

All underlying engines are mocked so no real storage or LLM credentials are needed.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from memory_sdk.client import MemoryClient
from memory_sdk.config import MemoryConfig
from memory_sdk.schemas import (
    ChatMessage,
    ExtractedFact,
    MemoryPayload,
    SubstrateSection,
)


# ── Helpers ───────────────────────────────────────────────────────────────────


def _make_payload(user_id: str = "user1", session_id: str = "sess1") -> MemoryPayload:
    return MemoryPayload(
        user_id=user_id,
        session_id=session_id,
        messages=[
            ChatMessage(role="user", content="Hello"),
            ChatMessage(role="assistant", content="Hi there"),
        ],
    )


def _make_fact(user_id: str = "user1", session_id: str = "sess1") -> ExtractedFact:
    return ExtractedFact(
        user_id=user_id,
        session_id=session_id,
        fact_text="The backend was migrated from Flask to FastAPI.",
        importance_score=0.9,
    )


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def mock_archive() -> AsyncMock:
    archive = AsyncMock()
    archive.ingest.return_value = ["id-1"]
    archive.hybrid_search.return_value = []
    archive.delete.return_value = True
    return archive


@pytest.fixture
def mock_substrate() -> AsyncMock:
    substrate = AsyncMock()
    substrate.get_sections.return_value = []
    return substrate


@pytest.fixture
def mock_worker() -> AsyncMock:
    worker = AsyncMock()
    worker.consolidate.return_value = []
    return worker


@pytest.fixture
def local_client(
    mock_archive: AsyncMock, mock_substrate: AsyncMock, mock_worker: AsyncMock
) -> MemoryClient:
    cfg = MemoryConfig(RUN_MODE="local")
    return MemoryClient(
        settings=cfg,
        _archive=mock_archive,
        _substrate=mock_substrate,
        _worker=mock_worker,
    )


@pytest.fixture
def server_client(
    mock_archive: AsyncMock, mock_substrate: AsyncMock, mock_worker: AsyncMock
) -> MemoryClient:
    cfg = MemoryConfig(RUN_MODE="server")
    return MemoryClient(
        settings=cfg,
        _archive=mock_archive,
        _substrate=mock_substrate,
        _worker=mock_worker,
    )


# ── RUN_MODE='server' validation ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_server_mode_rejects_empty_user_id_on_ingest(
    server_client: MemoryClient,
) -> None:
    """RUN_MODE='server' must raise ValueError when ingest payload has empty user_id."""
    payload = _make_payload(user_id="")
    with pytest.raises(ValueError, match="user_id"):
        await server_client.ingest(payload)


@pytest.mark.asyncio
async def test_server_mode_rejects_whitespace_user_id_on_ingest(
    server_client: MemoryClient,
) -> None:
    """RUN_MODE='server' must raise ValueError when ingest payload user_id is whitespace-only."""
    payload = _make_payload(user_id="   ")
    with pytest.raises(ValueError, match="user_id"):
        await server_client.ingest(payload)


@pytest.mark.asyncio
async def test_server_mode_rejects_empty_user_id_on_search(
    server_client: MemoryClient,
) -> None:
    """RUN_MODE='server' must raise ValueError when search user_id is empty."""
    with pytest.raises(ValueError, match="user_id"):
        await server_client.search(user_id="", query="test")


@pytest.mark.asyncio
async def test_server_mode_rejects_whitespace_user_id_on_search(
    server_client: MemoryClient,
) -> None:
    """RUN_MODE='server' must raise ValueError when search user_id is whitespace-only."""
    with pytest.raises(ValueError, match="user_id"):
        await server_client.search(user_id="  ", query="test")


@pytest.mark.asyncio
async def test_server_mode_rejects_empty_user_id_on_get_state(
    server_client: MemoryClient,
) -> None:
    """RUN_MODE='server' must raise ValueError when get_state user_id is empty."""
    with pytest.raises(ValueError, match="user_id"):
        await server_client.get_state(user_id="")


@pytest.mark.asyncio
async def test_server_mode_rejects_whitespace_user_id_on_get_state(
    server_client: MemoryClient,
) -> None:
    """RUN_MODE='server' must raise ValueError when get_state user_id is whitespace-only."""
    with pytest.raises(ValueError, match="user_id"):
        await server_client.get_state(user_id="  ")


@pytest.mark.asyncio
async def test_server_mode_rejects_empty_user_id_on_delete_memory(
    server_client: MemoryClient,
) -> None:
    """RUN_MODE='server' must raise ValueError when delete_memory user_id is empty."""
    with pytest.raises(ValueError, match="user_id"):
        await server_client.delete_memory(user_id="", memory_id="mem-1")


@pytest.mark.asyncio
async def test_server_mode_rejects_whitespace_user_id_on_delete_memory(
    server_client: MemoryClient,
) -> None:
    """RUN_MODE='server' must raise ValueError when delete_memory user_id is whitespace-only."""
    with pytest.raises(ValueError, match="user_id"):
        await server_client.delete_memory(user_id="  ", memory_id="mem-1")


@pytest.mark.asyncio
async def test_server_mode_allows_valid_user_id(
    server_client: MemoryClient, mock_worker: AsyncMock
) -> None:
    """RUN_MODE='server' must not raise for a well-formed user_id."""
    payload = _make_payload(user_id="alice")
    await server_client.ingest(payload)
    mock_worker.consolidate.assert_called_once_with(payload)


# ── RUN_MODE='local' (no validation) ─────────────────────────────────────────


@pytest.mark.asyncio
async def test_local_mode_routes_ingest_with_valid_user_id(
    local_client: MemoryClient, mock_worker: AsyncMock
) -> None:
    """In local mode, ingest routes to worker.consolidate without error."""
    payload = _make_payload(user_id="alice")
    await local_client.ingest(payload)
    mock_worker.consolidate.assert_called_once_with(payload)


@pytest.mark.asyncio
async def test_local_mode_routes_search(
    local_client: MemoryClient, mock_archive: AsyncMock
) -> None:
    """In local mode, search routes to archive.hybrid_search without error."""
    await local_client.search(user_id="alice", query="test query")
    mock_archive.hybrid_search.assert_called_once()


@pytest.mark.asyncio
async def test_local_mode_routes_get_state(
    local_client: MemoryClient, mock_substrate: AsyncMock
) -> None:
    """In local mode, get_state routes to substrate.get_sections without error."""
    await local_client.get_state(user_id="alice")
    mock_substrate.get_sections.assert_called_once()


# ── ingest() routing ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_ingest_calls_worker_consolidate(
    local_client: MemoryClient, mock_worker: AsyncMock
) -> None:
    """ingest() must delegate to worker.consolidate with the exact payload."""
    payload = _make_payload()
    await local_client.ingest(payload)
    mock_worker.consolidate.assert_called_once_with(payload)


@pytest.mark.asyncio
async def test_ingest_returns_facts_from_worker(
    local_client: MemoryClient, mock_worker: AsyncMock
) -> None:
    """ingest() returns whatever list worker.consolidate returns."""
    fact = _make_fact()
    mock_worker.consolidate.return_value = [fact]
    result = await local_client.ingest(_make_payload())
    assert result == [fact]


@pytest.mark.asyncio
async def test_ingest_returns_empty_list_when_worker_extracts_nothing(
    local_client: MemoryClient, mock_worker: AsyncMock
) -> None:
    """ingest() returns [] when the worker produces no facts."""
    mock_worker.consolidate.return_value = []
    result = await local_client.ingest(_make_payload())
    assert result == []


# ── search() routing ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_search_calls_archive_hybrid_search(
    local_client: MemoryClient, mock_archive: AsyncMock
) -> None:
    """search() must call archive.hybrid_search exactly once."""
    await local_client.search(user_id="user1", query="test")
    mock_archive.hybrid_search.assert_called_once()


@pytest.mark.asyncio
async def test_search_passes_user_id_to_query(
    local_client: MemoryClient, mock_archive: AsyncMock
) -> None:
    """The SearchQuery passed to hybrid_search must carry the correct user_id."""
    await local_client.search(user_id="alice", query="test")
    query_obj = mock_archive.hybrid_search.call_args[0][0]
    assert query_obj.user_id == "alice"


@pytest.mark.asyncio
async def test_search_passes_query_text(
    local_client: MemoryClient, mock_archive: AsyncMock
) -> None:
    """The SearchQuery passed to hybrid_search must carry the correct query string."""
    await local_client.search(user_id="user1", query="python asyncio")
    query_obj = mock_archive.hybrid_search.call_args[0][0]
    assert query_obj.query == "python asyncio"


@pytest.mark.asyncio
async def test_search_passes_top_k(
    local_client: MemoryClient, mock_archive: AsyncMock
) -> None:
    """top_k is forwarded to the SearchQuery."""
    await local_client.search(user_id="user1", query="test", top_k=5)
    query_obj = mock_archive.hybrid_search.call_args[0][0]
    assert query_obj.top_k == 5


@pytest.mark.asyncio
async def test_search_passes_offset(
    local_client: MemoryClient, mock_archive: AsyncMock
) -> None:
    """offset is forwarded to the SearchQuery for pagination."""
    await local_client.search(user_id="user1", query="test", offset=20)
    query_obj = mock_archive.hybrid_search.call_args[0][0]
    assert query_obj.offset == 20


@pytest.mark.asyncio
async def test_search_returns_results_from_archive(
    local_client: MemoryClient, mock_archive: AsyncMock
) -> None:
    """search() returns whatever list archive.hybrid_search returns."""
    fact = _make_fact()
    mock_archive.hybrid_search.return_value = [fact]
    result = await local_client.search(user_id="user1", query="test")
    assert result == [fact]


@pytest.mark.asyncio
async def test_search_with_before(
    local_client: MemoryClient, mock_archive: AsyncMock
) -> None:
    """passing before kwargs populates the SearchQuery.before field."""
    from datetime import datetime, timezone
    await local_client.search(
        user_id="user1", query="test", before=datetime(2024, 6, 1, tzinfo=timezone.utc)
    )
    query_obj = mock_archive.hybrid_search.call_args[0][0]
    assert query_obj.before is not None
    assert query_obj.before.year == 2024
    assert query_obj.before.month == 6


@pytest.mark.asyncio
async def test_search_with_after(
    local_client: MemoryClient, mock_archive: AsyncMock
) -> None:
    """passing after kwarg populates the SearchQuery.after field."""
    from datetime import datetime, timezone
    await local_client.search(
        user_id="user1", query="test", after=datetime(2024, 1, 15, tzinfo=timezone.utc)
    )
    query_obj = mock_archive.hybrid_search.call_args[0][0]
    assert query_obj.after is not None
    assert query_obj.after.year == 2024
    assert query_obj.after.month == 1


@pytest.mark.asyncio
async def test_search_without_date_filter_leaves_temporal_fields_none(
    local_client: MemoryClient, mock_archive: AsyncMock
) -> None:
    """When no date_filter is given, before and after remain None."""
    await local_client.search(user_id="user1", query="test")
    query_obj = mock_archive.hybrid_search.call_args[0][0]
    assert query_obj.before is None
    assert query_obj.after is None


# ── get_state() routing ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_get_state_calls_substrate_get_sections(
    local_client: MemoryClient, mock_substrate: AsyncMock
) -> None:
    """get_state() must call substrate.get_sections exactly once."""
    await local_client.get_state(user_id="user1")
    mock_substrate.get_sections.assert_called_once()


@pytest.mark.asyncio
async def test_get_state_passes_user_id(
    local_client: MemoryClient, mock_substrate: AsyncMock
) -> None:
    """get_state() passes the user_id to substrate.get_sections."""
    await local_client.get_state(user_id="alice")
    mock_substrate.get_sections.assert_called_once_with("alice", None)


@pytest.mark.asyncio
async def test_get_state_passes_section_names(
    local_client: MemoryClient, mock_substrate: AsyncMock
) -> None:
    """get_state() forwards section_names to substrate.get_sections."""
    await local_client.get_state(user_id="user1", section_names=["Stack", "Goals"])
    mock_substrate.get_sections.assert_called_once_with("user1", ["Stack", "Goals"])


@pytest.mark.asyncio
async def test_get_state_returns_sections(
    local_client: MemoryClient, mock_substrate: AsyncMock
) -> None:
    """get_state() returns whatever list substrate.get_sections returns."""
    section = SubstrateSection(section_name="Stack", content="Python + FastAPI")
    mock_substrate.get_sections.return_value = [section]
    result = await local_client.get_state(user_id="user1")
    assert result == [section]


# ── delete_memory() routing ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_delete_memory_calls_archive_delete(
    local_client: MemoryClient, mock_archive: AsyncMock
) -> None:
    """delete_memory() must delegate to archive.delete with correct args."""
    await local_client.delete_memory(user_id="user1", memory_id="mem-123")
    mock_archive.delete.assert_called_once_with("user1", "mem-123")


@pytest.mark.asyncio
async def test_delete_memory_returns_true_on_success(
    local_client: MemoryClient, mock_archive: AsyncMock
) -> None:
    """delete_memory() propagates True from archive.delete."""
    mock_archive.delete.return_value = True
    result = await local_client.delete_memory(user_id="user1", memory_id="mem-123")
    assert result is True


@pytest.mark.asyncio
async def test_delete_memory_returns_false_when_not_found(
    local_client: MemoryClient, mock_archive: AsyncMock
) -> None:
    """delete_memory() propagates False from archive.delete when the record is absent."""
    mock_archive.delete.return_value = False
    result = await local_client.delete_memory(user_id="user1", memory_id="nonexistent")
    assert result is False


# ── Construction: reads run_mode from MemoryConfig ────────────────────────────


def test_client_reads_server_run_mode_from_settings() -> None:
    """MemoryClient stores the run_mode from the injected MemoryConfig."""
    cfg = MemoryConfig(RUN_MODE="server")
    client = MemoryClient(
        settings=cfg,
        _archive=AsyncMock(),
        _substrate=AsyncMock(),
        _worker=AsyncMock(),
    )
    assert client._run_mode == "server"


def test_client_reads_local_run_mode_from_settings() -> None:
    """MemoryClient stores local run_mode from the injected MemoryConfig."""
    cfg = MemoryConfig(RUN_MODE="local")
    client = MemoryClient(
        settings=cfg,
        _archive=AsyncMock(),
        _substrate=AsyncMock(),
        _worker=AsyncMock(),
    )
    assert client._run_mode == "local"


@pytest.mark.asyncio
async def test_aclose_closes_shared_store_once() -> None:
    """aclose() only closes the shared store once when both roles share it."""
    cfg = MemoryConfig(RUN_MODE="local")
    store = AsyncMock()
    archive = AsyncMock()
    archive._store = store
    substrate = AsyncMock()
    substrate._store = store
    client = MemoryClient(
        settings=cfg,
        _archive=archive,
        _substrate=substrate,
        _worker=AsyncMock(),
    )

    await client.aclose()

    store.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_aclose_closes_separate_stores() -> None:
    """aclose() closes both stores when they are independent instances."""
    cfg = MemoryConfig(RUN_MODE="local")
    store1 = AsyncMock()
    archive = AsyncMock()
    archive._store = store1
    store2 = AsyncMock()
    substrate = AsyncMock()
    substrate._store = store2
    client = MemoryClient(
        settings=cfg,
        _archive=archive,
        _substrate=substrate,
        _worker=AsyncMock(),
    )

    await client.aclose()

    store1.close.assert_awaited_once()
    store2.close.assert_awaited_once()




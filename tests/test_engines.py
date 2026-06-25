"""
Phase 3 engine tests.

Tests SubstrateEngine and ArchiveEngine by injecting LocalJsonStore
and QdrantStore (:memory:) — no external services required.

Engines are the business-logic wrappers around the storage ABCs; these
tests verify that the engines correctly delegate to their injected stores
and return the expected Pydantic-validated results.

Also covers the three items flagged in code review:
  1. Exception leakage  — store errors must be wrapped in MemoryStorageError.
  2. user_id validation — empty / whitespace user_id must raise ValueError.
  3. Batching           — large fact lists must be chunked before hitting the store.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Optional
from typing import Callable

import pytest

from memory_sdk.config import get_settings
from memory_sdk.core.archive import ArchiveEngine
from memory_sdk.core.substrate import SubstrateEngine
from memory_sdk.errors import MemoryStorageError
from memory_sdk.schemas import ExtractedFact, SearchQuery, SubstrateSection
from memory_sdk.storage.base import BaseStateStore, BaseVectorStore
from memory_sdk.storage.local_json_store import LocalJsonStore
from memory_sdk.storage.qdrant_store import QdrantStore


# ── Helpers ───────────────────────────────────────────────────────────────────


def _make_fake_embedder(dims: int = 128) -> Callable[[str], list[float]]:
    """Deterministic, normalised fake embedder — no API calls required.

    Same text → same unit vector; different texts → statistically orthogonal.
    """

    def embed(text: str) -> list[float]:
        # MD5 & Random are used strictly for deterministic mock embedding generation in tests, not for security.
        seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (2**32)  # noqa: S324
        rng = random.Random(seed)  # noqa: S311
        vec = [rng.gauss(0, 1) for _ in range(dims)]
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    return embed


def _make_fact(
    user_id: str,
    text: str,
    importance: float = 0.8,
    session_id: str = "test-session",
) -> ExtractedFact:
    return ExtractedFact(
        user_id=user_id,
        session_id=session_id,
        fact_text=text,
        importance_score=importance,
    )


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def clear_settings_cache() -> None:
    """Clear the lru_cache on get_settings before each test."""
    get_settings.cache_clear()


@pytest.fixture
def json_store(tmp_path: object) -> LocalJsonStore:
    return LocalJsonStore(directory=str(tmp_path / ".memory_state"))  # type: ignore[arg-type]


@pytest.fixture
def substrate_engine(json_store: LocalJsonStore) -> SubstrateEngine:
    return SubstrateEngine(store=json_store)


@pytest.fixture
def embedder() -> Callable[[str], list[float]]:
    return _make_fake_embedder(dims=128)


@pytest.fixture
async def qdrant_store(embedder: Callable[[str], list[float]]):
    store = QdrantStore(embed_fn=embedder, vector_size=128)
    try:
        yield store
    finally:
        await store.close()


@pytest.fixture
def archive_engine(qdrant_store: QdrantStore) -> ArchiveEngine:
    return ArchiveEngine(store=qdrant_store)


# ── SubstrateEngine — get_sections ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_substrate_get_sections_empty(
    substrate_engine: SubstrateEngine,
) -> None:
    """New user has no sections."""
    sections = await substrate_engine.get_sections("user1")
    assert sections == []


@pytest.mark.asyncio
async def test_substrate_get_sections_returns_all(
    substrate_engine: SubstrateEngine,
) -> None:
    """get_sections with no filter returns every stored section."""
    await substrate_engine.update_section("user1", "Sec A", "content A")
    await substrate_engine.update_section("user1", "Sec B", "content B")
    sections = await substrate_engine.get_sections("user1")
    assert len(sections) == 2
    names = {s.section_name for s in sections}
    assert names == {"Sec A", "Sec B"}


@pytest.mark.asyncio
async def test_substrate_get_sections_filtered(
    substrate_engine: SubstrateEngine,
) -> None:
    """section_names filter returns only the requested sections."""
    await substrate_engine.update_section("user1", "Sec A", "content A")
    await substrate_engine.update_section("user1", "Sec B", "content B")
    await substrate_engine.update_section("user1", "Sec C", "content C")
    sections = await substrate_engine.get_sections("user1", ["Sec A", "Sec C"])
    names = {s.section_name for s in sections}
    assert names == {"Sec A", "Sec C"}


@pytest.mark.asyncio
async def test_substrate_get_sections_missing_section_omitted(
    substrate_engine: SubstrateEngine,
) -> None:
    """Requesting a non-existent section silently omits it."""
    await substrate_engine.update_section("user1", "Sec A", "exists")
    sections = await substrate_engine.get_sections("user1", ["Sec A", "DoesNotExist"])
    assert len(sections) == 1
    assert sections[0].section_name == "Sec A"


# ── SubstrateEngine — update_section ──────────────────────────────────────────


@pytest.mark.asyncio
async def test_substrate_update_creates_new_section(
    substrate_engine: SubstrateEngine,
) -> None:
    """update_section creates the section and persists content."""
    await substrate_engine.update_section("user1", "Active Stack", "Python + FastAPI")
    sections = await substrate_engine.get_sections("user1")
    assert len(sections) == 1
    assert sections[0].section_name == "Active Stack"
    assert sections[0].content == "Python + FastAPI"


@pytest.mark.asyncio
async def test_substrate_update_overwrites_existing(
    substrate_engine: SubstrateEngine,
) -> None:
    """update_section fully replaces content — no accumulation."""
    await substrate_engine.update_section("user1", "DB", "PostgreSQL")
    await substrate_engine.update_section("user1", "DB", "Supabase")
    sections = await substrate_engine.get_sections("user1", ["DB"])
    assert sections[0].content == "Supabase"


# ── SubstrateEngine — append_to_section ───────────────────────────────────────


@pytest.mark.asyncio
async def test_substrate_append_creates_section_when_absent(
    substrate_engine: SubstrateEngine,
) -> None:
    """append_to_section creates the section if it doesn't yet exist."""
    await substrate_engine.append_to_section("user1", "Notes", "first note")
    sections = await substrate_engine.get_sections("user1", ["Notes"])
    assert len(sections) == 1
    assert sections[0].content == "first note"


@pytest.mark.asyncio
async def test_substrate_append_accumulates_content(
    substrate_engine: SubstrateEngine,
) -> None:
    """append_to_section preserves old content and adds new content after it."""
    await substrate_engine.append_to_section("user1", "Notes", "line one")
    await substrate_engine.append_to_section("user1", "Notes", "line two")
    sections = await substrate_engine.get_sections("user1", ["Notes"])
    content = sections[0].content
    assert "line one" in content
    assert "line two" in content
    assert content.index("line one") < content.index("line two")


# ── SubstrateEngine — user isolation ──────────────────────────────────────────


@pytest.mark.asyncio
async def test_substrate_user_isolation(
    substrate_engine: SubstrateEngine,
) -> None:
    """Two users' substrate state is completely isolated."""
    await substrate_engine.update_section("user1", "Pref", "dark mode")
    await substrate_engine.update_section("user2", "Pref", "light mode")
    u1 = await substrate_engine.get_sections("user1", ["Pref"])
    u2 = await substrate_engine.get_sections("user2", ["Pref"])
    assert u1[0].content == "dark mode"
    assert u2[0].content == "light mode"


# ── ArchiveEngine — ingest ────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_archive_ingest_single_fact_returns_id(
    archive_engine: ArchiveEngine,
) -> None:
    """ingest returns the memory_id of the stored fact."""
    fact = _make_fact("user1", "The backend migrated from Flask to FastAPI")
    ids = await archive_engine.ingest("user1", [fact])
    assert ids == [fact.memory_id]


@pytest.mark.asyncio
async def test_archive_ingest_multiple_facts(
    archive_engine: ArchiveEngine,
) -> None:
    """Multiple distinct facts are all ingested and their IDs returned."""
    facts = [
        _make_fact("user1", "The stack uses PostgreSQL as the primary database"),
        _make_fact("user1", "Redis handles the session caching layer"),
    ]
    ids = await archive_engine.ingest("user1", facts)
    assert len(ids) == 2
    assert set(ids) == {f.memory_id for f in facts}


@pytest.mark.asyncio
async def test_archive_ingest_dedup_drops_identical_text(
    archive_engine: ArchiveEngine,
) -> None:
    """Second ingest of identical text (same embedding) is silently deduplicated."""
    text = "The user prefers Python as the primary programming language"
    fact1 = _make_fact("user1", text)
    fact2 = _make_fact("user1", text)  # different memory_id, identical embedding

    ids1 = await archive_engine.ingest("user1", [fact1])
    assert len(ids1) == 1

    ids2 = await archive_engine.ingest("user1", [fact2])
    assert ids2 == []


# ── ArchiveEngine — hybrid_search ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_archive_search_empty_store(
    archive_engine: ArchiveEngine,
) -> None:
    """Searching an empty archive returns an empty list."""
    q = SearchQuery(query="Python programming", user_id="user1")
    results = await archive_engine.hybrid_search(q)
    assert results == []


@pytest.mark.asyncio
async def test_archive_search_finds_ingested_fact(
    archive_engine: ArchiveEngine,
) -> None:
    """Exact-text query returns the ingested fact as a top result."""
    text = "The user deployed FastAPI on a Kubernetes cluster"
    fact = _make_fact("user1", text)
    await archive_engine.ingest("user1", [fact])

    q = SearchQuery(query=text, user_id="user1")
    results = await archive_engine.hybrid_search(q)
    assert any(r.memory_id == fact.memory_id for r in results)


@pytest.mark.asyncio
async def test_archive_search_respects_top_k(
    archive_engine: ArchiveEngine,
) -> None:
    """hybrid_search returns at most top_k results."""
    facts = [
        _make_fact("user1", f"Unique system fact entry number {i}") for i in range(5)
    ]
    await archive_engine.ingest("user1", facts)
    q = SearchQuery(query="unique system fact entry", user_id="user1", top_k=2)
    results = await archive_engine.hybrid_search(q)
    assert len(results) <= 2


@pytest.mark.asyncio
async def test_archive_search_pagination_no_overlap(
    archive_engine: ArchiveEngine,
) -> None:
    """Page 1 and page 2 return disjoint result sets."""
    facts = [
        _make_fact("user1", f"Database migration step number {i}") for i in range(4)
    ]
    await archive_engine.ingest("user1", facts)

    q1 = SearchQuery(
        query="Database migration step", user_id="user1", top_k=2, offset=0
    )
    q2 = SearchQuery(
        query="Database migration step", user_id="user1", top_k=2, offset=2
    )

    page1 = await archive_engine.hybrid_search(q1)
    page2 = await archive_engine.hybrid_search(q2)

    assert len(page1) == 2
    assert len(page2) == 2
    ids1 = {r.memory_id for r in page1}
    ids2 = {r.memory_id for r in page2}
    assert ids1.isdisjoint(ids2)


@pytest.mark.asyncio
async def test_archive_search_user_filter_isolates_results(
    archive_engine: ArchiveEngine,
) -> None:
    """Results are scoped to the requesting user_id only."""
    fact_u1 = _make_fact("user1", "User one prefers dark mode interface settings")
    fact_u2 = _make_fact("user2", "User two prefers light mode interface settings")
    await archive_engine.ingest("user1", [fact_u1])
    await archive_engine.ingest("user2", [fact_u2])

    q = SearchQuery(query="interface settings", user_id="user1")
    results = await archive_engine.hybrid_search(q)
    assert all(r.user_id == "user1" for r in results)
    assert not any(r.memory_id == fact_u2.memory_id for r in results)


# ── ArchiveEngine — delete ────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_archive_delete_existing_returns_true(
    archive_engine: ArchiveEngine,
) -> None:
    """delete returns True for a fact that exists in the archive."""
    fact = _make_fact("user1", "This fact will be deleted from the archive")
    await archive_engine.ingest("user1", [fact])
    result = await archive_engine.delete("user1", fact.memory_id)
    assert result is True


@pytest.mark.asyncio
async def test_archive_delete_removes_fact_from_search(
    archive_engine: ArchiveEngine,
) -> None:
    """After deletion the fact no longer appears in hybrid_search results."""
    text = "This specific fact must disappear after deletion"
    fact = _make_fact("user1", text)
    await archive_engine.ingest("user1", [fact])
    await archive_engine.delete("user1", fact.memory_id)

    q = SearchQuery(query=text, user_id="user1")
    results = await archive_engine.hybrid_search(q)
    assert not any(r.memory_id == fact.memory_id for r in results)


@pytest.mark.asyncio
async def test_archive_delete_nonexistent_returns_false(
    archive_engine: ArchiveEngine,
) -> None:
    """delete returns False for a memory_id that was never inserted."""
    result = await archive_engine.delete(
        "user1", "00000000-0000-0000-0000-000000000000"
    )
    assert result is False


# ── Failing stores for exception-chaining and guard tests ─────────────────────


class _FailingStateStore(BaseStateStore):
    """State store that always raises RuntimeError — simulates a crashed backend."""

    async def get_sections(
        self, user_id: str, section_names: Optional[list[str]] = None
    ) -> list[SubstrateSection]:
        raise RuntimeError("Simulated backend failure")

    async def update_section(
        self, user_id: str, section_name: str, content: str
    ) -> None:
        raise RuntimeError("Simulated backend failure")

    async def append_to_section(
        self, user_id: str, section_name: str, content: str
    ) -> None:
        raise RuntimeError("Simulated backend failure")

    async def delete_section(self, user_id: str, section_name: str) -> bool:
        raise RuntimeError("Simulated backend failure")


class _FailingVectorStore(BaseVectorStore):
    """Vector store that always raises RuntimeError — simulates a crashed backend."""

    async def ingest(self, user_id: str, facts: list[ExtractedFact]) -> list[str]:
        raise RuntimeError("Simulated backend failure")

    async def hybrid_search(self, query: SearchQuery) -> list[ExtractedFact]:
        raise RuntimeError("Simulated backend failure")

    async def delete(self, user_id: str, memory_id: str) -> bool:
        raise RuntimeError("Simulated backend failure")


class _BatchTrackingStore(BaseVectorStore):
    """Vector store that records the size of every ingest call it receives."""

    def __init__(self) -> None:
        self.call_sizes: list[int] = []

    async def ingest(self, user_id: str, facts: list[ExtractedFact]) -> list[str]:
        self.call_sizes.append(len(facts))
        return [f.memory_id for f in facts]

    async def hybrid_search(self, query: SearchQuery) -> list[ExtractedFact]:
        return []

    async def delete(self, user_id: str, memory_id: str) -> bool:
        return True


# ── SubstrateEngine — user_id guard ──────────────────────────────────────────


@pytest.mark.asyncio
async def test_substrate_empty_user_id_get_sections_raises(
    substrate_engine: SubstrateEngine,
) -> None:
    """get_sections rejects an empty user_id before touching the store."""
    with pytest.raises(ValueError, match="user_id"):
        await substrate_engine.get_sections("")


@pytest.mark.asyncio
async def test_substrate_whitespace_user_id_update_raises(
    substrate_engine: SubstrateEngine,
) -> None:
    """update_section rejects a whitespace-only user_id."""
    with pytest.raises(ValueError, match="user_id"):
        await substrate_engine.update_section("   ", "Sec", "content")


@pytest.mark.asyncio
async def test_substrate_empty_user_id_append_raises(
    substrate_engine: SubstrateEngine,
) -> None:
    """append_to_section rejects an empty user_id."""
    with pytest.raises(ValueError, match="user_id"):
        await substrate_engine.append_to_section("", "Sec", "content")


# ── SubstrateEngine — exception chaining ─────────────────────────────────────


@pytest.mark.asyncio
async def test_substrate_storage_error_wraps_get_sections() -> None:
    """get_sections wraps backend exceptions in MemoryStorageError."""
    engine = SubstrateEngine(store=_FailingStateStore())
    with pytest.raises(MemoryStorageError) as exc_info:
        await engine.get_sections("user1")
    assert isinstance(exc_info.value.__cause__, RuntimeError)


@pytest.mark.asyncio
async def test_substrate_storage_error_wraps_update_section() -> None:
    """update_section wraps backend exceptions in MemoryStorageError."""
    engine = SubstrateEngine(store=_FailingStateStore())
    with pytest.raises(MemoryStorageError) as exc_info:
        await engine.update_section("user1", "Sec", "content")
    assert isinstance(exc_info.value.__cause__, RuntimeError)


@pytest.mark.asyncio
async def test_substrate_storage_error_wraps_append_to_section() -> None:
    """append_to_section wraps backend exceptions in MemoryStorageError."""
    engine = SubstrateEngine(store=_FailingStateStore())
    with pytest.raises(MemoryStorageError) as exc_info:
        await engine.append_to_section("user1", "Sec", "content")
    assert isinstance(exc_info.value.__cause__, RuntimeError)


# ── ArchiveEngine — user_id guard ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_archive_empty_user_id_ingest_raises(
    archive_engine: ArchiveEngine,
) -> None:
    """ingest rejects an empty user_id before touching the store."""
    fact = _make_fact("user1", "some fact")
    with pytest.raises(ValueError, match="user_id"):
        await archive_engine.ingest("", [fact])


@pytest.mark.asyncio
async def test_archive_whitespace_user_id_ingest_raises(
    archive_engine: ArchiveEngine,
) -> None:
    """ingest rejects a whitespace-only user_id."""
    fact = _make_fact("user1", "some fact")
    with pytest.raises(ValueError, match="user_id"):
        await archive_engine.ingest("   ", [fact])


@pytest.mark.asyncio
async def test_archive_empty_user_id_delete_raises(
    archive_engine: ArchiveEngine,
) -> None:
    """delete rejects an empty user_id."""
    with pytest.raises(ValueError, match="user_id"):
        await archive_engine.delete("", "some-id")


@pytest.mark.asyncio
async def test_archive_empty_user_id_hybrid_search_raises(
    archive_engine: ArchiveEngine,
) -> None:
    """hybrid_search rejects an empty user_id."""
    q = SearchQuery(query="test", user_id="")
    with pytest.raises(ValueError, match="user_id"):
        await archive_engine.hybrid_search(q)


@pytest.mark.asyncio
async def test_archive_whitespace_user_id_hybrid_search_raises(
    archive_engine: ArchiveEngine,
) -> None:
    """hybrid_search rejects a whitespace-only user_id."""
    q = SearchQuery(query="test", user_id="   ")
    with pytest.raises(ValueError, match="user_id"):
        await archive_engine.hybrid_search(q)


# ── ArchiveEngine — exception chaining ───────────────────────────────────────


@pytest.mark.asyncio
async def test_archive_storage_error_wraps_ingest() -> None:
    """ingest wraps backend exceptions in MemoryStorageError."""
    engine = ArchiveEngine(store=_FailingVectorStore())
    fact = _make_fact("user1", "some fact")
    with pytest.raises(MemoryStorageError) as exc_info:
        await engine.ingest("user1", [fact])
    assert isinstance(exc_info.value.__cause__, RuntimeError)


@pytest.mark.asyncio
async def test_archive_storage_error_wraps_hybrid_search() -> None:
    """hybrid_search wraps backend exceptions in MemoryStorageError."""
    engine = ArchiveEngine(store=_FailingVectorStore())
    q = SearchQuery(query="test", user_id="user1")
    with pytest.raises(MemoryStorageError) as exc_info:
        await engine.hybrid_search(q)
    assert isinstance(exc_info.value.__cause__, RuntimeError)


@pytest.mark.asyncio
async def test_archive_storage_error_wraps_delete() -> None:
    """delete wraps backend exceptions in MemoryStorageError."""
    engine = ArchiveEngine(store=_FailingVectorStore())
    with pytest.raises(MemoryStorageError) as exc_info:
        await engine.delete("user1", "some-id")
    assert isinstance(exc_info.value.__cause__, RuntimeError)


# ── ArchiveEngine — ingestion batching ────────────────────────────────────────


@pytest.mark.asyncio
async def test_archive_ingest_batches_large_payload() -> None:
    """ingest chunks facts into batches of ingest_batch_size before calling the store."""
    tracking_store = _BatchTrackingStore()
    engine = ArchiveEngine(store=tracking_store, ingest_batch_size=3)

    facts = [_make_fact("user1", f"Fact number {i}") for i in range(7)]
    ids = await engine.ingest("user1", facts)

    # 7 facts at batch_size=3 → calls of size 3, 3, 1
    assert tracking_store.call_sizes == [3, 3, 1]
    # All IDs are returned (none dropped by tracking store)
    assert len(ids) == 7


@pytest.mark.asyncio
async def test_archive_ingest_single_batch_when_within_limit() -> None:
    """Payloads smaller than ingest_batch_size result in exactly one store call."""
    tracking_store = _BatchTrackingStore()
    engine = ArchiveEngine(store=tracking_store, ingest_batch_size=100)

    facts = [_make_fact("user1", f"Fact {i}") for i in range(5)]
    await engine.ingest("user1", facts)

    assert len(tracking_store.call_sizes) == 1
    assert tracking_store.call_sizes[0] == 5


@pytest.mark.asyncio
async def test_archive_ingest_rejects_mixed_user_payload_before_write() -> None:
    """ingest raises ValueError for mixed user_ids before any batch is written."""
    tracking_store = _BatchTrackingStore()
    engine = ArchiveEngine(store=tracking_store, ingest_batch_size=2)

    facts = [
        _make_fact("user1", "Fact owned by user1"),
        _make_fact("user2", "Fact owned by user2"),
        _make_fact("user1", "Another user1 fact"),
    ]

    with pytest.raises(ValueError, match="user_id"):
        await engine.ingest("user1", facts)

    # No batches should have been written
    assert tracking_store.call_sizes == []

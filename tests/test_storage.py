"""
Phase 2 storage tests.

Tests LocalJsonStore (BaseStateStore) and QdrantStore (BaseVectorStore) using
only local, in-memory backends — no Docker or external services required.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Callable

import pytest
import pytest_asyncio

from memory_sdk.schemas import ExtractedFact, SearchQuery
from memory_sdk.storage.local_json_store import LocalJsonStore
from memory_sdk.storage.qdrant_store import QdrantStore


# ── Test helpers ──────────────────────────────────────────────────────────────


def _make_fake_embedder(dims: int = 128) -> Callable[[str], list[float]]:
    """Return a deterministic, normalized fake embedder for testing.

    Same text → same unit vector every call.
    Different texts → statistically orthogonal random vectors (no API needed).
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


@pytest.fixture
def json_store(tmp_path: object) -> LocalJsonStore:
    return LocalJsonStore(directory=str(tmp_path / ".memory_state"))  # type: ignore[arg-type]


@pytest.fixture
def embedder() -> Callable[[str], list[float]]:
    return _make_fake_embedder(dims=128)


@pytest_asyncio.fixture
async def qdrant_store(embedder: Callable[[str], list[float]]):
    store = QdrantStore(embed_fn=embedder, vector_size=128)
    try:
        yield store
    finally:
        await store.close()


# ── LocalJsonStore — get_sections ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_json_get_sections_empty_state(json_store: LocalJsonStore) -> None:
    """New user has no sections."""
    sections = await json_store.get_sections("user1")
    assert sections == []


@pytest.mark.asyncio
async def test_json_get_sections_returns_all(json_store: LocalJsonStore) -> None:
    """get_sections with no filter returns every stored section."""
    await json_store.update_section("user1", "Sec A", "a")
    await json_store.update_section("user1", "Sec B", "b")
    sections = await json_store.get_sections("user1")
    assert len(sections) == 2
    names = {s.section_name for s in sections}
    assert names == {"Sec A", "Sec B"}


@pytest.mark.asyncio
async def test_json_get_sections_filtered(json_store: LocalJsonStore) -> None:
    """section_names filter returns only the requested sections."""
    await json_store.update_section("user1", "Sec A", "content A")
    await json_store.update_section("user1", "Sec B", "content B")
    await json_store.update_section("user1", "Sec C", "content C")
    sections = await json_store.get_sections("user1", ["Sec A", "Sec C"])
    names = {s.section_name for s in sections}
    assert names == {"Sec A", "Sec C"}


@pytest.mark.asyncio
async def test_json_get_sections_missing_filter_omitted(
    json_store: LocalJsonStore,
) -> None:
    """Requesting a non-existent section silently omits it."""
    await json_store.update_section("user1", "Sec A", "a")
    sections = await json_store.get_sections("user1", ["Sec A", "DoesNotExist"])
    assert len(sections) == 1
    assert sections[0].section_name == "Sec A"


# ── LocalJsonStore — update_section ──────────────────────────────────────────


@pytest.mark.asyncio
async def test_json_update_creates_new_section(json_store: LocalJsonStore) -> None:
    """update_section creates the section when it doesn't exist."""
    await json_store.update_section("user1", "Active Stack", "Python + FastAPI")
    sections = await json_store.get_sections("user1")
    assert len(sections) == 1
    assert sections[0].section_name == "Active Stack"
    assert sections[0].content == "Python + FastAPI"


@pytest.mark.asyncio
async def test_json_update_overwrites_existing_section(
    json_store: LocalJsonStore,
) -> None:
    """update_section replaces content entirely (no append)."""
    await json_store.update_section("user1", "DB", "PostgreSQL")
    await json_store.update_section("user1", "DB", "Supabase")
    sections = await json_store.get_sections("user1", ["DB"])
    assert sections[0].content == "Supabase"


# ── LocalJsonStore — append_to_section ───────────────────────────────────────


@pytest.mark.asyncio
async def test_json_append_creates_section_if_absent(
    json_store: LocalJsonStore,
) -> None:
    """append_to_section creates the section when it doesn't yet exist."""
    await json_store.append_to_section("user1", "Notes", "first entry")
    sections = await json_store.get_sections("user1", ["Notes"])
    assert len(sections) == 1
    assert sections[0].content == "first entry"


@pytest.mark.asyncio
async def test_json_append_preserves_existing_content(
    json_store: LocalJsonStore,
) -> None:
    """append_to_section keeps old content and adds new content after it."""
    await json_store.append_to_section("user1", "Notes", "line one")
    await json_store.append_to_section("user1", "Notes", "line two")
    sections = await json_store.get_sections("user1", ["Notes"])
    content = sections[0].content
    assert "line one" in content
    assert "line two" in content
    assert content.index("line one") < content.index("line two")


# ── LocalJsonStore — delete_section ──────────────────────────────────────────


@pytest.mark.asyncio
async def test_json_delete_existing_section_returns_true(
    json_store: LocalJsonStore,
) -> None:
    """delete_section returns True and removes the section."""
    await json_store.update_section("user1", "ToDel", "bye")
    result = await json_store.delete_section("user1", "ToDel")
    assert result is True
    assert await json_store.get_sections("user1") == []


@pytest.mark.asyncio
async def test_json_delete_nonexistent_section_returns_false(
    json_store: LocalJsonStore,
) -> None:
    """delete_section returns False for a section that never existed."""
    result = await json_store.delete_section("user1", "Ghost")
    assert result is False


# ── LocalJsonStore — user isolation ──────────────────────────────────────────


@pytest.mark.asyncio
async def test_json_user_state_is_isolated(json_store: LocalJsonStore) -> None:
    """Two users share a file but cannot read each other's sections."""
    await json_store.update_section("user1", "Pref", "dark mode")
    await json_store.update_section("user2", "Pref", "light mode")
    u1 = await json_store.get_sections("user1", ["Pref"])
    u2 = await json_store.get_sections("user2", ["Pref"])
    assert u1[0].content == "dark mode"
    assert u2[0].content == "light mode"


# ── QdrantStore — ingest ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_qdrant_ingest_single_fact_returns_id(qdrant_store: QdrantStore) -> None:
    """ingest returns the memory_id of the stored fact."""
    fact = _make_fact("user1", "The user migrated from Flask to FastAPI")
    ids = await qdrant_store.ingest("user1", [fact])
    assert ids == [fact.memory_id]


@pytest.mark.asyncio
async def test_qdrant_ingest_multiple_facts(qdrant_store: QdrantStore) -> None:
    """Multiple distinct facts are all inserted and IDs returned."""
    facts = [
        _make_fact("user1", "The stack uses PostgreSQL as the primary database"),
        _make_fact("user1", "Redis handles the session caching layer"),
    ]
    ids = await qdrant_store.ingest("user1", facts)
    assert len(ids) == 2
    assert set(ids) == {f.memory_id for f in facts}


@pytest.mark.asyncio
async def test_qdrant_ingest_dedup_skips_identical_text(
    qdrant_store: QdrantStore,
) -> None:
    """Second ingest of the same text (same embedding) is deduplicated."""
    text = "The user prefers Python as the primary language"
    fact1 = _make_fact("user1", text)
    fact2 = _make_fact("user1", text)  # different memory_id, identical embedding

    ids1 = await qdrant_store.ingest("user1", [fact1])
    assert len(ids1) == 1

    ids2 = await qdrant_store.ingest("user1", [fact2])
    assert len(ids2) == 0  # duplicate silently dropped


@pytest.mark.asyncio
async def test_qdrant_ingest_different_texts_both_stored(
    qdrant_store: QdrantStore,
) -> None:
    """Two facts with distinct text are both accepted."""
    fact1 = _make_fact("user1", "The user uses PostgreSQL for the main database")
    fact2 = _make_fact("user1", "Authentication migrated to Supabase")
    ids = await qdrant_store.ingest("user1", [fact1, fact2])
    assert len(ids) == 2


# ── QdrantStore — hybrid_search ───────────────────────────────────────────────


@pytest.mark.asyncio
async def test_qdrant_search_empty_store(qdrant_store: QdrantStore) -> None:
    """Searching an empty archive returns an empty list."""
    q = SearchQuery(query="Python programming", user_id="user1")
    results = await qdrant_store.hybrid_search(q)
    assert results == []


@pytest.mark.asyncio
async def test_qdrant_search_finds_ingested_fact(qdrant_store: QdrantStore) -> None:
    """Querying with the exact fact text returns that fact."""
    text = "The user deployed FastAPI on a Kubernetes cluster"
    fact = _make_fact("user1", text)
    await qdrant_store.ingest("user1", [fact])

    # Exact query text → identical embedding + perfect BM25 → guaranteed top result
    q = SearchQuery(query=text, user_id="user1")
    results = await qdrant_store.hybrid_search(q)

    assert len(results) >= 1
    assert any(r.memory_id == fact.memory_id for r in results)


@pytest.mark.asyncio
async def test_qdrant_search_respects_top_k(qdrant_store: QdrantStore) -> None:
    """hybrid_search returns at most top_k results."""
    facts = [
        _make_fact("user1", f"Unique system fact entry number {i}") for i in range(5)
    ]
    await qdrant_store.ingest("user1", facts)

    q = SearchQuery(query="system fact entry", user_id="user1", top_k=2)
    results = await qdrant_store.hybrid_search(q)
    assert len(results) <= 2


@pytest.mark.asyncio
async def test_qdrant_search_pagination_no_overlap(qdrant_store: QdrantStore) -> None:
    """Page 1 and page 2 return disjoint result sets."""
    facts = [
        _make_fact("user1", f"Database migration step number {i}") for i in range(4)
    ]
    await qdrant_store.ingest("user1", facts)

    q1 = SearchQuery(
        query="Database migration step", user_id="user1", top_k=2, offset=0
    )
    q2 = SearchQuery(
        query="Database migration step", user_id="user1", top_k=2, offset=2
    )

    page1 = await qdrant_store.hybrid_search(q1)
    page2 = await qdrant_store.hybrid_search(q2)

    assert len(page1) == 2
    assert len(page2) == 2
    ids1 = {r.memory_id for r in page1}
    ids2 = {r.memory_id for r in page2}
    assert ids1.isdisjoint(ids2)


@pytest.mark.asyncio
async def test_qdrant_search_user_filter_isolates_results(
    qdrant_store: QdrantStore,
) -> None:
    """Results are scoped to the requesting user_id."""
    fact_u1 = _make_fact("user1", "User one dark mode preference setting")
    fact_u2 = _make_fact("user2", "User two light mode interface preference")

    await qdrant_store.ingest("user1", [fact_u1])
    await qdrant_store.ingest("user2", [fact_u2])

    q = SearchQuery(query="mode preference", user_id="user1")
    results = await qdrant_store.hybrid_search(q)

    assert all(r.user_id == "user1" for r in results)
    assert not any(r.memory_id == fact_u2.memory_id for r in results)


@pytest.mark.asyncio
async def test_qdrant_search_timestamp_filters(qdrant_store: QdrantStore) -> None:
    """hybrid_search filters points by before and after timestamps in database."""
    from datetime import datetime, timezone, timedelta

    now = datetime.now(timezone.utc)

    fact_old = ExtractedFact(
        user_id="user1",
        session_id="test",
        fact_text="Old fact preferring dark mode",
        importance_score=0.8,
        timestamp=now - timedelta(days=5),
    )

    fact_mid = ExtractedFact(
        user_id="user1",
        session_id="test",
        fact_text="Medium fact preferring dark mode",
        importance_score=0.8,
        timestamp=now - timedelta(days=2),
    )

    fact_new = ExtractedFact(
        user_id="user1",
        session_id="test",
        fact_text="New fact preferring dark mode",
        importance_score=0.8,
        timestamp=now,
    )

    await qdrant_store.ingest("user1", [fact_old, fact_mid, fact_new])

    # 1. Filter with after (only mid and new should match)
    q_after = SearchQuery(
        query="dark mode", user_id="user1", after=now - timedelta(days=3)
    )
    res_after = await qdrant_store.hybrid_search(q_after)
    assert len(res_after) == 2
    assert {r.memory_id for r in res_after} == {fact_mid.memory_id, fact_new.memory_id}

    # 2. Filter with before (only old and mid should match)
    q_before = SearchQuery(
        query="dark mode", user_id="user1", before=now - timedelta(days=1)
    )
    res_before = await qdrant_store.hybrid_search(q_before)
    assert len(res_before) == 2
    assert {r.memory_id for r in res_before} == {fact_old.memory_id, fact_mid.memory_id}

    # 3. Filter with both (only mid should match)
    q_both = SearchQuery(
        query="dark mode",
        user_id="user1",
        after=now - timedelta(days=3),
        before=now - timedelta(days=1),
    )
    res_both = await qdrant_store.hybrid_search(q_both)
    assert len(res_both) == 1
    assert res_both[0].memory_id == fact_mid.memory_id


@pytest.mark.asyncio
async def test_qdrant_close_closes_client(qdrant_store: QdrantStore) -> None:
    """close() closes the underlying AsyncQdrantClient."""
    from unittest.mock import AsyncMock

    qdrant_store._client = AsyncMock()
    await qdrant_store.close()
    qdrant_store._client.close.assert_called_once()


# ── QdrantStore — delete ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_qdrant_delete_existing_fact_returns_true(
    qdrant_store: QdrantStore,
) -> None:
    """Deleting an existing fact returns True."""
    fact = _make_fact("user1", "Fact to be removed from the archive")
    await qdrant_store.ingest("user1", [fact])
    result = await qdrant_store.delete("user1", fact.memory_id)
    assert result is True


@pytest.mark.asyncio
async def test_qdrant_delete_nonexistent_fact_returns_false(
    qdrant_store: QdrantStore,
) -> None:
    """Deleting a non-existent memory_id returns False."""
    result = await qdrant_store.delete("user1", "00000000-0000-0000-0000-000000000000")
    assert result is False


@pytest.mark.asyncio
async def test_qdrant_delete_removes_fact_from_search(
    qdrant_store: QdrantStore,
) -> None:
    """After deletion the fact no longer appears in search results."""
    text = "This specific fact must be purged from the archive"
    fact = _make_fact("user1", text)
    await qdrant_store.ingest("user1", [fact])
    await qdrant_store.delete("user1", fact.memory_id)

    q = SearchQuery(query=text, user_id="user1")
    results = await qdrant_store.hybrid_search(q)
    assert not any(r.memory_id == fact.memory_id for r in results)


@pytest.mark.asyncio
async def test_qdrant_delete_cross_user_fails(
    qdrant_store: QdrantStore,
) -> None:
    """Deleting a fact owned by user1 using user2's ID must fail and not delete the fact."""
    fact = _make_fact("user1", "Fact to remain untouched by other users")
    await qdrant_store.ingest("user1", [fact])

    # Try deleting it as user2
    result = await qdrant_store.delete("user2", fact.memory_id)
    assert result is False

    # Verify it is still retrievable for user1
    q = SearchQuery(query="Fact to remain untouched", user_id="user1")
    results = await qdrant_store.hybrid_search(q)
    assert any(r.memory_id == fact.memory_id for r in results)

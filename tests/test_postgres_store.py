"""
Phase 6 tests: PostgresStore (asyncpg + pgvector) with fully mocked pool.

All tests use unittest.mock to avoid connecting to a real database.
SQL correctness is verified by inspecting call arguments on the mock pool.
Verified invariants:
  - initialize_schema executes CREATE EXTENSION + two table DDL statements.
  - update_section SQL uses jsonb_set.
  - append_to_section SQL uses jsonb_set with conditional logic.
  - delete_section SQL removes a JSONB key and uses RETURNING.
  - ingest dedup SQL uses the pgvector <=> cosine-distance operator.
  - hybrid_search SQL uses <=> for dense ranking.
  - delete uses DELETE … RETURNING to check existence.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

from memory_sdk.schemas import ExtractedFact, SearchQuery
from memory_sdk.storage.postgres_store import PostgresStore

pytestmark = pytest.mark.asyncio


# ── Helpers ───────────────────────────────────────────────────────────────────


def _embed_fn(text: str) -> list[float]:
    """Deterministic 3-dim unit embedding spanning the full unit sphere.

    Uses the first 3 bytes of SHA-256(text) centred at 0 so that distinct
    texts produce genuinely different directions, while identical texts always
    produce the same vector (required for in-batch dedup tests).
    """
    digest = hashlib.sha256(text.encode()).digest()
    v = [float(b) - 127.5 for b in digest[:3]]
    norm = sum(x * x for x in v) ** 0.5 or 1.0
    return [x / norm for x in v]


def _make_fact(
    user_id: str = "user1",
    text: str = "FastAPI was deployed to the Kubernetes production cluster",
    importance: float = 0.8,
    session_id: str = "session-1",
) -> ExtractedFact:
    return ExtractedFact(
        user_id=user_id,
        session_id=session_id,
        fact_text=text,
        importance_score=importance,
    )


def _make_mock_pool() -> AsyncMock:
    """Return a fresh AsyncMock that mimics asyncpg's pool convenience methods."""
    from unittest.mock import MagicMock, NonCallableMock

    pool = AsyncMock()
    pool.execute = AsyncMock(return_value="OK")
    pool.fetch = AsyncMock(return_value=[])
    pool.fetchrow = AsyncMock(return_value=None)

    async def default_fetchval(sql, *args, **kwargs):
        ret = pool.fetchval.return_value
        if not isinstance(ret, NonCallableMock):
            return ret
        sql_lower = sql.lower()
        if "select" in sql_lower:
            return None
        if "insert" in sql_lower:
            return args[0] if args else None
        return None

    pool.fetchval = AsyncMock(side_effect=default_fetchval)

    # Support acquire() context manager yielding a mock connection
    conn = AsyncMock()
    conn.execute = pool.execute
    conn.fetch = pool.fetch
    conn.fetchrow = pool.fetchrow
    conn.fetchval = pool.fetchval

    # transaction and acquire are synchronous methods returning context managers
    conn.transaction = MagicMock()
    transaction_ctx = AsyncMock()
    conn.transaction.return_value = transaction_ctx
    transaction_ctx.__aenter__ = AsyncMock(return_value=AsyncMock())

    pool.acquire = MagicMock()
    acquire_ctx = AsyncMock()
    pool.acquire.return_value = acquire_ctx
    acquire_ctx.__aenter__ = AsyncMock(return_value=conn)

    return pool


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest_asyncio.fixture
async def mock_pool() -> AsyncMock:
    return _make_mock_pool()


@pytest.fixture(autouse=True)
def mock_asyncpg_connect() -> AsyncMock:
    mock_conn = AsyncMock()
    mock_conn.execute = AsyncMock(return_value="OK")
    mock_conn.close = AsyncMock()
    with patch("asyncpg.connect", new=AsyncMock(return_value=mock_conn)):
        yield mock_conn


@pytest_asyncio.fixture
async def initialized_store(mock_pool: AsyncMock) -> PostgresStore:
    """PostgresStore with asyncpg fully mocked; schema already initialized."""
    with patch("asyncpg.create_pool", new=AsyncMock(return_value=mock_pool)):
        store = PostgresStore(
            embed_fn=_embed_fn,
            dsn="postgresql://test:test@localhost/testdb",
            vector_size=3,
            dedup_threshold=0.95,
        )
        await store.initialize_schema()
    # Clear initialization SQL calls so tests start with a clean mock state.
    mock_pool.execute.reset_mock()
    mock_pool.fetchrow.reset_mock()
    mock_pool.fetchval.reset_mock()
    mock_pool.fetch.reset_mock()
    return store


# ── initialize_schema ─────────────────────────────────────────────────────────


async def test_initialize_schema_calls_create_pool_with_correct_dsn() -> None:
    """create_pool is called with the DSN after stripping the +asyncpg prefix."""
    mock_pool = _make_mock_pool()
    with patch("asyncpg.create_pool", new=AsyncMock(return_value=mock_pool)) as mock_cp:
        store = PostgresStore(
            embed_fn=_embed_fn,
            dsn="postgresql+asyncpg://user:pass@localhost/db",
            vector_size=3,
        )
        await store.initialize_schema()

    call_dsn = mock_cp.call_args.args[0]
    assert call_dsn == "postgresql://user:pass@localhost/db"


async def test_initialize_schema_creates_vector_extension(
    mock_asyncpg_connect: AsyncMock,
) -> None:
    """Schema init executes CREATE EXTENSION IF NOT EXISTS vector."""
    mock_pool = _make_mock_pool()
    with patch("asyncpg.create_pool", new=AsyncMock(return_value=mock_pool)):
        store = PostgresStore(
            embed_fn=_embed_fn, dsn="postgresql://localhost/db", vector_size=3
        )
        await store.initialize_schema()

    sqls = [c.args[0].lower() for c in mock_asyncpg_connect.execute.call_args_list]
    assert any("create extension if not exists vector" in s for s in sqls)


async def test_initialize_schema_creates_memory_state_with_jsonb() -> None:
    """Schema init creates memory_state table with a JSONB sections column."""
    mock_pool = _make_mock_pool()
    with patch("asyncpg.create_pool", new=AsyncMock(return_value=mock_pool)):
        store = PostgresStore(
            embed_fn=_embed_fn, dsn="postgresql://localhost/db", vector_size=3
        )
        await store.initialize_schema()

    sqls = [c.args[0].lower() for c in mock_pool.execute.call_args_list]
    assert any("memory_state" in s and "jsonb" in s for s in sqls)


async def test_initialize_schema_creates_memory_archive_with_vector() -> None:
    """Schema init creates memory_archive table with a vector(N) column."""
    mock_pool = _make_mock_pool()
    with patch("asyncpg.create_pool", new=AsyncMock(return_value=mock_pool)):
        store = PostgresStore(
            embed_fn=_embed_fn,
            dsn="postgresql://localhost/db",
            vector_size=128,
        )
        await store.initialize_schema()

    sqls = [c.args[0].lower() for c in mock_pool.execute.call_args_list]
    # Should contain memory_archive and vector(128)
    assert any("memory_archive" in s and "vector" in s for s in sqls)
    assert any("128" in s and "memory_archive" in s for s in sqls)


async def test_initialize_schema_creates_hnsw_index() -> None:
    """Schema init creates an HNSW index on the embedding column."""
    mock_pool = _make_mock_pool()
    with patch("asyncpg.create_pool", new=AsyncMock(return_value=mock_pool)):
        store = PostgresStore(
            embed_fn=_embed_fn, dsn="postgresql://localhost/db", vector_size=3
        )
        await store.initialize_schema()

    sqls = [c.args[0].lower() for c in mock_pool.execute.call_args_list]
    assert any("hnsw" in s and "memory_archive" in s for s in sqls)
    assert any("vector_cosine_ops" in s for s in sqls)


async def test_initialize_schema_creates_composite_and_gin_indexes() -> None:
    """Schema init creates composite user_id/timestamp and GIN text indexes."""
    mock_pool = _make_mock_pool()
    with patch("asyncpg.create_pool", new=AsyncMock(return_value=mock_pool)):
        store = PostgresStore(
            embed_fn=_embed_fn, dsn="postgresql://localhost/db", vector_size=3
        )
        await store.initialize_schema()

    sqls = [c.args[0].lower() for c in mock_pool.execute.call_args_list]
    assert any("memory_archive_user_ts_idx" in s for s in sqls)
    assert any("memory_archive_fact_text_fts_idx" in s for s in sqls)


# ── update_section ────────────────────────────────────────────────────────────


async def test_update_section_sql_contains_jsonb_set(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """update_section uses jsonb_set for atomic JSONB upsert."""
    await initialized_store.update_section("user1", "Active Stack", "FastAPI")
    sql = mock_pool.execute.call_args.args[0].lower()
    assert "jsonb_set" in sql


async def test_update_section_passes_correct_params(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """update_section passes user_id, section_name, content as SQL parameters."""
    await initialized_store.update_section(
        "user1", "Active Stack", "FastAPI + PostgreSQL"
    )
    args = mock_pool.execute.call_args.args
    assert "user1" in args
    assert "Active Stack" in args
    assert "FastAPI + PostgreSQL" in args


# ── get_sections ──────────────────────────────────────────────────────────────


async def test_get_sections_returns_all_when_no_filter(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """get_sections with no filter returns every JSONB section."""
    mock_pool.fetchrow.return_value = {
        "sections": {"Stack": "FastAPI", "DB": "PostgreSQL"}
    }
    sections = await initialized_store.get_sections("user1")
    assert len(sections) == 2
    names = {s.section_name for s in sections}
    assert names == {"Stack", "DB"}


async def test_get_sections_filtered_by_names(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """section_names filter returns only the requested sections."""
    mock_pool.fetchrow.return_value = {
        "sections": {"Stack": "FastAPI", "DB": "PostgreSQL", "Cache": "Redis"}
    }
    sections = await initialized_store.get_sections("user1", ["Stack", "Cache"])
    names = {s.section_name for s in sections}
    assert names == {"Stack", "Cache"}
    assert "DB" not in names


async def test_get_sections_empty_user_returns_empty(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """get_sections returns [] when the user has no stored state."""
    mock_pool.fetchrow.return_value = None
    sections = await initialized_store.get_sections("newuser")
    assert sections == []


async def test_get_sections_missing_filter_silently_omitted(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """Requesting a non-existent section name silently omits it."""
    mock_pool.fetchrow.return_value = {"sections": {"Stack": "FastAPI"}}
    sections = await initialized_store.get_sections("user1", ["Stack", "Ghost"])
    assert len(sections) == 1
    assert sections[0].section_name == "Stack"


# ── append_to_section ─────────────────────────────────────────────────────────


async def test_append_to_section_sql_contains_jsonb_operations(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """append_to_section SQL uses jsonb_set and jsonb_build_object."""
    await initialized_store.append_to_section("user1", "Notes", "new content")
    sql = mock_pool.execute.call_args.args[0].lower()
    assert "jsonb_set" in sql
    assert "jsonb_build_object" in sql


async def test_append_to_section_passes_correct_params(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """append_to_section passes user_id, section_name, and content."""
    await initialized_store.append_to_section("user1", "Notes", "appended text")
    args = mock_pool.execute.call_args.args
    assert "user1" in args
    assert "Notes" in args
    assert "appended text" in args


# ── delete_section ────────────────────────────────────────────────────────────


async def test_delete_section_existing_returns_true(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """delete_section returns True when the section existed."""
    mock_pool.fetchrow.return_value = {"user_id": "user1"}
    result = await initialized_store.delete_section("user1", "Stack")
    assert result is True


async def test_delete_section_nonexistent_returns_false(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """delete_section returns False when the section did not exist."""
    mock_pool.fetchrow.return_value = None
    result = await initialized_store.delete_section("user1", "Ghost")
    assert result is False


async def test_delete_section_sql_uses_jsonb_minus_and_returning(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """delete_section SQL removes a JSONB key with '-' and uses RETURNING."""
    mock_pool.fetchrow.return_value = None
    await initialized_store.delete_section("user1", "Stack")
    sql = mock_pool.fetchrow.call_args.args[0].lower()
    assert "returning" in sql
    # JSONB key-removal operator: sections - $N
    assert " - $" in sql or "sections - " in sql


# ── ingest ────────────────────────────────────────────────────────────────────


async def test_ingest_checks_dedup_with_cosine_distance_operator(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """Persistent dedup query must contain the pgvector <=> operator."""
    fact = _make_fact()
    mock_pool.fetchval.side_effect = [None, fact.memory_id]
    await initialized_store.ingest("user1", [fact])
    dedup_sql = mock_pool.fetchval.call_args_list[0].args[0].lower()
    assert "<=>" in dedup_sql


async def test_ingest_skips_duplicate_fact(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """When dedup query returns an existing ID, no INSERT is executed."""
    mock_pool.fetchval.return_value = "existing-memory-id"
    ids = await initialized_store.ingest("user1", [_make_fact()])
    assert ids == []
    assert mock_pool.execute.call_count == 1
    assert "pg_advisory_xact_lock" in mock_pool.execute.call_args.args[0].lower()


async def test_ingest_inserts_new_fact_and_returns_id(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """When no duplicate exists, the fact is inserted and its ID returned."""
    mock_pool.fetchval.side_effect = [None, "new-memory-id"]
    fact = _make_fact()
    ids = await initialized_store.ingest("user1", [fact])
    assert ids == ["new-memory-id"]
    insert_sql = mock_pool.fetchval.call_args_list[-1].args[0].lower()
    assert "insert into memory_archive" in insert_sql


async def test_ingest_skipped_insert_returns_no_ids(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """When the INSERT ... RETURNING statement returns None, no IDs are returned."""
    mock_pool.fetchval.side_effect = [None, None]
    fact = _make_fact()
    ids = await initialized_store.ingest("user1", [fact])
    assert ids == []


async def test_ingest_concurrency_serializes(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """Two concurrent ingest calls for the same user execute with advisory lock."""
    import asyncio

    mock_pool.fetchval.side_effect = [None, "id1", None, "id2"]
    fact1 = _make_fact(text="fact 1")
    fact2 = _make_fact(text="fact 2")

    results = await asyncio.gather(
        initialized_store.ingest("user1", [fact1]),
        initialized_store.ingest("user1", [fact2]),
    )

    assert len(results) == 2
    calls = [call.args[0].lower() for call in mock_pool.execute.call_args_list]
    lock_calls = [c for c in calls if "pg_advisory_xact_lock" in c]
    assert len(lock_calls) == 2


async def test_ingest_insert_sql_passes_vector_as_parameter(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """The embedding vector is passed as a SQL parameter (not inlined)."""
    mock_pool.fetchval.side_effect = [None, "inserted-id"]
    fact = _make_fact()
    await initialized_store.ingest("user1", [fact])
    # The vector should appear as one of the positional args to pool.fetchval
    fetchval_args = mock_pool.fetchval.call_args_list[-1].args
    # args: (sql, memory_id, user_id, session_id, fact_text, score, timestamp, vec)
    assert any(isinstance(a, list) for a in fetchval_args), (
        "Expected embedding vector (list[float]) as a SQL parameter"
    )


async def test_ingest_in_batch_dedup_skips_identical_vector(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """Two facts with the same text produce the same vector; second is skipped."""
    text = "Identical fact text that triggers in-batch deduplication"
    fact1 = _make_fact(text=text)
    fact2 = _make_fact(text=text)  # same embedding ⇒ in-batch dedup
    ids = await initialized_store.ingest("user1", [fact1, fact2])
    assert len(ids) == 1
    assert ids[0] == fact1.memory_id


async def test_ingest_multiple_distinct_facts(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """Two facts with distinct text are both inserted."""
    fact1 = _make_fact(text="PostgreSQL is the primary database")
    fact2 = _make_fact(text="Redis handles session caching")
    ids = await initialized_store.ingest("user1", [fact1, fact2])
    assert len(ids) == 2
    assert set(ids) == {fact1.memory_id, fact2.memory_id}


# ── hybrid_search ─────────────────────────────────────────────────────────────


async def test_hybrid_search_sql_contains_cosine_distance_operator(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """hybrid_search SQL must use <=> for dense pgvector ranking."""
    q = SearchQuery(query="FastAPI deployment", user_id="user1")
    await initialized_store.hybrid_search(q)
    sql = mock_pool.fetch.call_args.args[0].lower()
    assert "<=>" in sql
    assert "order by" in sql


async def test_hybrid_search_returns_extracted_facts(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """Rows returned by pool.fetch are reconstructed as ExtractedFact objects."""
    ts = datetime.now(timezone.utc)
    mock_pool.fetch.return_value = [
        {
            "memory_id": "mem-abc",
            "user_id": "user1",
            "session_id": "s1",
            "fact_text": "FastAPI deployed on Kubernetes",
            "importance_score": 0.9,
            "timestamp": ts,
        }
    ]
    q = SearchQuery(query="deployment", user_id="user1")
    results = await initialized_store.hybrid_search(q)
    assert len(results) == 1
    assert results[0].memory_id == "mem-abc"
    assert results[0].fact_text == "FastAPI deployed on Kubernetes"
    assert results[0].user_id == "user1"


async def test_hybrid_search_empty_archive_returns_empty_list(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """hybrid_search returns [] when pool.fetch yields no rows."""
    mock_pool.fetch.return_value = []
    q = SearchQuery(query="nothing here", user_id="user1")
    results = await initialized_store.hybrid_search(q)
    assert results == []


async def test_hybrid_search_passes_vector_as_parameter(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """The query embedding vector is passed as a SQL parameter."""
    q = SearchQuery(query="test query", user_id="user1")
    await initialized_store.hybrid_search(q)
    fetch_args = mock_pool.fetch.call_args.args
    assert any(isinstance(a, list) for a in fetch_args), (
        "Expected embedding vector (list[float]) as a SQL parameter to pool.fetch"
    )


# ── delete (archive) ──────────────────────────────────────────────────────────


async def test_delete_archive_sql_uses_delete_returning(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """archive delete uses DELETE … RETURNING to detect existence."""
    mock_pool.fetchrow.return_value = None
    await initialized_store.delete("user1", "some-id")
    sql = mock_pool.fetchrow.call_args.args[0].lower()
    assert "delete from memory_archive" in sql
    assert "returning" in sql


async def test_delete_archive_existing_record_returns_true(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """delete returns True when the record was found and removed."""
    mock_pool.fetchrow.return_value = {"memory_id": "mem-1"}
    result = await initialized_store.delete("user1", "mem-1")
    assert result is True


async def test_delete_archive_nonexistent_record_returns_false(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """delete returns False when no matching record exists."""
    mock_pool.fetchrow.return_value = None
    result = await initialized_store.delete("user1", "ghost-id")
    assert result is False


async def test_delete_archive_passes_user_id_and_memory_id(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """delete passes both user_id and memory_id as SQL parameters."""
    mock_pool.fetchrow.return_value = None
    await initialized_store.delete("user42", "mem-xyz")
    args = mock_pool.fetchrow.call_args.args
    assert "user42" in args
    assert "mem-xyz" in args


# ── close / aclose ────────────────────────────────────────────────────────────


async def test_postgres_store_close_releases_pool(
    initialized_store: PostgresStore, mock_pool: AsyncMock
) -> None:
    """close() forwards to pool.close() and resets the initialized flag."""
    await initialized_store.close()
    mock_pool.close.assert_called_once()
    assert initialized_store._pool is None
    assert initialized_store._initialized is False


async def test_client_aclose_calls_store_close() -> None:
    """aclose() propagates to the backing store's close() method."""
    from memory_sdk.client import MemoryClient
    from memory_sdk.config import MemoryConfig

    cfg = MemoryConfig(STATE_DB_TYPE="postgresql", VECTOR_DB_TYPE="pgvector")
    mock_pool = _make_mock_pool()

    with patch("asyncpg.create_pool", new=AsyncMock(return_value=mock_pool)):
        client = MemoryClient(settings=cfg)

    # Simulate that lazy init already ran and the pool is live.
    store = client._archive._store
    store._pool = mock_pool
    store._initialized = True

    await client.aclose()
    mock_pool.close.assert_called_once()


# ── Client integration ────────────────────────────────────────────────────────


async def test_client_routes_to_postgres_store_when_configured() -> None:
    """MemoryClient uses PostgresStore for both engines when STATE_DB_TYPE='postgresql'."""
    from memory_sdk.client import MemoryClient
    from memory_sdk.config import MemoryConfig
    from memory_sdk.storage.postgres_store import PostgresStore

    cfg = MemoryConfig(STATE_DB_TYPE="postgresql", VECTOR_DB_TYPE="pgvector")
    mock_pool = _make_mock_pool()

    with patch("asyncpg.create_pool", new=AsyncMock(return_value=mock_pool)):
        client = MemoryClient(settings=cfg)

    # Both engines must be backed by the same PostgresStore instance.
    assert isinstance(client._archive._store, PostgresStore)
    assert isinstance(client._substrate._store, PostgresStore)
    # They must share a single pool (one store, two roles).
    assert client._archive._store is client._substrate._store

"""
PostgreSQL + pgvector implementation of both BaseVectorStore and BaseStateStore.

A single asyncpg connection pool serves both storage roles:

  Camp 2 (Active Substrate) — JSONB column in ``memory_state``.
  Camp 1 (Deep Archive)     — vector column in ``memory_archive`` via pgvector.

The schema is initialized lazily on the first method call; or call
``initialize_schema()`` explicitly at application startup.

DSN format accepted: ``postgresql://user:pass@host:port/db``
The SQLAlchemy ``+asyncpg`` dialect prefix is stripped automatically.

Deduplication strategy mirrors QdrantStore:
  Level 1 — in-batch: cosine similarity cross-check within the current ingest call.
  Level 2 — persistent: pgvector cosine-distance query (``<=>`` operator).
"""

from __future__ import annotations

import asyncio
import logging
import math
from typing import Callable, Optional

import asyncpg
from pgvector.asyncpg import register_vector

from memory_sdk.errors import MemoryStorageError

from memory_sdk.schemas import ExtractedFact, SearchQuery, SubstrateSection
from memory_sdk.storage.base import BaseStateStore, BaseVectorStore

logger = logging.getLogger(__name__)


def _hash_str(val: str | None) -> str:
    if not val:
        return ""
    import hashlib

    return hashlib.sha256(val.encode("utf-8")).hexdigest()[:12]


def _cosine_sim(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors (handles non-normalised inputs)."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    denom = norm_a * norm_b
    return dot / denom if denom > 0.0 else 0.0


class PostgresStore(BaseVectorStore, BaseStateStore):
    """Dual-role PostgreSQL backend: JSONB state store + pgvector archive.

    Implements both ``BaseVectorStore`` and ``BaseStateStore`` so a single
    instance can be injected into both ``ArchiveEngine`` and ``SubstrateEngine``,
    keeping the connection pool count minimal.

    Args:
        embed_fn: Synchronous callable mapping a text string to a float vector
            of length ``vector_size``.
        dsn: PostgreSQL connection string.  The ``postgresql+asyncpg://`` dialect
            prefix is stripped automatically if present.
        vector_size: Dimensionality of vectors produced by ``embed_fn``.
        dedup_threshold: Cosine similarity above which an incoming fact is
            treated as a duplicate and skipped during ingestion.
    """

    def __init__(
        self,
        embed_fn: Callable[[str], list[float]],
        dsn: str,
        vector_size: int = 1536,
        dedup_threshold: float = 0.95,
    ) -> None:
        if not isinstance(vector_size, int) or vector_size <= 0:
            raise ValueError("vector_size must be a positive integer")
        self._embed_fn = embed_fn
        # asyncpg does not recognise the SQLAlchemy dialect prefix.
        self._dsn: str = dsn.replace("postgresql+asyncpg://", "postgresql://")
        self._vector_size: int = vector_size
        self._dedup_threshold: float = dedup_threshold
        self._pool: Optional[asyncpg.Pool] = None
        self._initialized: bool = False
        self._init_lock: asyncio.Lock = asyncio.Lock()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def _ensure_initialized(self) -> None:
        """Lazily create the pool and schema on first access."""
        await self.initialize_schema()

    async def initialize_schema(self) -> None:
        """Create the asyncpg connection pool and ensure all tables exist.

        Executes four idempotent DDL statements:

        1. ``CREATE EXTENSION IF NOT EXISTS vector`` — enables pgvector.
        2. ``CREATE TABLE IF NOT EXISTS memory_state`` — JSONB substrate.
        3. ``CREATE TABLE IF NOT EXISTS memory_archive`` — vector archive.
        4. ``CREATE INDEX IF NOT EXISTS … USING hnsw`` — ANN index on embedding.

        Safe to call multiple times; all statements use ``IF NOT EXISTS``.
        ``register_vector`` is passed as the pool ``init`` hook so the
        pgvector codec is active on every connection.
        """
        if self._initialized:
            return
        async with self._init_lock:
            if self._initialized:
                return
            try:
                # Connect temporarily to run CREATE EXTENSION before pool registration hook runs
                conn = await asyncpg.connect(self._dsn)
                try:
                    await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                finally:
                    await conn.close()

                self._pool = await asyncpg.create_pool(self._dsn, init=register_vector)

                await self._pool.execute(
                    """
                    CREATE TABLE IF NOT EXISTS memory_state (
                        user_id  TEXT PRIMARY KEY,
                        sections JSONB NOT NULL DEFAULT '{}'::jsonb
                    );
                    """
                )

                await self._pool.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS memory_archive (
                        memory_id        TEXT        PRIMARY KEY,
                        user_id          TEXT        NOT NULL,
                        session_id       TEXT        NOT NULL,
                        fact_text        TEXT        NOT NULL,
                        importance_score FLOAT       NOT NULL,
                        timestamp        TIMESTAMPTZ NOT NULL,
                        embedding        vector({self._vector_size})
                    );
                    """
                )

                await self._pool.execute(
                    """
                    CREATE INDEX IF NOT EXISTS memory_archive_embedding_idx
                    ON memory_archive USING hnsw (embedding vector_cosine_ops);
                    """
                )

                await self._pool.execute(
                    """
                    CREATE INDEX IF NOT EXISTS memory_archive_user_ts_idx
                    ON memory_archive (user_id, timestamp);
                    """
                )

                await self._pool.execute(
                    """
                    CREATE INDEX IF NOT EXISTS memory_archive_fact_text_fts_idx
                    ON memory_archive USING gin (to_tsvector('english', fact_text));
                    """
                )
            except Exception as e:
                if self._pool is not None:
                    await self._pool.close()
                    self._pool = None
                if isinstance(e, asyncpg.PostgresError):
                    raise MemoryStorageError(
                        "Failed to initialize PostgreSQL schema"
                    ) from e
                raise

            self._initialized = True
            logger.info(
                "PostgresStore schema ready vector_size=%d dedup_threshold=%s",
                self._vector_size,
                self._dedup_threshold,
            )

    async def close(self) -> None:
        """Gracefully close the asyncpg connection pool.

        Safe to call when the pool has never been initialized.  After
        returning, the store can no longer be used unless ``initialize_schema``
        is called again.
        """
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
            self._initialized = False
            logger.info("PostgresStore pool closed")

    # ── BaseStateStore ────────────────────────────────────────────────────────

    async def get_sections(
        self,
        user_id: str,
        section_names: Optional[list[str]] = None,
    ) -> list[SubstrateSection]:
        """Retrieve substrate sections from the JSONB column.

        Args:
            user_id: Owning user whose Substrate to read.
            section_names: If provided, filter to only these sections; missing
                sections are silently omitted.  If ``None`` or empty, return all.

        Returns:
            List of ``SubstrateSection`` objects.
        """
        await self._ensure_initialized()
        row = await self._pool.fetchrow(  # type: ignore[union-attr]
            "SELECT sections FROM memory_state WHERE user_id = $1;",
            user_id,
        )
        if row is None:
            return []

        data: dict[str, str] = dict(row["sections"])

        if not section_names:
            return [
                SubstrateSection(section_name=k, content=v) for k, v in data.items()
            ]
        return [
            SubstrateSection(section_name=name, content=data[name])
            for name in section_names
            if name in data
        ]

    async def update_section(
        self,
        user_id: str,
        section_name: str,
        content: str,
    ) -> None:
        """Overwrite a Substrate section using an atomic JSONB upsert.

        Uses ``jsonb_set`` on conflict to replace the target key in-place.
        Creates the user row if it does not yet exist.

        Args:
            user_id: Owning user.
            section_name: Target section header (without ``##``).
            content: New content to store verbatim.
        """
        await self._ensure_initialized()
        await self._pool.execute(  # type: ignore[union-attr]
            """
            INSERT INTO memory_state (user_id, sections)
            VALUES ($1, jsonb_build_object($2::text, $3::text))
            ON CONFLICT (user_id) DO UPDATE
            SET sections = jsonb_set(
                memory_state.sections,
                ARRAY[$2::text],
                to_jsonb($3::text)
            );
            """,
            user_id,
            section_name,
            content,
        )
        logger.info(
            "update_section user=%s section=%s",
            _hash_str(user_id),
            _hash_str(section_name),
        )

    async def append_to_section(
        self,
        user_id: str,
        section_name: str,
        content: str,
    ) -> None:
        """Append content to a Substrate section via a JSONB conditional upsert.

        If the section already exists its content is preserved and ``content``
        is appended after a newline.  If it does not exist the section is
        created with ``content`` as its initial value.

        Args:
            user_id: Owning user.
            section_name: Target section header (without ``##``).
            content: Text to append.
        """
        await self._ensure_initialized()
        await self._pool.execute(  # type: ignore[union-attr]
            r"""
            INSERT INTO memory_state (user_id, sections)
            VALUES ($1, jsonb_build_object($2::text, $3::text))
            ON CONFLICT (user_id) DO UPDATE
            SET sections = CASE
                WHEN memory_state.sections ? $2
                THEN jsonb_set(
                    memory_state.sections,
                    ARRAY[$2::text],
                    to_jsonb(
                        (memory_state.sections ->> $2) || E'\n' || $3
                    )
                )
                ELSE jsonb_set(
                    memory_state.sections,
                    ARRAY[$2::text],
                    to_jsonb($3::text)
                )
            END;
            """,
            user_id,
            section_name,
            content,
        )
        logger.info(
            "append_to_section user=%s section=%s",
            _hash_str(user_id),
            _hash_str(section_name),
        )

    async def delete_section(
        self,
        user_id: str,
        section_name: str,
    ) -> bool:
        """Remove a section from the JSONB column using the ``-`` operator.

        Args:
            user_id: Owning user.
            section_name: Section header to remove (without ``##``).

        Returns:
            ``True`` if the section existed and was removed; ``False`` otherwise.
        """
        await self._ensure_initialized()
        row = await self._pool.fetchrow(  # type: ignore[union-attr]
            """
            UPDATE memory_state
            SET sections = sections - $2
            WHERE user_id = $1 AND sections ? $2
            RETURNING user_id;
            """,
            user_id,
            section_name,
        )
        existed = row is not None
        if existed:
            logger.info(
                "delete_section user=%s section=%s",
                _hash_str(user_id),
                _hash_str(section_name),
            )
        return existed

    # ── BaseVectorStore ───────────────────────────────────────────────────────

    async def ingest(
        self,
        user_id: str,
        facts: list[ExtractedFact],
    ) -> list[str]:
        """Upsert extracted facts with two-level semantic deduplication.

        **Level 1 — in-batch:** cross-checks each new vector against vectors
        already accepted in this call using cosine similarity.

        **Level 2 — persistent:** queries ``memory_archive`` with the pgvector
        cosine-distance operator (``<=>``) to catch near-duplicates from prior
        sessions.  A distance of ``<= (1 - dedup_threshold)`` means the vectors
        are too similar and the fact is skipped.

        Args:
            user_id: Owning user.
            facts: Validated ``ExtractedFact`` objects to persist.

        Returns:
            List of ``memory_id`` strings for facts actually inserted.
        """
        await self._ensure_initialized()
        inserted: list[str] = []
        batch_vectors: list[list[float]] = []

        async with self._pool.acquire() as conn:  # type: ignore[union-attr]
            async with conn.transaction():
                # Acquire a transaction-scoped advisory lock based on user_id hash
                await conn.execute(
                    "SELECT pg_advisory_xact_lock(hashtext($1));", user_id
                )

                for fact in facts:
                    if fact.user_id != user_id:
                        raise ValueError(
                            f"Fact user_id {fact.user_id!r} does not match ingest user_id {user_id!r}"
                        )
                    vec = self._embed_fn(fact.fact_text)
                    if len(vec) != self._vector_size:
                        raise ValueError(
                            f"Embedder returned vector of length {len(vec)}, expected {self._vector_size}"
                        )

                    # Level 1: in-batch deduplication (guards within-call duplicates).
                    if any(
                        _cosine_sim(vec, bv) >= self._dedup_threshold
                        for bv in batch_vectors
                    ):
                        logger.info(
                            "ingest: in-batch dedup skip user=%s memory_id=%s",
                            _hash_str(user_id),
                            fact.memory_id,
                        )
                        continue

                    # Level 2: persistent deduplication via pgvector cosine distance.
                    # <=> returns cosine distance; threshold = 1 - similarity_threshold.
                    existing = await conn.fetchval(
                        """
                        SELECT memory_id FROM memory_archive
                        WHERE user_id = $1
                          AND embedding <=> $2 <= $3
                        ORDER BY embedding <=> $2
                        LIMIT 1;
                        """,
                        user_id,
                        vec,
                        1.0 - self._dedup_threshold,
                    )
                    if existing is not None:
                        logger.info(
                            "ingest: persistent dedup skip user=%s memory_id=%s",
                            _hash_str(user_id),
                            fact.memory_id,
                        )
                        continue

                    inserted_id = await conn.fetchval(
                        """
                        INSERT INTO memory_archive
                            (memory_id, user_id, session_id, fact_text,
                             importance_score, timestamp, embedding)
                        VALUES ($1, $2, $3, $4, $5, $6, $7)
                        ON CONFLICT (memory_id) DO NOTHING
                        RETURNING memory_id;
                        """,
                        fact.memory_id,
                        fact.user_id,
                        fact.session_id,
                        fact.fact_text,
                        fact.importance_score,
                        fact.timestamp,
                        vec,
                    )
                    if inserted_id:
                        inserted.append(inserted_id)
                        batch_vectors.append(vec)
                        logger.info(
                            "ingest: stored memory_id=%s user=%s",
                            inserted_id,
                            _hash_str(user_id),
                        )

        return inserted

    async def hybrid_search(
        self,
        query: SearchQuery,
    ) -> list[ExtractedFact]:
        """Execute hybrid dense + sparse retrieval.

        Blends pgvector cosine similarity (dense) with PostgreSQL full-text
        ``ts_rank`` scoring (sparse):

            score = dense_weight * (1 − embedding <=> query_vec)
                  + sparse_weight * ts_rank(fact_text, query_text)

        Optional ``user_id``, ``after``, and ``before`` filters are passed as
        nullable SQL parameters; passing ``NULL`` disables each filter.

        Args:
            query: ``SearchQuery`` carrying text, blend weights, pagination, and
                optional user / temporal filters.

        Returns:
            Ranked list of ``ExtractedFact`` objects bounded by ``query.top_k``,
            starting at ``query.offset``.
        """
        await self._ensure_initialized()
        query_vec = self._embed_fn(query.query)
        if len(query_vec) != self._vector_size:
            raise ValueError(
                f"Embedder returned vector of length {len(query_vec)}, expected {self._vector_size}"
            )

        rows = await self._pool.fetch(  # type: ignore[union-attr]
            """
            WITH candidate_docs AS (
                (
                    SELECT * FROM memory_archive
                    WHERE ($1::TEXT IS NULL OR user_id = $1)
                      AND ($2::TIMESTAMPTZ IS NULL OR timestamp > $2)
                      AND ($3::TIMESTAMPTZ IS NULL OR timestamp < $3)
                    ORDER BY embedding <=> $5
                    LIMIT GREATEST($8 + $9, 100)
                )
                UNION
                (
                    SELECT * FROM memory_archive
                    WHERE ($1::TEXT IS NULL OR user_id = $1)
                      AND ($2::TIMESTAMPTZ IS NULL OR timestamp > $2)
                      AND ($3::TIMESTAMPTZ IS NULL OR timestamp < $3)
                    ORDER BY ts_rank(to_tsvector('english', fact_text), plainto_tsquery('english', $7)) DESC
                    LIMIT GREATEST($8 + $9, 100)
                )
            ),
            ranked_docs AS (
                SELECT
                    memory_id, user_id, session_id, fact_text,
                    importance_score, timestamp,
                    (1 - (embedding <=> $5)) AS dense_score,
                    ts_rank(
                        to_tsvector('english', fact_text),
                        plainto_tsquery('english', $7)
                    ) AS raw_sparse_score
                FROM candidate_docs
            ),
            normalized_docs AS (
                SELECT *,
                    CASE WHEN MAX(raw_sparse_score) OVER () > 0
                         THEN raw_sparse_score / MAX(raw_sparse_score) OVER ()
                         ELSE 0
                    END AS sparse_score
                FROM ranked_docs
            )
            SELECT memory_id, user_id, session_id, fact_text, importance_score, timestamp
            FROM normalized_docs
            ORDER BY ($4 * dense_score + $6 * sparse_score) DESC
            LIMIT $8 OFFSET $9;
            """,
            query.user_id,
            query.after,
            query.before,
            query.dense_weight,
            query_vec,
            query.sparse_weight,
            query.query,
            query.top_k,
            query.offset,
        )

        return [
            ExtractedFact(
                memory_id=str(row["memory_id"]),
                user_id=str(row["user_id"]),
                session_id=str(row["session_id"]),
                fact_text=str(row["fact_text"]),
                importance_score=float(row["importance_score"]),
                timestamp=row["timestamp"],
            )
            for row in rows
        ]

    async def delete(self, user_id: str, memory_id: str) -> bool:
        """Permanently remove a single fact from the archive.

        Args:
            user_id: Must match the owning user of the record.
            memory_id: Unique identifier of the fact to delete.

        Returns:
            ``True`` if a record was found and deleted; ``False`` otherwise.
        """
        await self._ensure_initialized()
        row = await self._pool.fetchrow(  # type: ignore[union-attr]
            """
            DELETE FROM memory_archive
            WHERE user_id = $1 AND memory_id = $2
            RETURNING memory_id;
            """,
            user_id,
            memory_id,
        )
        found = row is not None
        if found:
            logger.info(
                "delete: removed memory_id=%s user=%s", memory_id, _hash_str(user_id)
            )
        return found

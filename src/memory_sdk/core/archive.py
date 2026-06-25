"""
Camp 1 — Deep Archive Engine.

ArchiveEngine wraps a BaseVectorStore to provide the immutable vector
ledger layer of the Two-Brain memory system.  All persistence is delegated
to the injected store; this layer adds:

  - Input validation: empty/whitespace user_id raises ValueError before any
    store call — the engine acts as a firewall against malformed upstream input.
  - Exception translation: vendor-specific errors are caught and re-raised as
    MemoryStorageError so callers never handle Qdrant or asyncpg exceptions
    directly, keeping the public contract stable across backend swaps.
  - Ingestion batching: large fact lists are chunked into fixed-size batches
    before being passed to the store, guarding against HTTP payload limits
    (Qdrant REST) and transaction memory bloat (PostgreSQL).
  - Structured logging at INFO (success) and ERROR (failure) levels.

Key invariant enforced by the underlying store:
  Skip insertion if semantic similarity to any existing record exceeds 0.95.
"""

from __future__ import annotations

import logging

from memory_sdk.errors import MemoryStorageError
from memory_sdk.schemas import ExtractedFact, SearchQuery
from memory_sdk.storage.base import BaseVectorStore

logger = logging.getLogger(__name__)


def _hash_str(val: str | None) -> str:
    if not val:
        return ""
    import hashlib

    return hashlib.sha256(val.encode("utf-8")).hexdigest()[:12]


_DEFAULT_INGEST_BATCH_SIZE = 100


def _require_user_id(user_id: str) -> None:
    """Raise ValueError if user_id is empty or whitespace-only."""
    if not user_id or not user_id.strip():
        raise ValueError("user_id cannot be empty or whitespace")


class ArchiveEngine:
    """Business-logic wrapper around BaseVectorStore for the Deep Archive.

    The engine owns no state — all persistence is delegated to the injected
    ``store``.  Callers must pass a concrete ``BaseVectorStore`` implementation
    at construction time; the engine never imports a specific driver.

    Args:
        store: Any concrete implementation of ``BaseVectorStore``.
        ingest_batch_size: Maximum number of ``ExtractedFact`` objects passed
            to the store in a single ``ingest`` call.  Protects against HTTP
            payload limits and transaction memory spikes.  Defaults to 100.
    """

    def __init__(
        self,
        store: BaseVectorStore,
        ingest_batch_size: int = _DEFAULT_INGEST_BATCH_SIZE,
    ) -> None:
        if ingest_batch_size <= 0:
            raise ValueError("ingest_batch_size must be positive")
        self._store = store
        self._ingest_batch_size = ingest_batch_size

    async def ingest(
        self,
        user_id: str,
        facts: list[ExtractedFact],
    ) -> list[str]:
        """Upsert extracted facts into the Deep Archive.

        Facts are submitted to the store in chunks of ``ingest_batch_size`` to
        guard against payload limits.  Semantic deduplication (threshold ≥ 0.95)
        is enforced by the underlying store.  Returns only the IDs of facts that
        were actually inserted; near-duplicates are excluded.

        Args:
            user_id: Owning user; used for scoping and payload metadata.
                Must be non-empty.
            facts: Validated ``ExtractedFact`` objects to persist.

        Returns:
            List of ``memory_id`` strings for facts that were inserted.

        Raises:
            ValueError: If ``user_id`` is empty or whitespace.
            MemoryStorageError: If the storage backend raises any exception.
        """
        _require_user_id(user_id)
        for fact in facts:
            if fact.user_id != user_id:
                raise ValueError(
                    f"Fact user_id {fact.user_id!r} does not match ingest user_id {user_id!r}"
                )
        logger.info(
            "ingest: start user=<redacted> facts=%d batch_size=%d",
            len(facts),
            self._ingest_batch_size,
        )
        all_inserted: list[str] = []
        for batch_start in range(0, max(len(facts), 1), self._ingest_batch_size):
            batch = facts[batch_start : batch_start + self._ingest_batch_size]
            if not batch:
                break
            try:
                ids = await self._store.ingest(user_id, batch)
                all_inserted.extend(ids)
            except ValueError:
                raise
            except Exception as e:
                logger.error(
                    "ingest: FAILED user=<redacted> batch_start=%d",
                    batch_start,
                    exc_info=True,
                )
                raise MemoryStorageError(
                    "Failed to ingest facts due to a storage error"
                ) from e
        logger.info(
            "ingest: complete user=<redacted> submitted=%d inserted=%d",
            len(facts),
            len(all_inserted),
        )
        return all_inserted

    async def hybrid_search(
        self,
        query: SearchQuery,
    ) -> list[ExtractedFact]:
        """Execute a hybrid dense + sparse retrieval against the archive.

        Blends dense semantic search with sparse BM25 keyword scoring as
        configured by ``query.dense_weight`` / ``query.sparse_weight``.
        Results are exact, detailed chunks — never summaries.

        Args:
            query: ``SearchQuery`` carrying the text, blend weights,
                pagination parameters, and optional user / temporal filters.

        Returns:
            Ranked list of ``ExtractedFact`` objects bounded by
            ``query.top_k``, starting at ``query.offset``.

        Raises:
            MemoryStorageError: If the storage backend raises any exception.
        """
        _require_user_id(query.user_id)
        logger.debug(
            "hybrid_search: user=%s query=%s top_k=%d offset=%d",
            _hash_str(query.user_id),
            _hash_str(query.query),
            query.top_k,
            query.offset,
        )
        logger.info(
            "hybrid_search: request started user=<redacted> top_k=%d offset=%d",
            query.top_k,
            query.offset,
        )
        try:
            results = await self._store.hybrid_search(query)
        except Exception as e:
            logger.error("hybrid_search: FAILED user=<redacted>", exc_info=True)
            raise MemoryStorageError(
                "Failed to search archive due to a storage error"
            ) from e
        logger.info(
            "hybrid_search: returned %d results user=<redacted>",
            len(results),
        )
        return results

    async def delete(
        self,
        user_id: str,
        memory_id: str,
    ) -> bool:
        """Permanently remove a fact from the archive.

        Args:
            user_id: Must match the owning user of the record.  Must be
                non-empty.
            memory_id: Unique identifier of the fact to delete.

        Returns:
            ``True`` if a record was found and deleted; ``False`` otherwise.

        Raises:
            ValueError: If ``user_id`` is empty or whitespace.
            MemoryStorageError: If the storage backend raises any exception.
        """
        _require_user_id(user_id)
        logger.info("delete: user=<redacted> memory_id=<redacted>")
        try:
            result = await self._store.delete(user_id, memory_id)
        except Exception as e:
            logger.error(
                "delete: FAILED user=<redacted> memory_id=<redacted>",
                exc_info=True,
            )
            raise MemoryStorageError(
                "Failed to delete fact due to a storage error"
            ) from e
        if result:
            logger.info("delete: success memory_id=<redacted>")
        else:
            logger.info("delete: not found memory_id=<redacted>")
        return result

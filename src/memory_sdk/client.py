"""
MemoryClient — the single public entry point for the Memory SDK.

Wires together:
  - SubstrateEngine  (Camp 2: mutable Markdown state)
  - ArchiveEngine    (Camp 1: immutable vector ledger)
  - ConsolidationWorker (async reconciliation pipeline)

RUN_MODE enforcement:
  - 'server': every public method raises ValueError for empty / whitespace user_id.
  - 'local' : user_id is accepted as-is; intended for single-user local development.

Storage defaults (Phase 5):
  - State  : LocalJsonStore (file-backed JSON, no Docker required)
  - Vectors: QdrantStore    (in-memory Qdrant, no server required)

Swap backends in Phase 6 by instantiating the appropriate concrete stores
and passing them via the private _archive / _substrate / _worker parameters
(for testing) or by changing the factory in __init__.
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Optional

from memory_sdk.config import MemoryConfig, get_settings
from memory_sdk.core.archive import ArchiveEngine
from memory_sdk.core.substrate import SubstrateEngine
from memory_sdk.core.worker import ConsolidationWorker
from memory_sdk.schemas import (
    ExtractedFact,
    MemoryPayload,
    SearchQuery,
    SubstrateSection,
)
from memory_sdk.storage.local_json_store import LocalJsonStore
from memory_sdk.storage.qdrant_store import QdrantStore

logger = logging.getLogger(__name__)


def _hash_str(val: Optional[str]) -> str:
    if not val:
        return ""
    return hashlib.sha256(val.encode("utf-8")).hexdigest()[:12]


# ── Default LLM function ──────────────────────────────────────────────────────


async def _default_llm_fn(system: str, user: str) -> str:
    """No-op LLM used when no llm_fn is provided at construction.

    Returns minimal valid JSON so the worker pipeline completes without
    error.  The coreference step receives this as plain text (which is
    fine — it just passes an empty structure as the resolved transcript).
    """
    logger.warning(
        "No llm_fn injected into MemoryClient; consolidation will produce no facts."
    )
    return '{"conflicts": [], "facts": []}'


# ── Deterministic embed function for local / Phase-5 use ─────────────────────


def _build_embed_fn(dimension: int = 1536) -> Callable[[str], list[float]]:
    """Return a hash-based, deterministic embedding function.

    Produces normalised unit vectors of the requested dimensionality.
    Suitable for local development and testing; replace with a real
    embedding provider in Phase 6.
    """

    def embed(text: str) -> list[float]:
        raw: list[float] = []
        seed = text.encode("utf-8")
        while len(raw) < dimension:
            seed = hashlib.sha256(seed).digest()
            raw.extend(float(b) / 255.0 for b in seed)
        vec = raw[:dimension]
        norm = math.sqrt(sum(x * x for x in vec))
        return [x / norm for x in vec] if norm > 0.0 else vec

    return embed


# ── MemoryClient ──────────────────────────────────────────────────────────────


class MemoryClient:
    """Public entry point for the Memory SDK.

    On construction, reads the central ``MemoryConfig`` (or accepts one via
    ``settings``) and instantiates the full engine stack unless pre-built
    engines are injected via the private underscore parameters.

    Args:
        llm_fn: Async callable ``(system: str, user: str) -> str`` used by the
            ConsolidationWorker.  Defaults to a no-op that produces no facts.
        settings: Optional ``MemoryConfig`` override; if ``None``,
            ``get_settings()`` is called.  Useful in tests to control
            ``RUN_MODE`` without patching environment variables.
        _archive: Pre-built ``ArchiveEngine`` (for testing).  If provided,
            ``_substrate`` must also be provided.
        _substrate: Pre-built ``SubstrateEngine`` (for testing).
        _worker: Pre-built ``ConsolidationWorker`` (for testing).  If
            ``None`` and engines are injected, a worker is constructed from
            the injected engines and ``llm_fn``.
    """

    def __init__(
        self,
        llm_fn: Optional[Callable[[str, str], Awaitable[str]]] = None,
        *,
        settings: Optional[MemoryConfig] = None,
        _archive: Optional[ArchiveEngine] = None,
        _substrate: Optional[SubstrateEngine] = None,
        _worker: Optional[ConsolidationWorker] = None,
    ) -> None:
        cfg: MemoryConfig = settings if settings is not None else get_settings()
        self._run_mode: str = cfg.RUN_MODE

        effective_llm_fn = llm_fn or _default_llm_fn

        if (_archive is not None) != (_substrate is not None):
            raise ValueError("Must provide both _archive and _substrate, or neither.")

        if _archive is not None and _substrate is not None:
            self._archive = _archive
            self._substrate = _substrate
            self._worker = _worker or ConsolidationWorker(
                substrate=self._substrate,
                archive=self._archive,
                llm_fn=effective_llm_fn,
            )
        elif cfg.STATE_DB_TYPE == "postgresql" and cfg.VECTOR_DB_TYPE == "pgvector":
            # PostgresStore implements both BaseVectorStore and BaseStateStore;
            # a single instance is shared between both engines.
            from memory_sdk.storage.postgres_store import PostgresStore

            pg_store = PostgresStore(
                embed_fn=_build_embed_fn(cfg.EMBEDDING_DIMENSION),
                dsn=cfg.POSTGRES_DSN,
                vector_size=cfg.EMBEDDING_DIMENSION,
                dedup_threshold=cfg.DEDUP_SIMILARITY_THRESHOLD,
            )
            self._substrate = SubstrateEngine(pg_store)
            self._archive = ArchiveEngine(pg_store)
            self._worker = _worker or ConsolidationWorker(
                substrate=self._substrate,
                archive=self._archive,
                llm_fn=effective_llm_fn,
            )
        elif cfg.STATE_DB_TYPE == "local_json" and cfg.VECTOR_DB_TYPE == "qdrant":
            state_store = LocalJsonStore(directory=cfg.LOCAL_JSON_DIR)
            vector_store = QdrantStore(
                embed_fn=_build_embed_fn(cfg.EMBEDDING_DIMENSION),
                vector_size=cfg.EMBEDDING_DIMENSION,
                collection_name=cfg.QDRANT_COLLECTION,
                dedup_threshold=cfg.DEDUP_SIMILARITY_THRESHOLD,
                location=cfg.QDRANT_URL,
            )
            self._substrate = SubstrateEngine(state_store)
            self._archive = ArchiveEngine(vector_store)
            self._worker = _worker or ConsolidationWorker(
                substrate=self._substrate,
                archive=self._archive,
                llm_fn=effective_llm_fn,
            )
        else:
            raise ValueError(
                f"Unsupported storage backend combination: state={cfg.STATE_DB_TYPE}, vector={cfg.VECTOR_DB_TYPE}"
            )

        logger.info("MemoryClient ready run_mode=%s", self._run_mode)

    def _validate_user_id(self, user_id: str) -> None:
        """Raise ValueError when user_id is empty or whitespace."""
        if not user_id or not user_id.strip():
            raise ValueError("user_id cannot be empty or whitespace")

    def _get_effective_user_id(self, user_id: str) -> str:
        """Return the user_id to use, normalising to a local sentinel in local mode."""
        if self._run_mode == "local" and (not user_id or not user_id.strip()):
            return "default_local_user"
        self._validate_user_id(user_id)
        return user_id

    # ── Public API ────────────────────────────────────────────────────────────

    async def ingest(self, payload: MemoryPayload) -> list[ExtractedFact]:
        """Run the consolidation pipeline on a conversation payload.

        Triggers coreference resolution, conflict detection, and high-fidelity
        fact extraction, then persists the results to the Deep Archive.

        Args:
            payload: Validated ``MemoryPayload`` containing the conversation
                transcript.  The ``user_id`` field is used for both validation
                and scoping.

        Returns:
            List of ``ExtractedFact`` objects produced by the worker and
            ingested into the archive.

        Raises:
            ValueError: If ``RUN_MODE='server'`` and ``payload.user_id`` is
                empty or whitespace.
        """
        payload.user_id = self._get_effective_user_id(payload.user_id)
        logger.debug(
            "ingest: user=%s session=%s",
            _hash_str(payload.user_id),
            _hash_str(payload.session_id),
        )
        logger.info("ingest: request started for redacted user")
        return await self._worker.consolidate(payload)

    async def search(
        self,
        user_id: str,
        query: str,
        top_k: int = 10,
        before: Optional[datetime] = None,
        after: Optional[datetime] = None,
        offset: int = 0,
    ) -> list[ExtractedFact]:
        """Search the Deep Archive for memories relevant to ``query``.

        Builds a ``SearchQuery`` and delegates to ``ArchiveEngine.hybrid_search``.

        Args:
            user_id: Owning user whose archive to search.
            query: Natural-language search string.
            top_k: Maximum number of results to return (default ``10``).
            before: Return only facts extracted before this UTC datetime.
            after: Return only facts extracted after this UTC datetime.
            offset: Pagination offset — skip this many ranked results.

        Returns:
            Ranked list of ``ExtractedFact`` objects.

        Raises:
            ValueError: If ``RUN_MODE='server'`` and ``user_id`` is empty or
                whitespace.
        """
        user_id = self._get_effective_user_id(user_id)
        logger.debug(
            "search: user=%s query=%s before=%s after=%s top_k=%d offset=%d",
            _hash_str(user_id),
            _hash_str(query),
            before.isoformat() if before else None,
            after.isoformat() if after else None,
            top_k,
            offset,
        )
        logger.info("search: request started for redacted user and query")

        search_query = SearchQuery(
            query=query,
            user_id=user_id,
            top_k=top_k,
            offset=offset,
            before=before,
            after=after,
        )
        return await self._archive.hybrid_search(search_query)

    async def get_state(
        self,
        user_id: str,
        section_names: Optional[list[str]] = None,
    ) -> list[SubstrateSection]:
        """Retrieve the user's Active Substrate state.

        Args:
            user_id: Owning user whose state to retrieve.
            section_names: If provided, return only the named sections.
                Pass ``None`` to retrieve all sections.

        Returns:
            List of ``SubstrateSection`` objects.

        Raises:
            ValueError: If ``RUN_MODE='server'`` and ``user_id`` is empty or
                whitespace.
        """
        user_id = self._get_effective_user_id(user_id)
        logger.debug(
            "get_state: user=%s sections=%s",
            _hash_str(user_id),
            [_hash_str(s) for s in section_names] if section_names else None,
        )
        logger.info("get_state: request started for redacted user")
        return await self._substrate.get_sections(user_id, section_names)

    async def aclose(self) -> None:
        """Gracefully shut down underlying storage connections.

        Calls ``close()`` on each unique backing store (Archive and Substrate
        may share the same instance when PostgresStore is used).  Safe to call
        even when a store has no ``close`` method (e.g., in-memory fallbacks).
        """
        seen: set[int] = set()
        for store in (self._archive._store, self._substrate._store):
            if id(store) not in seen:
                seen.add(id(store))
                if hasattr(store, "close"):
                    await store.close()
        logger.info("MemoryClient connections closed")

    async def delete_memory(self, user_id: str, memory_id: str) -> bool:
        """Permanently delete a fact from the Deep Archive.

        Args:
            user_id: Must match the owning user of the record.
            memory_id: Unique identifier of the fact to delete.

        Returns:
            ``True`` if the record was found and deleted; ``False`` otherwise.

        Raises:
            ValueError: If ``RUN_MODE='server'`` and ``user_id`` is empty or
                whitespace.
        """
        user_id = self._get_effective_user_id(user_id)
        logger.debug(
            "delete_memory: user=%s memory_id=%s",
            _hash_str(user_id),
            _hash_str(memory_id),
        )
        logger.info("delete_memory: request started for redacted user")
        return await self._archive.delete(user_id, memory_id)

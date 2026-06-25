"""
Qdrant-backed implementation of BaseVectorStore.

Supports in-memory mode (location=':memory:') for local development and
testing without a running Qdrant server, and a URL-based mode for production.

Hybrid search blends:
  - Dense: cosine similarity via Qdrant.
  - Sparse: BM25 scoring via rank-bm25 over the in-memory text corpus.

The embedding function is injected at construction to remain provider-agnostic.
AsyncQdrantClient is used throughout so HTTP calls to a remote server never
block the ASGI event loop.
"""

from __future__ import annotations

import asyncio
import logging
import math
from datetime import datetime
from typing import Callable, Optional

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointIdsList,
    PointStruct,
    VectorParams,
)
from rank_bm25 import BM25Okapi

from memory_sdk.schemas import ExtractedFact, SearchQuery
from memory_sdk.storage.base import BaseVectorStore

logger = logging.getLogger(__name__)

_DEFAULT_COLLECTION = "memories"
_DEFAULT_DEDUP_THRESHOLD = 0.95


def _cosine_sim(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors (handles non-normalised inputs)."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    denom = norm_a * norm_b
    return dot / denom if denom > 0.0 else 0.0


def _hash_str(val: str | None) -> str:
    if not val:
        return ""
    import hashlib

    return hashlib.sha256(val.encode("utf-8")).hexdigest()[:12]


class QdrantStore(BaseVectorStore):
    """Async Qdrant implementation of BaseVectorStore.

    Uses ``AsyncQdrantClient`` so remote HTTP/gRPC calls are non-blocking.
    In-memory mode (``location=':memory:'``) is supported for local testing
    and runs without a server.

    An in-process ``_facts`` dict mirrors every stored fact to drive BM25
    scoring and fast reconstruction.  It is kept in sync with Qdrant on
    every ingest and delete.

    Deduplication operates at two levels:
    1. **In-batch**: vectors already processed in the current ``ingest`` call
       are cross-checked via cosine similarity before any Qdrant query.
    2. **Persistent**: a ``query_points`` call with ``score_threshold`` guards
       against near-duplicates from earlier sessions.

    Args:
        embed_fn: Synchronous callable mapping a text string to a float vector.
        vector_size: Dimensionality of vectors produced by ``embed_fn``.
        collection_name: Qdrant collection name to use.
        dedup_threshold: Cosine similarity above which an incoming fact is
            treated as a duplicate and skipped.
        location: Qdrant location string (``':memory:'`` or a server URL).
    """

    def __init__(
        self,
        embed_fn: Callable[[str], list[float]],
        vector_size: int = 1536,
        collection_name: str = _DEFAULT_COLLECTION,
        dedup_threshold: float = _DEFAULT_DEDUP_THRESHOLD,
        location: str = ":memory:",
    ) -> None:
        self._embed_fn = embed_fn
        self._vector_size = vector_size
        self._collection_name = collection_name
        self._dedup_threshold = dedup_threshold
        self._client = AsyncQdrantClient(location=location)
        self._initialized = False
        self._init_lock = asyncio.Lock()
        self._user_locks: dict[str, asyncio.Lock] = {}

    async def close(self) -> None:
        """Close the underlying AsyncQdrantClient."""
        if hasattr(self, "_client") and self._client is not None:
            await self._client.close()

    def _get_user_lock(self, user_id: str) -> asyncio.Lock:
        if user_id not in self._user_locks:
            self._user_locks[user_id] = asyncio.Lock()
        return self._user_locks[user_id]

    # ── Private helpers ───────────────────────────────────────────────────────

    async def _ensure_collection(self) -> None:
        if self._initialized:
            return
        async with self._init_lock:
            if self._initialized:
                return
            collections = await self._client.get_collections()
            existing = {c.name for c in collections.collections}
            if self._collection_name not in existing:
                await self._client.create_collection(
                    collection_name=self._collection_name,
                    vectors_config=VectorParams(
                        size=self._vector_size, distance=Distance.COSINE
                    ),
                )
            self._initialized = True

    def _build_user_filter(
        self,
        user_id: Optional[str],
        before: Optional[datetime] = None,
        after: Optional[datetime] = None,
    ) -> Optional[Filter]:
        conditions = []
        if user_id is not None:
            conditions.append(
                FieldCondition(key="user_id", match=MatchValue(value=user_id))
            )
        if before is not None or after is not None:
            from qdrant_client.models import DatetimeRange

            conditions.append(
                FieldCondition(
                    key="timestamp", range=DatetimeRange(gt=after, lt=before)
                )
            )
        if not conditions:
            return None
        return Filter(must=conditions)

    # ── BaseVectorStore interface ──────────────────────────────────────────────

    async def ingest(
        self,
        user_id: str,
        facts: list[ExtractedFact],
    ) -> list[str]:
        """Upsert facts into the archive with two-level semantic deduplication.

        Level 1 — in-batch: cross-check the new vector against every vector
        already processed in this call to catch duplicates within a single
        payload before Qdrant's index is updated.

        Level 2 — persistent: query Qdrant with ``score_threshold`` to catch
        near-duplicates from previous sessions.

        Args:
            user_id: Owning user.
            facts: Validated ExtractedFact objects to persist.

        Returns:
            List of ``memory_id`` strings for facts that were actually inserted.
        """
        await self._ensure_collection()
        inserted: list[str] = []
        batch_vectors: list[list[float]] = []  # vectors accepted so far in this call

        async with self._get_user_lock(user_id):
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

                # Level 1: in-batch dedup (catches duplicates before Qdrant indexes them).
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

                # Level 2: persistent dedup via Qdrant similarity search.
                hits = await self._client.query_points(
                    collection_name=self._collection_name,
                    query=vec,
                    limit=1,
                    score_threshold=self._dedup_threshold,
                    query_filter=self._build_user_filter(user_id),
                    with_payload=False,
                )
                if hits.points:
                    logger.info(
                        "ingest: persistent dedup skip user=%s memory_id=%s",
                        _hash_str(user_id),
                        fact.memory_id,
                    )
                    continue

                payload: dict[str, object] = {
                    "memory_id": fact.memory_id,
                    "user_id": fact.user_id,
                    "session_id": fact.session_id,
                    "fact_text": fact.fact_text,
                    "importance_score": fact.importance_score,
                    "timestamp": fact.timestamp.isoformat(),
                }
                await self._client.upsert(
                    collection_name=self._collection_name,
                    points=[
                        PointStruct(id=fact.memory_id, vector=vec, payload=payload)
                    ],
                )
                inserted.append(fact.memory_id)
                batch_vectors.append(vec)
                logger.info(
                    "ingest: stored memory_id=%s user=%s",
                    fact.memory_id,
                    _hash_str(user_id),
                )

        return inserted

    async def hybrid_search(
        self,
        query: SearchQuery,
    ) -> list[ExtractedFact]:
        """Execute hybrid dense + sparse retrieval.

        Combines Qdrant cosine similarity (dense) with BM25 keyword scoring
        (sparse) using the configured ``dense_weight`` / ``sparse_weight``:

            combined = dense_weight * cosine_score + sparse_weight * bm25_score

        BM25 scores are normalised to [0, 1] before blending.  Temporal
        filters from ``query.before`` / ``query.after`` are applied post-merge.

        Args:
            query: SearchQuery carrying the text, blend weights, pagination
                parameters, and optional user / temporal filters.

        Returns:
            Ranked list of ExtractedFact objects bounded by ``query.top_k``,
            starting at ``query.offset``.
        """
        await self._ensure_collection()

        query_vec = self._embed_fn(query.query)
        if len(query_vec) != self._vector_size:
            raise ValueError(
                f"Embedder returned vector of length {len(query_vec)}, expected {self._vector_size}"
            )
        limit = max(100, query.offset + query.top_k * 2)

        # Bounded candidate retrieval using query_points with user and date/time filters
        hits = await self._client.query_points(
            collection_name=self._collection_name,
            query=query_vec,
            query_filter=self._build_user_filter(
                query.user_id, before=query.before, after=query.after
            ),
            limit=limit,
            with_payload=True,
            with_vectors=True,
        )
        candidate_points = hits.points if hasattr(hits, "points") else hits

        if not candidate_points:
            return []

        # Parse payloads into ExtractedFact objects and calculate dense scores manually
        facts_list: list[ExtractedFact] = []
        dense_score_map: dict[str, float] = {}
        for p in candidate_points:
            payload = p.payload or {}
            # Retrieve vector and handle single unnamed vector
            vector_data = p.vector
            if isinstance(vector_data, dict):
                # Named vectors or multiple vectors config fallback
                vec = vector_data.get("") or list(vector_data.values())[0]
            else:
                vec = vector_data

            fact = ExtractedFact(
                memory_id=str(p.id),
                user_id=str(payload.get("user_id", "")),
                session_id=str(payload.get("session_id", "")),
                fact_text=str(payload.get("fact_text", "")),
                importance_score=float(payload.get("importance_score", 0.0)),
                timestamp=datetime.fromisoformat(str(payload.get("timestamp"))),
            )
            facts_list.append(fact)

            # Compute dense score using _cosine_sim
            if vec:
                dense_score_map[fact.memory_id] = _cosine_sim(query_vec, vec)
            else:
                dense_score_map[fact.memory_id] = 0.0

        # BM25 over the relevant corpus
        corpus_texts = [f.fact_text for f in facts_list]
        tokenized = [t.lower().split() for t in corpus_texts]
        bm25 = BM25Okapi(tokenized)
        raw_scores = bm25.get_scores(query.query.lower().split())
        max_bm25 = float(raw_scores.max()) if len(raw_scores) > 0 else 0.0
        normalizer = max_bm25 if max_bm25 > 0.0 else 1.0

        scored: list[tuple[float, ExtractedFact]] = []
        for i, fact in enumerate(facts_list):
            dense_s = dense_score_map.get(fact.memory_id, 0.0)
            sparse_s = float(raw_scores[i]) / normalizer
            combined = query.dense_weight * dense_s + query.sparse_weight * sparse_s
            scored.append((combined, fact))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [f for _, f in scored[query.offset : query.offset + query.top_k]]

    async def delete(self, user_id: str, memory_id: str) -> bool:
        """Permanently remove a fact from the archive.

        Args:
            user_id: Must match the owning user of the record.
            memory_id: Unique identifier of the fact to delete.

        Returns:
            True if the fact was found and deleted; False otherwise.
        """
        await self._ensure_collection()

        res = await self._client.retrieve(
            collection_name=self._collection_name,
            ids=[memory_id],
            with_payload=True,
        )
        if not res:
            return False

        payload = res[0].payload or {}
        if payload.get("user_id") != user_id:
            logger.warning(
                "delete: user mismatch memory_id=%s owner=%s caller=%s",
                memory_id,
                _hash_str(str(payload.get("user_id"))),
                _hash_str(user_id),
            )
            return False

        await self._client.delete(
            collection_name=self._collection_name,
            points_selector=PointIdsList(points=[memory_id]),
        )
        logger.info(
            "delete: removed memory_id=%s user=%s", memory_id, _hash_str(user_id)
        )
        return True

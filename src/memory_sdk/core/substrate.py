"""
Camp 2 — Active Substrate Engine.

SubstrateEngine wraps a BaseStateStore to provide the mutable, sectioned
Markdown state layer of the Two-Brain memory system.  All persistence is
delegated to the injected store; this layer adds:

  - Input validation: empty/whitespace user_id raises ValueError before any
    store call — the engine acts as a firewall against malformed upstream input.
  - Exception translation: vendor-specific errors are caught and re-raised as
    MemoryStorageError so callers never handle Qdrant or asyncpg exceptions
    directly, keeping the public contract stable across backend swaps.
  - Structured logging at INFO (success) and ERROR (failure) levels.
"""

from __future__ import annotations

import logging
from typing import Optional

from memory_sdk.errors import MemoryStorageError
from memory_sdk.schemas import SubstrateSection
from memory_sdk.storage.base import BaseStateStore

logger = logging.getLogger(__name__)


def _hash_str(val: str | None) -> str:
    if not val:
        return ""
    import hashlib

    return hashlib.sha256(val.encode("utf-8")).hexdigest()[:12]


def _require_user_id(user_id: str) -> None:
    """Raise ValueError if user_id is empty or whitespace-only."""
    if not user_id or not user_id.strip():
        raise ValueError("user_id cannot be empty or whitespace")


class SubstrateEngine:
    """Business-logic wrapper around BaseStateStore for Substrate state.

    The engine owns no state — all persistence is delegated to the injected
    ``store``.  Callers must pass a concrete ``BaseStateStore`` implementation
    at construction time; the engine never imports a specific driver.

    Args:
        store: Any concrete implementation of ``BaseStateStore``.
    """

    def __init__(self, store: BaseStateStore) -> None:
        self._store = store

    async def get_sections(
        self,
        user_id: str,
        section_names: Optional[list[str]] = None,
    ) -> list[SubstrateSection]:
        """Retrieve one or more sections from the user's Substrate.

        Sections that do not yet exist are silently omitted — not an error.

        Args:
            user_id: Owning user whose Substrate to read.  Must be non-empty.
            section_names: If provided, return only sections in this list.
                Pass ``None`` or ``[]`` to return all sections.

        Returns:
            List of ``SubstrateSection`` objects for the requested headers.

        Raises:
            ValueError: If ``user_id`` is empty or whitespace.
            MemoryStorageError: If the storage backend raises any exception.
        """
        _require_user_id(user_id)
        try:
            sections = await self._store.get_sections(user_id, section_names)
        except Exception as e:
            logger.error("get_sections FAILED user=<redacted>", exc_info=True)
            raise MemoryStorageError(
                "Failed to retrieve substrate sections due to a storage error"
            ) from e
        logger.debug(
            "get_sections user=%s requested=%s returned=%d",
            _hash_str(user_id),
            [_hash_str(n) for n in section_names] if section_names else None,
            len(sections),
        )
        logger.info("get_sections request completed returned=%d", len(sections))
        return sections

    async def update_section(
        self,
        user_id: str,
        section_name: str,
        content: str,
    ) -> None:
        """Overwrite a Substrate section with new content.

        Performs a deterministic state replacement — the previous value is
        discarded entirely.  Creates the section if it does not yet exist.

        Used by the consolidation worker when a conflict is detected
        (e.g. "PostgreSQL" → "Supabase").

        Args:
            user_id: Owning user whose Substrate to modify.  Must be non-empty.
            section_name: Target section header (without ``##``).
            content: New content to store verbatim.

        Raises:
            ValueError: If ``user_id`` is empty or whitespace.
            MemoryStorageError: If the storage backend raises any exception.
        """
        _require_user_id(user_id)
        try:
            await self._store.update_section(user_id, section_name, content)
        except Exception as e:
            logger.error(
                "update_section FAILED user=<redacted> section=%s",
                _hash_str(section_name),
                exc_info=True,
            )
            raise MemoryStorageError(
                "Failed to update substrate section due to a storage error"
            ) from e
        logger.debug(
            "update_section user=%s section=%s chars=%d",
            _hash_str(user_id),
            _hash_str(section_name),
            len(content),
        )
        logger.info("update_section request completed chars=%d", len(content))

    async def append_to_section(
        self,
        user_id: str,
        section_name: str,
        content: str,
    ) -> None:
        """Append content to a Substrate section.

        Existing content is preserved; new content is concatenated after a
        newline separator.  Creates the section if it does not yet exist.

        Args:
            user_id: Owning user whose Substrate to modify.  Must be non-empty.
            section_name: Target section header (without ``##``).
            content: Text to append.

        Raises:
            ValueError: If ``user_id`` is empty or whitespace.
            MemoryStorageError: If the storage backend raises any exception.
        """
        _require_user_id(user_id)
        try:
            await self._store.append_to_section(user_id, section_name, content)
        except Exception as e:
            logger.error(
                "append_to_section FAILED user=<redacted> section=%s",
                _hash_str(section_name),
                exc_info=True,
            )
            raise MemoryStorageError(
                "Failed to append to substrate section due to a storage error"
            ) from e
        logger.debug(
            "append_to_section user=%s section=%s chars=%d",
            _hash_str(user_id),
            _hash_str(section_name),
            len(content),
        )
        logger.info("append_to_section request completed chars=%d", len(content))

"""
Local JSON-backed implementation of BaseStateStore.

Stores each user's Substrate state in a dedicated JSON file under a shared
directory:  {directory}/{user_id}.json

Per-user asyncio.Lock objects serialise writes within a single process.
True async file I/O via aiofiles prevents the event loop from blocking on
disk operations.

Multi-process safety note: asyncio.Lock only protects within one process.
For multi-worker deployments (Gunicorn, multiple Uvicorn workers), use the
PostgreSQL backend instead.  Per-user files minimise the blast radius —
distinct users never contend on the same file.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from pathlib import Path
from typing import Optional

import aiofiles

from memory_sdk.schemas import SubstrateSection
from memory_sdk.storage.base import BaseStateStore

logger = logging.getLogger(__name__)


def _hash_str(val: str | None) -> str:
    if not val:
        return ""
    import hashlib

    return hashlib.sha256(val.encode("utf-8")).hexdigest()[:12]


class LocalJsonStore(BaseStateStore):
    """File-backed implementation of BaseStateStore for local and test use.

    Each user's state lives in its own ``{user_id}.json`` file inside
    ``directory``.  A per-user ``asyncio.Lock`` serialises concurrent
    coroutines for the same user without blocking coroutines for different
    users.

    Args:
        directory: Directory that will hold per-user JSON files.
            Created on initialisation if it does not exist.
    """

    def __init__(self, directory: str = ".memory_state") -> None:
        self._directory = Path(directory)
        self._directory.mkdir(parents=True, exist_ok=True)
        self._locks: dict[str, asyncio.Lock] = {}

    # ── Private helpers ───────────────────────────────────────────────────────

    def _get_user_lock(self, user_id: str) -> asyncio.Lock:
        # dict.setdefault is atomic under the GIL; safe in asyncio context.
        return self._locks.setdefault(user_id, asyncio.Lock())

    def _get_file_path(self, user_id: str) -> Path:
        safe_id = hashlib.sha256(user_id.encode("utf-8")).hexdigest()
        return self._directory / f"{safe_id}.json"

    async def _load(self, user_id: str) -> dict[str, str]:
        path = self._get_file_path(user_id)
        if not path.exists():
            return {}
        async with aiofiles.open(path, mode="r", encoding="utf-8") as fh:
            content = await fh.read()
        return json.loads(content)  # type: ignore[return-value]

    async def _save(self, user_id: str, data: dict[str, str]) -> None:
        target_path = self._get_file_path(user_id)
        temp_path = target_path.with_suffix(".tmp")
        async with aiofiles.open(temp_path, mode="w", encoding="utf-8") as fh:
            await fh.write(json.dumps(data, indent=2))
            await fh.flush()
            import os

            os.fsync(fh._file.fileno())
        import os

        os.replace(str(temp_path), str(target_path))
        try:
            dir_fd = os.open(str(self._directory), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError as exc:
            logger.debug("fsync parent directory failed: %s", exc)

    # ── BaseStateStore interface ───────────────────────────────────────────────

    async def get_sections(
        self,
        user_id: str,
        section_names: Optional[list[str]] = None,
    ) -> list[SubstrateSection]:
        """Retrieve substrate sections for a user.

        Args:
            user_id: Owning user whose Substrate to read.
            section_names: If provided, return only those sections; missing
                sections are silently omitted.  If None or empty, return all.

        Returns:
            List of SubstrateSection objects.
        """
        async with self._get_user_lock(user_id):
            data = await self._load(user_id)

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
        """Overwrite a substrate section, creating it if absent.

        Args:
            user_id: Owning user.
            section_name: Target section header (without ``##``).
            content: New content to store verbatim.
        """
        async with self._get_user_lock(user_id):
            data = await self._load(user_id)
            data[section_name] = content
            await self._save(user_id, data)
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
        """Append content to a substrate section, creating it if absent.

        Existing content is preserved; new content is appended after a
        newline separator.

        Args:
            user_id: Owning user.
            section_name: Target section header (without ``##``).
            content: Text to append.
        """
        async with self._get_user_lock(user_id):
            data = await self._load(user_id)
            if section_name in data:
                data[section_name] = data[section_name] + "\n" + content
            else:
                data[section_name] = content
            await self._save(user_id, data)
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
        """Remove a section from the user's substrate.

        Args:
            user_id: Owning user.
            section_name: Section header to remove (without ``##``).

        Returns:
            True if the section existed and was removed; False otherwise.
        """
        async with self._get_user_lock(user_id):
            data = await self._load(user_id)
            if section_name not in data:
                return False
            del data[section_name]
            await self._save(user_id, data)
        logger.info(
            "delete_section user=%s section=%s",
            _hash_str(user_id),
            _hash_str(section_name),
        )
        return True

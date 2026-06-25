"""
Domain exceptions for the Memory SDK.

All storage backends must translate vendor-specific errors into these
SDK-level exceptions so callers never handle Qdrant, asyncpg, or aiofiles
exceptions directly.  This keeps the public contract stable when backends
are swapped.

Exception hierarchy:
    MemorySDKError          — base for all SDK errors
    └── MemoryStorageError  — storage backend operation failed
"""

from __future__ import annotations


class MemorySDKError(Exception):
    """Base exception for all Memory SDK domain errors."""


class MemoryStorageError(MemorySDKError):
    """Raised when a storage backend operation fails.

    The original vendor exception is always chained via ``raise ... from e``
    so debugging context is preserved while the public API stays backend-agnostic.
    """

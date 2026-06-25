# Two-Brain Autonomous Agent Memory SDK

A Python SDK implementing a dual-storage architecture for autonomous AI agent memory. It provides a robust, two-brained approach to context management by combining an immutable vector ledger for high-fidelity histories with a mutable state tracker for active context management.

## Architecture

The SDK implements a "Two-Brain" memory system:

### 1. Deep Archive (Camp 1)
An immutable vector ledger storing exact, high-fidelity interaction histories. 
- **Backends:** PostgreSQL + pgvector (Primary) or Qdrant (Fallback)
- **Features:** 
  - Semantic deduplication (skips insertion if similarity > 0.95)
  - Hybrid search combining dense semantic search with sparse BM25/full-text search
  - Returns exact detailed chunks, never summaries.

### 2. Active Substrate (Camp 2)
A mutable, sectioned Markdown state. Keys are Markdown section headers; values are detailed text blocks.
- **Backends:** PostgreSQL JSONB (Primary) or local JSON file (Fallback)
- **Features:** Supports targeted retrieval, full overwrites, and append operations.

### 3. Consolidation Worker
An asynchronous background engine that processes interactions to extract facts and resolve context.
- **Pipeline:**
  1. **Coreference Resolution:** Rewrites pronouns to explicit entities.
  2. **Conflict Detection:** Read-before-write against the Substrate to detect contradictions.
  3. **Extraction:** Preserves exact technical phrasing, variable names, tracebacks, and code blocks for the Deep Archive.

## Installation

This project requires Python >= 3.11.

```bash
uv pip install -e .
```

If you are a developer setting up the environment, run:
```bash
uv sync --dev
```

## Configuration

Configuration is managed via environment variables (see `.env.example`).

| Environment Variable | Description | Options |
| --- | --- | --- |
| `RUN_MODE` | Operating mode | `local` (per-call `user_id` scoping; falls back to `default_local_user` for blank IDs), `server` (strict `user_id` validation and filtering) |
| `VECTOR_DB_TYPE` | Vector database backend | `pgvector`, `qdrant` |
| `STATE_DB_TYPE` | State database backend | `postgresql`, `local_json` |
| `HYBRID_SEARCH_ENABLED` | Enable hybrid search | `true`, `false` |

> [!WARNING]
> Only specific combinations of state (substrate) and vector (archive) backends are supported: either both must use the PostgreSQL/pgvector backend, or they must use the local_json and qdrant backend combination respectively.

## Usage Overview

The single public interface for the SDK is `MemoryClient`.

```python
from memory_sdk.client import MemoryClient
from memory_sdk.schemas import MemoryPayload, ChatMessage

# The SDK does not manage authentication; you must provide the user_id.
client = MemoryClient()

# Example async operations (conceptual)
# messages = [
#     ChatMessage(role="user", content="I prefer PostgreSQL over MySQL."),
#     ChatMessage(role="assistant", content="Got it, noted your preference.")
# ]
# payload = MemoryPayload(user_id="user123", session_id="ses123", messages=messages)
# await client.ingest(payload=payload)
# results = await client.search(user_id="user123", query="...")
# state = await client.get_state(user_id="user123")
```

## Integrations

The SDK provides wrappers for seamless integration with agent frameworks:
- **OpenAI function-calling tool names** (registered on the model): `Search_Personal_History`, `Delete_Memory`
- **`MemoryAgentToolkit` convenience methods** (bound helpers): `search_history(...)`, `delete_memory(...)`

## Development

- **Run tests:** `uv run pytest`
- **Lint:** `uv run ruff check .`
- **Format:** `uv run ruff format .`

All core consolidation is strictly asynchronous to prevent blocking the core loop. The SDK enforces strict dependency injection so core logic is never coupled to a specific database driver.

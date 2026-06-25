"""
Phase 4 — ConsolidationWorker tests.

All LLM API calls are mocked via unittest.mock.AsyncMock / patch so no
network access or real credentials are required.

Test coverage:
  - EXTRACTION_SYSTEM_PROMPT constant quality (anti-summarization mandate)
  - Worker construction via dependency injection
  - HOT_CONSOLIDATION_THRESHOLD boundary semantics
  - consolidate_hot: skips pipeline when score <= threshold, runs when above
  - consolidate: always runs full pipeline (session-end trigger)
  - Pipeline step 1 — coreference resolution (first LLM call, correct prompt)
  - Pipeline step 2 — Read-Before-Write: substrate.get_sections always called
  - Pipeline step 2 — conflict detected → substrate.update_section called
  - Pipeline step 2 — no conflict → substrate.update_section NOT called
  - Pipeline step 2 — empty substrate skips the conflict-detection LLM call
  - Pipeline step 2 — multiple conflicts trigger multiple updates
  - Pipeline step 3 — EXTRACTION_SYSTEM_PROMPT used for extraction LLM call
  - Pipeline step 3 — extracted facts passed to archive.ingest
  - Pipeline step 3 — empty facts list skips archive.ingest
  - Pipeline step 3 — facts carry correct user_id and session_id
  - Error handling — archive failure does not corrupt substrate state
  - Error handling — invalid LLM JSON on conflict step handled gracefully
  - Error handling — invalid LLM JSON on extraction step returns empty list
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock

import pytest

from memory_sdk.core.worker import (
    COREFERENCE_SYSTEM_PROMPT,
    EXTRACTION_SYSTEM_PROMPT,
    ConsolidationWorker,
    _strip_markdown_json,
)
from memory_sdk.schemas import (
    ChatMessage,
    ExtractedFact,
    MemoryPayload,
    SubstrateSection,
)


# ── Response builders ─────────────────────────────────────────────────────────


def _coref_resp(
    resolved: str = "John changed the backend stack from Flask to FastAPI",
) -> str:
    return resolved


def _conflict_resp(conflicts: list[dict[str, Any]] | None = None) -> str:
    return json.dumps({"conflicts": conflicts or []})


def _extract_resp(facts: list[dict[str, Any]] | None = None) -> str:
    if facts is None:
        facts = [
            {
                "fact_text": "John migrated the backend from Flask to FastAPI on 2024-01-15",
                "importance_score": 0.9,
            }
        ]
    return json.dumps({"facts": facts})


# ── Payload factory ───────────────────────────────────────────────────────────


def _make_payload(
    user_id: str = "user1",
    session_id: str = "sess1",
    messages: list[ChatMessage] | None = None,
) -> MemoryPayload:
    if messages is None:
        messages = [
            ChatMessage(role="user", content="He changed the stack"),
            ChatMessage(role="assistant", content="Got it, the migration is complete."),
        ]
    return MemoryPayload(user_id=user_id, session_id=session_id, messages=messages)


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def mock_substrate() -> AsyncMock:
    substrate = AsyncMock()
    substrate.get_sections.return_value = []
    substrate.update_section.return_value = None
    substrate.append_to_section.return_value = None
    return substrate


@pytest.fixture
def mock_archive() -> AsyncMock:
    archive = AsyncMock()

    async def mock_ingest(user_id, facts):
        return [f.memory_id for f in facts]

    archive.ingest.side_effect = mock_ingest
    return archive


# ── EXTRACTION_SYSTEM_PROMPT quality tests ────────────────────────────────────


def test_extraction_system_prompt_is_defined() -> None:
    """EXTRACTION_SYSTEM_PROMPT must exist and contain substantial text."""
    assert isinstance(EXTRACTION_SYSTEM_PROMPT, str)
    assert len(EXTRACTION_SYSTEM_PROMPT) > 100


def test_extraction_system_prompt_forbids_summarization() -> None:
    """Prompt must explicitly forbid high-level summaries."""
    lower = EXTRACTION_SYSTEM_PROMPT.lower()
    has_negation = any(
        kw in lower for kw in ("never", "do not", "must not", "never generate")
    )
    has_summarize = "summar" in lower
    assert has_negation, (
        "Prompt must contain a prohibition keyword (never / do not / must not)"
    )
    assert has_summarize, (
        "Prompt must mention 'summar*' (summarize/summary/summarization)"
    )


def test_extraction_system_prompt_mandates_exact_phrasing() -> None:
    """Prompt must mandate preservation of exact / precise technical phrasing."""
    lower = EXTRACTION_SYSTEM_PROMPT.lower()
    assert "exact" in lower or "precise" in lower, (
        "Prompt must use 'exact' or 'precise' to mandate fidelity"
    )


def test_extraction_system_prompt_mentions_code_blocks() -> None:
    """Prompt must explicitly require code block preservation."""
    lower = EXTRACTION_SYSTEM_PROMPT.lower()
    assert "code" in lower, "Prompt must mention code blocks"


def test_extraction_system_prompt_mentions_technical_phrasing() -> None:
    """Prompt must mention technical details (variable names, tracebacks, etc.)."""
    lower = EXTRACTION_SYSTEM_PROMPT.lower()
    has_technical = any(
        kw in lower
        for kw in ("variable", "traceback", "technical", "function", "error")
    )
    assert has_technical


# ── Construction & constants ──────────────────────────────────────────────────


def test_worker_accepts_substrate_archive_llm_fn(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """Worker is constructed purely via dependency injection."""
    llm = AsyncMock()
    worker = ConsolidationWorker(
        substrate=mock_substrate,
        archive=mock_archive,
        llm_fn=llm,
    )
    assert worker._substrate is mock_substrate
    assert worker._archive is mock_archive


def test_worker_hot_consolidation_threshold_is_0_85() -> None:
    """HOT_CONSOLIDATION_THRESHOLD must equal 0.85 exactly."""
    assert ConsolidationWorker.HOT_CONSOLIDATION_THRESHOLD == 0.85


# ── _is_hot boundary semantics ────────────────────────────────────────────────


def test_is_hot_above_threshold(
    mock_substrate: AsyncMock, mock_archive: AsyncMock
) -> None:
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=AsyncMock()
    )
    assert worker._is_hot(0.86) is True
    assert worker._is_hot(1.0) is True


def test_is_hot_at_threshold_is_false(
    mock_substrate: AsyncMock, mock_archive: AsyncMock
) -> None:
    """Exactly 0.85 must NOT be treated as hot (strictly greater-than)."""
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=AsyncMock()
    )
    assert worker._is_hot(0.85) is False


def test_is_hot_below_threshold(
    mock_substrate: AsyncMock, mock_archive: AsyncMock
) -> None:
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=AsyncMock()
    )
    assert worker._is_hot(0.0) is False
    assert worker._is_hot(0.5) is False


# ── consolidate_hot: trigger logic ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_consolidate_hot_runs_pipeline_when_above_threshold(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """importance_score > 0.85 triggers the full pipeline immediately."""
    llm = AsyncMock(
        side_effect=[
            _coref_resp(),
            _extract_resp(),
        ]
    )
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    facts = await worker.consolidate_hot(_make_payload(), importance_score=0.9)

    assert facts is not None
    assert len(facts) > 0
    assert llm.called
    mock_archive.ingest.assert_called_once()


@pytest.mark.asyncio
async def test_consolidate_hot_returns_none_when_at_threshold(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """importance_score == 0.85 must NOT trigger hot consolidation."""
    llm = AsyncMock()
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    result = await worker.consolidate_hot(_make_payload(), importance_score=0.85)

    assert result is None
    llm.assert_not_called()
    mock_archive.ingest.assert_not_called()


@pytest.mark.asyncio
async def test_consolidate_hot_returns_none_when_below_threshold(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """importance_score < 0.85 must NOT trigger hot consolidation."""
    llm = AsyncMock()
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    result = await worker.consolidate_hot(_make_payload(), importance_score=0.5)

    assert result is None
    llm.assert_not_called()


# ── consolidate: full pipeline (session-end trigger) ─────────────────────────


@pytest.mark.asyncio
async def test_consolidate_always_runs_pipeline(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """consolidate() runs the pipeline regardless of importance score."""
    llm = AsyncMock(
        side_effect=[
            _coref_resp(),
            _extract_resp(),
        ]
    )
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    facts = await worker.consolidate(_make_payload())

    assert facts is not None
    assert llm.called


# ── Pipeline step 1 — coreference resolution ─────────────────────────────────


@pytest.mark.asyncio
async def test_coreference_resolution_is_first_llm_call(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """First LLM call must use COREFERENCE_SYSTEM_PROMPT."""
    system_prompts: list[str] = []

    async def tracking_llm(system: str, user: str) -> str:
        system_prompts.append(system)
        if len(system_prompts) == 1:
            return _coref_resp()
        return _extract_resp()

    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=tracking_llm
    )
    await worker.consolidate(_make_payload())

    assert len(system_prompts) >= 1
    assert system_prompts[0] == COREFERENCE_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_coreference_resolved_text_passed_to_extraction(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """The resolved text (LLM coreference output) is used as input to extraction."""
    resolved = "Alice updated the authentication module to use JWT tokens"
    user_messages: list[str] = []

    async def tracking_llm(system: str, user: str) -> str:
        user_messages.append(user)
        if len(user_messages) == 1:
            return resolved  # coreference step
        return _extract_resp()  # extraction step

    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=tracking_llm
    )
    await worker.consolidate(_make_payload())

    # The resolved text must appear as the user message for the extraction call
    assert any(resolved in msg for msg in user_messages[1:])


# ── Pipeline step 2 — Read-Before-Write ──────────────────────────────────────


@pytest.mark.asyncio
async def test_pipeline_calls_get_sections_for_rbw(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """substrate.get_sections is always called during conflict detection."""
    llm = AsyncMock(side_effect=[_coref_resp(), _extract_resp()])
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    await worker.consolidate(_make_payload())

    mock_substrate.get_sections.assert_called_once_with("user1")


@pytest.mark.asyncio
async def test_pipeline_get_sections_uses_payload_user_id(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """get_sections is called with the exact user_id from the payload."""
    llm = AsyncMock(side_effect=[_coref_resp(), _extract_resp()])
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    await worker.consolidate(_make_payload(user_id="alice"))

    mock_substrate.get_sections.assert_called_once_with("alice")


# ── Pipeline step 2 — conflict detection ─────────────────────────────────────


@pytest.mark.asyncio
async def test_empty_substrate_skips_conflict_llm_call(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """When substrate is empty, the conflict-detection LLM call is skipped (only 2 total)."""
    mock_substrate.get_sections.return_value = []
    llm = AsyncMock(side_effect=[_coref_resp(), _extract_resp()])
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    await worker.consolidate(_make_payload())

    assert llm.call_count == 2


@pytest.mark.asyncio
async def test_conflict_detected_triggers_update_section(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """When the LLM reports a conflict, substrate.update_section is called."""
    mock_substrate.get_sections.return_value = [
        SubstrateSection(section_name="DB", content="PostgreSQL")
    ]
    llm = AsyncMock(
        side_effect=[
            _coref_resp(),
            _conflict_resp([{"section_name": "DB", "new_content": "Supabase"}]),
            _extract_resp(),
        ]
    )
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    await worker.consolidate(_make_payload())

    mock_substrate.update_section.assert_called_once_with("user1", "DB", "Supabase")


@pytest.mark.asyncio
async def test_no_conflict_skips_update_section(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """When no conflicts are reported, substrate.update_section is NOT called."""
    mock_substrate.get_sections.return_value = [
        SubstrateSection(section_name="DB", content="PostgreSQL")
    ]
    llm = AsyncMock(
        side_effect=[
            _coref_resp(),
            _conflict_resp([]),  # empty conflicts
            _extract_resp(),
        ]
    )
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    await worker.consolidate(_make_payload())

    mock_substrate.update_section.assert_not_called()


@pytest.mark.asyncio
async def test_multiple_conflicts_trigger_multiple_updates(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """Each detected conflict emits a separate substrate.update_section call."""
    mock_substrate.get_sections.return_value = [
        SubstrateSection(section_name="DB", content="PostgreSQL"),
        SubstrateSection(section_name="Framework", content="Flask"),
    ]
    llm = AsyncMock(
        side_effect=[
            _coref_resp(),
            _conflict_resp(
                [
                    {"section_name": "DB", "new_content": "Supabase"},
                    {"section_name": "Framework", "new_content": "FastAPI"},
                ]
            ),
            _extract_resp(),
        ]
    )
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    await worker.consolidate(_make_payload())

    assert mock_substrate.update_section.call_count == 2
    mock_substrate.update_section.assert_any_call("user1", "DB", "Supabase")
    mock_substrate.update_section.assert_any_call("user1", "Framework", "FastAPI")


# ── Pipeline step 3 — extraction ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_extraction_uses_extraction_system_prompt(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """The extraction LLM call must use EXTRACTION_SYSTEM_PROMPT."""
    system_prompts: list[str] = []

    async def tracking_llm(system: str, user: str) -> str:
        system_prompts.append(system)
        if len(system_prompts) == 1:
            return _coref_resp()
        return _extract_resp()

    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=tracking_llm
    )
    await worker.consolidate(_make_payload())

    assert EXTRACTION_SYSTEM_PROMPT in system_prompts
    assert system_prompts[-1] == EXTRACTION_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_extracted_facts_passed_to_archive_ingest(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """All extracted facts are passed to archive.ingest in one call."""
    llm = AsyncMock(
        side_effect=[
            _coref_resp(),
            _extract_resp(
                [{"fact_text": "John used FastAPI", "importance_score": 0.9}]
            ),
        ]
    )
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    await worker.consolidate(_make_payload())

    mock_archive.ingest.assert_called_once()
    call_user_id, call_facts = mock_archive.ingest.call_args[0]
    assert call_user_id == "user1"
    assert len(call_facts) == 1
    assert call_facts[0].fact_text == "John used FastAPI"


@pytest.mark.asyncio
async def test_multiple_facts_all_ingested(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """Multiple extracted facts are all ingested in a single archive.ingest call."""
    llm = AsyncMock(
        side_effect=[
            _coref_resp(),
            _extract_resp(
                [
                    {"fact_text": "Fact A about Python", "importance_score": 0.8},
                    {"fact_text": "Fact B about FastAPI", "importance_score": 0.9},
                ]
            ),
        ]
    )
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    facts = await worker.consolidate(_make_payload())

    assert len(facts) == 2
    _, call_facts = mock_archive.ingest.call_args[0]
    assert len(call_facts) == 2


@pytest.mark.asyncio
async def test_empty_extraction_skips_archive_ingest(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """When the LLM returns no facts, archive.ingest is NOT called."""
    llm = AsyncMock(
        side_effect=[
            _coref_resp(),
            _extract_resp([]),
        ]
    )
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    facts = await worker.consolidate(_make_payload())

    assert facts == []
    mock_archive.ingest.assert_not_called()


@pytest.mark.asyncio
async def test_extracted_facts_carry_correct_user_and_session_id(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """Extracted ExtractedFact objects must carry user_id and session_id from the payload."""
    llm = AsyncMock(
        side_effect=[
            _coref_resp(),
            _extract_resp(
                [{"fact_text": "A precise technical detail", "importance_score": 0.7}]
            ),
        ]
    )
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    facts = await worker.consolidate(_make_payload(user_id="bob", session_id="sess-42"))

    assert len(facts) == 1
    assert facts[0].user_id == "bob"
    assert facts[0].session_id == "sess-42"


@pytest.mark.asyncio
async def test_extracted_facts_returned_to_caller(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """consolidate() returns the list of ExtractedFact objects produced by the pipeline."""
    llm = AsyncMock(
        side_effect=[
            _coref_resp(),
            _extract_resp(
                [
                    {
                        "fact_text": "System migrated to Kubernetes",
                        "importance_score": 0.95,
                    }
                ]
            ),
        ]
    )
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    facts = await worker.consolidate(_make_payload())

    assert isinstance(facts, list)
    assert len(facts) == 1
    assert isinstance(facts[0], ExtractedFact)
    assert facts[0].fact_text == "System migrated to Kubernetes"
    assert facts[0].importance_score == 0.95


@pytest.mark.asyncio
async def test_consolidate_returns_only_inserted_facts(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """consolidate() filters out facts that were not acknowledged by archive.ingest."""
    raw_facts = [
        {"fact_text": "Fact A", "importance_score": 0.8},
        {"fact_text": "Fact B", "importance_score": 0.9},
    ]

    async def ingest_first_only(user_id: str, facts: list[ExtractedFact]) -> list[str]:
        return [facts[0].memory_id]

    mock_archive.ingest.side_effect = ingest_first_only
    llm = AsyncMock(side_effect=[_coref_resp(), _extract_resp(raw_facts)])
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    facts = await worker.consolidate(_make_payload())

    assert len(facts) == 1
    assert facts[0].fact_text == "Fact A"


# ── Error-handling ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_archive_failure_does_not_corrupt_substrate(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """Substrate updates (step 2) commit before archive ingest (step 3).
    An archive failure must not roll back or prevent the substrate write.
    """
    mock_substrate.get_sections.return_value = [
        SubstrateSection(section_name="DB", content="PostgreSQL")
    ]
    mock_archive.ingest.side_effect = RuntimeError("Archive unavailable")

    llm = AsyncMock(
        side_effect=[
            _coref_resp(),
            _conflict_resp([{"section_name": "DB", "new_content": "Supabase"}]),
            _extract_resp(),
        ]
    )
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    with pytest.raises(RuntimeError, match="Archive unavailable"):
        await worker.consolidate(_make_payload())

    # Substrate write MUST have committed before the archive call raised
    mock_substrate.update_section.assert_called_once_with("user1", "DB", "Supabase")


@pytest.mark.asyncio
async def test_conflict_step_invalid_json_handled_gracefully(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """Invalid JSON from the conflict-detection LLM is absorbed; extraction still runs."""
    mock_substrate.get_sections.return_value = [
        SubstrateSection(section_name="DB", content="PostgreSQL")
    ]
    llm = AsyncMock(
        side_effect=[
            _coref_resp(),
            "this is not valid json <<<",  # conflict step returns garbage
            _extract_resp(),
        ]
    )
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    # Should not raise — bad conflict JSON is absorbed
    await worker.consolidate(_make_payload())

    # No substrate update from a broken response
    mock_substrate.update_section.assert_not_called()
    # Extraction still ran
    mock_archive.ingest.assert_called_once()


@pytest.mark.asyncio
async def test_extraction_step_invalid_json_returns_empty_list(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """Invalid JSON from the extraction LLM returns an empty fact list — no ingest."""
    llm = AsyncMock(
        side_effect=[
            _coref_resp(),
            "not json at all",  # extraction step returns garbage
        ]
    )
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    facts = await worker.consolidate(_make_payload())

    assert facts == []
    mock_archive.ingest.assert_not_called()


# ── _strip_markdown_json unit tests ──────────────────────────────────────────


def test_strip_markdown_json_plain_json_unchanged() -> None:
    """Raw JSON with no fences is returned as-is."""
    raw = '{"facts": []}'
    assert _strip_markdown_json(raw) == raw


def test_strip_markdown_json_removes_json_fence() -> None:
    """```json ... ``` fences are stripped, leaving only the inner JSON."""
    raw = '```json\n{"facts": []}\n```'
    assert _strip_markdown_json(raw) == '{"facts": []}'


def test_strip_markdown_json_removes_plain_fence() -> None:
    """Bare ``` ... ``` fences (no language tag) are also stripped."""
    raw = '```\n{"conflicts": []}\n```'
    assert _strip_markdown_json(raw) == '{"conflicts": []}'


def test_strip_markdown_json_trims_surrounding_whitespace() -> None:
    """Leading/trailing whitespace around the JSON is removed."""
    raw = '  \n  {"key": "value"}  \n  '
    assert _strip_markdown_json(raw) == '{"key": "value"}'


def test_strip_markdown_json_multiline_object() -> None:
    """Multi-line JSON inside fences is correctly extracted."""
    raw = '```json\n{\n  "facts": [\n    {"fact_text": "X", "importance_score": 0.9}\n  ]\n}\n```'
    result = _strip_markdown_json(raw)
    parsed = json.loads(result)
    assert parsed["facts"][0]["fact_text"] == "X"


# ── End-to-end: LLM wraps JSON in Markdown fences ────────────────────────────


@pytest.mark.asyncio
async def test_extraction_survives_markdown_fenced_json(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """Pipeline succeeds even when the extraction LLM wraps its JSON in ```json fences."""
    fenced_extraction = (
        "```json\n"
        + _extract_resp([{"fact_text": "Fenced fact", "importance_score": 0.8}])
        + "\n```"
    )
    llm = AsyncMock(side_effect=[_coref_resp(), fenced_extraction])
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    facts = await worker.consolidate(_make_payload())

    assert len(facts) == 1
    assert facts[0].fact_text == "Fenced fact"
    mock_archive.ingest.assert_called_once()


@pytest.mark.asyncio
async def test_conflict_detection_survives_markdown_fenced_json(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """Conflict detection succeeds even when the LLM wraps its JSON in ```json fences."""
    mock_substrate.get_sections.return_value = [
        SubstrateSection(section_name="DB", content="PostgreSQL")
    ]
    fenced_conflict = (
        "```json\n"
        + _conflict_resp([{"section_name": "DB", "new_content": "Supabase"}])
        + "\n```"
    )
    llm = AsyncMock(
        side_effect=[
            _coref_resp(),
            fenced_conflict,
            _extract_resp(),
        ]
    )
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    await worker.consolidate(_make_payload())

    mock_substrate.update_section.assert_called_once_with("user1", "DB", "Supabase")


@pytest.mark.asyncio
async def test_extraction_survives_plain_fenced_json(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """Pipeline handles bare ``` fences (no language tag) from the extraction LLM."""
    fenced = "```\n" + _extract_resp() + "\n```"
    llm = AsyncMock(side_effect=[_coref_resp(), fenced])
    worker = ConsolidationWorker(
        substrate=mock_substrate, archive=mock_archive, llm_fn=llm
    )

    facts = await worker.consolidate(_make_payload())

    assert len(facts) == 1
    mock_archive.ingest.assert_called_once()


@pytest.mark.asyncio
async def test_consolidate_handles_non_finite_importance_score(
    mock_substrate: AsyncMock,
    mock_archive: AsyncMock,
) -> None:
    """ConsolidationWorker falls back to 0.5 when importance_score is NaN or Infinity."""
    for non_finite in ["NaN", "Infinity", "-Infinity"]:
        raw_facts = [
            {
                "fact_text": f"Fact with score {non_finite}",
                "importance_score": float(non_finite),
            }
        ]

        # Mock archive to return the memory ID of whatever fact was passed in
        async def mock_ingest(user_id: str, facts: list[ExtractedFact]) -> list[str]:
            return [f.memory_id for f in facts]

        mock_archive.ingest.side_effect = mock_ingest

        llm = AsyncMock(side_effect=[_coref_resp(), _extract_resp(raw_facts)])
        worker = ConsolidationWorker(
            substrate=mock_substrate, archive=mock_archive, llm_fn=llm
        )

        facts = await worker.consolidate(_make_payload())

        assert len(facts) == 1
        assert facts[0].importance_score == 0.5

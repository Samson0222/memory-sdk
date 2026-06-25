"""
Async Consolidation Worker — the reconciliation engine of the Two-Brain system.

Pipeline (always in this order):
  1. Coreference Resolution  — rewrite pronouns to explicit entity references.
  2. Conflict Detection      — read-before-write against the Active Substrate;
                               emit update_section for each contradiction found.
  3. Detailed Extraction     — extract high-fidelity facts and ingest to Archive.

Two trigger modes:
  - Session-end  : ``consolidate(payload)``           — always runs the pipeline.
  - Hot          : ``consolidate_hot(payload, score)`` — runs only when
                    score > HOT_CONSOLIDATION_THRESHOLD (0.85).

All LLM calls are async and routed through a single injectable ``llm_fn``
callable so no real API credentials are required in tests.

Critical constraint: substrate writes (step 2) commit *before* archive ingest
(step 3).  An archive failure therefore cannot corrupt substrate state.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Awaitable, Callable
from typing import Any

from memory_sdk.core.archive import ArchiveEngine
from memory_sdk.core.substrate import SubstrateEngine
from memory_sdk.schemas import (
    ChatMessage,
    ExtractedFact,
    MemoryPayload,
    SubstrateSection,
)

logger = logging.getLogger(__name__)


def _hash_str(val: str | None) -> str:
    if not val:
        return ""
    import hashlib

    return hashlib.sha256(val.encode("utf-8")).hexdigest()[:12]


# ── System prompts ─────────────────────────────────────────────────────────────

COREFERENCE_SYSTEM_PROMPT: str = """You are a coreference resolution engine.
Your sole task is to rewrite the provided conversation transcript so that every
pronoun and ambiguous reference is replaced with the explicit named entity it
refers to.

Rules:
- Replace all pronouns (he, she, it, they, his, her, its, their, this, that)
  with the actual named entity.
- Replace vague references ("the stack", "the system", "the service", "it")
  with their specific names drawn from context.
- Preserve the original meaning and technical details exactly.
- Output only the rewritten transcript — no commentary, no preamble.

Example:
  Input:  "He changed it from Flask to FastAPI"
  Output: "John Doe changed the backend web framework from Flask to FastAPI"
"""

CONFLICT_DETECTION_SYSTEM_PROMPT: str = """You are a conflict detection engine for an AI memory system.
You are given the current knowledge state (the Substrate) and newly resolved information from a conversation.

Your task: identify factual contradictions where the new information explicitly
contradicts a stored substrate fact.  A contradiction exists when a new
statement directly overwrites or refutes a substrate value (e.g., database
changed from PostgreSQL to Supabase).

Output a JSON object with exactly this structure.
Do NOT wrap the JSON in Markdown fences (no ```json ... ```).
Output raw JSON only — no commentary, no preamble:
{
  "conflicts": [
    {
      "section_name": "<exact section_name from the substrate>",
      "new_content": "<updated content that should replace the old value>"
    }
  ]
}

If there are no contradictions, output: {"conflicts": []}
"""

EXTRACTION_SYSTEM_PROMPT: str = """You are a high-fidelity memory extractor for an autonomous AI agent memory system.

CRITICAL RULES — YOU MUST FOLLOW THESE WITHOUT EXCEPTION:

1. NEVER summarize. Never generate high-level abstractions or overviews.
   Never produce condensed paraphrases of what happened.
2. You MUST preserve the exact technical phrasing: variable names, function
   names, class names, module paths, argument values, and flag names.
3. You MUST preserve all code blocks verbatim, wrapped in Markdown fenced
   code blocks with the appropriate language tag (e.g. ```python ... ```).
4. You MUST preserve stack traces, tracebacks, and error messages exactly as
   written — never paraphrase them.
5. Extract precise, atomic facts.  Each fact must capture one distinct,
   self-contained piece of information and be understandable without context.
6. Assign an importance_score (0.0-1.0) reflecting technical significance:
     0.85-1.0 : Critical decisions, architecture changes, unresolved errors
     0.50-0.85: Implementation details, configuration changes, API decisions
     0.00-0.50: Routine exchanges, minor clarifications

Output a JSON object with exactly this structure.
Do NOT wrap the JSON in Markdown fences (no ```json ... ```).
Output raw JSON only — no preamble, no commentary:
{
  "facts": [
    {
      "fact_text": "<exact, detailed fact with preserved technical phrasing>",
      "importance_score": <float 0.0-1.0>
    }
  ]
}

If no extractable facts are present, output: {"facts": []}
"""


# ── Helpers ────────────────────────────────────────────────────────────────────

_MARKDOWN_JSON_RE = re.compile(r"^```(?:json)?\s*([\s\S]*?)\s*```$", re.IGNORECASE)


def _strip_markdown_json(raw: str) -> str:
    """Extract the JSON payload from an LLM response, stripping Markdown fences.

    LLMs frequently wrap JSON in ```json ... ``` blocks despite instructions not
    to.  This function extracts the inner content when fences are present, or
    returns the raw string unchanged so ``json.loads`` can attempt to parse it
    directly (and surface a clear error if the response is genuinely malformed).
    """
    raw_stripped = raw.strip()
    match = _MARKDOWN_JSON_RE.match(raw_stripped)
    if match:
        return match.group(1).strip()
    return raw_stripped


def _format_transcript(messages: list[ChatMessage]) -> str:
    """Render a list of ChatMessage objects as a plain transcript string."""
    return "\n".join(f"{m.role.upper()}: {m.content}" for m in messages)


def _format_sections(sections: list[SubstrateSection]) -> str:
    """Render substrate sections as a Markdown-like string for LLM consumption."""
    if not sections:
        return "(empty)"
    return "\n\n".join(f"## {s.section_name}\n{s.content}" for s in sections)


# ── Worker ─────────────────────────────────────────────────────────────────────


class ConsolidationWorker:
    """Async reconciliation pipeline for the Two-Brain memory system.

    All LLM calls are routed through the injected ``llm_fn`` so the worker
    has zero coupling to any specific LLM provider.

    Args:
        substrate: Injected ``SubstrateEngine`` for reading/writing the
            Active Substrate (Camp 2).
        archive: Injected ``ArchiveEngine`` for persisting extracted facts
            to the Deep Archive (Camp 1).
        llm_fn: Async callable ``(system_prompt: str, user_message: str)
            -> response_text: str``.  All three pipeline LLM calls share
            this single injection point to keep mocking straightforward.
    """

    HOT_CONSOLIDATION_THRESHOLD: float = 0.85

    def __init__(
        self,
        substrate: SubstrateEngine,
        archive: ArchiveEngine,
        llm_fn: Callable[[str, str], Awaitable[str]],
    ) -> None:
        self._substrate = substrate
        self._archive = archive
        self._llm_fn = llm_fn

    # ── Public trigger API ─────────────────────────────────────────────────────

    def _is_hot(self, importance_score: float) -> bool:
        """Return True iff importance_score strictly exceeds the hot threshold."""
        return importance_score > self.HOT_CONSOLIDATION_THRESHOLD

    async def consolidate(self, payload: MemoryPayload) -> list[ExtractedFact]:
        """Session-end trigger: always runs the full consolidation pipeline.

        Args:
            payload: Raw conversation payload to consolidate.

        Returns:
            List of ``ExtractedFact`` objects ingested into the archive.
        """
        logger.debug(
            "consolidate: start user=%s session=%s",
            _hash_str(payload.user_id),
            _hash_str(payload.session_id),
        )
        logger.info("consolidate: request started for redacted user")
        return await self._run_pipeline(payload)

    async def consolidate_hot(
        self,
        payload: MemoryPayload,
        importance_score: float,
    ) -> list[ExtractedFact] | None:
        """Hot trigger: runs the pipeline immediately only when score > threshold.

        Args:
            payload: Raw conversation payload to consolidate.
            importance_score: Pre-assessed salience of this payload.
                Must be strictly greater than ``HOT_CONSOLIDATION_THRESHOLD``
                to trigger processing.

        Returns:
            List of ``ExtractedFact`` objects if the pipeline ran;
            ``None`` if the score did not exceed the threshold.
        """
        if not self._is_hot(importance_score):
            logger.debug(
                "consolidate_hot: skipped score=%.3f threshold=%.3f user=%s",
                importance_score,
                self.HOT_CONSOLIDATION_THRESHOLD,
                _hash_str(payload.user_id),
            )
            logger.info(
                "consolidate_hot: skipped score=%.3f threshold=%.3f",
                importance_score,
                self.HOT_CONSOLIDATION_THRESHOLD,
            )
            return None

        logger.debug(
            "consolidate_hot: TRIGGERED score=%.3f user=%s session=%s",
            importance_score,
            _hash_str(payload.user_id),
            _hash_str(payload.session_id),
        )
        logger.info("consolidate_hot: TRIGGERED score=%.3f", importance_score)
        return await self._run_pipeline(payload)

    # ── Internal pipeline ──────────────────────────────────────────────────────

    async def _run_pipeline(self, payload: MemoryPayload) -> list[ExtractedFact]:
        """Execute the three-step consolidation pipeline.

        Order: coreference resolution → conflict detection → extraction → ingest.
        Substrate writes (step 2) always commit before archive ingest (step 3)
        so an archive failure cannot corrupt substrate state.
        """
        transcript = _format_transcript(payload.messages)

        # ── Step 1: Coreference Resolution ────────────────────────────────────
        resolved = await self._resolve_coreferences(transcript)
        logger.debug(
            "_run_pipeline: coreference done user=%s", _hash_str(payload.user_id)
        )
        logger.info("_run_pipeline: coreference done")

        # ── Step 2: Conflict Detection (Read-Before-Write) ────────────────────
        await self._detect_and_resolve_conflicts(payload.user_id, resolved)
        logger.debug(
            "_run_pipeline: conflict detection done user=%s", _hash_str(payload.user_id)
        )
        logger.info("_run_pipeline: conflict detection done")

        # ── Step 3: Extraction → Archive Ingest ───────────────────────────────
        facts = await self._extract_facts(payload.user_id, payload.session_id, resolved)
        logger.debug(
            "_run_pipeline: extracted %d facts user=%s",
            len(facts),
            _hash_str(payload.user_id),
        )
        logger.info("_run_pipeline: extracted %d facts", len(facts))

        if facts:
            inserted_ids = set(await self._archive.ingest(payload.user_id, facts))
            return [f for f in facts if f.memory_id in inserted_ids]

        return []

    # ── Step implementations ───────────────────────────────────────────────────

    async def _resolve_coreferences(self, text: str) -> str:
        """Call LLM to rewrite pronouns and ambiguous references as explicit entities."""
        response = await self._llm_fn(COREFERENCE_SYSTEM_PROMPT, text)
        return response.strip()

    async def _detect_and_resolve_conflicts(
        self, user_id: str, resolved_text: str
    ) -> None:
        """Read substrate state, detect contradictions, update sections as needed.

        Skips the LLM call entirely when the substrate has no sections yet,
        avoiding a pointless API round-trip.
        """
        sections = await self._substrate.get_sections(user_id)

        if not sections:
            logger.info("_detect_and_resolve_conflicts: substrate empty, skipping")
            return

        known_sections = {s.section_name for s in sections}
        sections_text = _format_sections(sections)
        user_content = (
            f"Current substrate state:\n{sections_text}\n\n"
            f"New information:\n{resolved_text}"
        )
        raw = await self._llm_fn(CONFLICT_DETECTION_SYSTEM_PROMPT, user_content)

        try:
            data: dict[str, Any] = json.loads(_strip_markdown_json(raw))
            if not isinstance(data, dict):
                raise ValueError("Payload is not a dictionary")
            conflicts_raw = data.get("conflicts", [])
            if not isinstance(conflicts_raw, list):
                raise ValueError("'conflicts' is not a list")
            conflicts: list[dict[str, Any]] = [
                c for c in conflicts_raw if isinstance(c, dict)
            ]
        except (json.JSONDecodeError, ValueError) as e:
            logger.error(
                "_detect_and_resolve_conflicts: LLM returned invalid JSON (%s), skipping",
                e,
            )
            return

        for conflict in conflicts:
            section_name_raw = conflict.get("section_name")
            new_content_raw = conflict.get("new_content")
            if not isinstance(section_name_raw, str) or not isinstance(
                new_content_raw, str
            ):
                continue
            section_name = section_name_raw.strip()
            new_content = new_content_raw.strip()
            if not section_name or not new_content:
                continue
            if section_name not in known_sections:
                logger.warning(
                    "_detect_and_resolve_conflicts: LLM returned unknown section=%s",
                    _hash_str(section_name),
                )
                continue
            logger.debug(
                "_detect_and_resolve_conflicts: conflict resolved section=%s user=%s",
                _hash_str(section_name),
                _hash_str(user_id),
            )
            await self._substrate.update_section(user_id, section_name, new_content)

    async def _extract_facts(
        self,
        user_id: str,
        session_id: str,
        resolved_text: str,
    ) -> list[ExtractedFact]:
        """Call LLM to extract high-fidelity facts from the resolved transcript.

        Parses the JSON response and constructs ``ExtractedFact`` objects,
        propagating ``user_id`` and ``session_id`` from the originating payload.
        Returns an empty list if the LLM response is unparseable.
        """
        raw = await self._llm_fn(EXTRACTION_SYSTEM_PROMPT, resolved_text)

        try:
            data: dict[str, Any] = json.loads(_strip_markdown_json(raw))
            if not isinstance(data, dict):
                raise ValueError("Payload is not a dictionary")
            raw_facts_list = data.get("facts", [])
            if not isinstance(raw_facts_list, list):
                raise ValueError("'facts' is not a list")
            raw_facts: list[dict[str, Any]] = [
                f for f in raw_facts_list if isinstance(f, dict)
            ]
        except (json.JSONDecodeError, ValueError) as e:
            logger.error("_extract_facts: LLM returned invalid JSON (%s)", e)
            return []

        facts: list[ExtractedFact] = []
        for item in raw_facts:
            raw_fact_text = item.get("fact_text")
            if not isinstance(raw_fact_text, str):
                continue
            fact_text: str = raw_fact_text.strip()
            if not fact_text:
                continue
            try:
                importance_score: float = float(item.get("importance_score", 0.5))
                if not math.isfinite(importance_score):
                    importance_score = 0.5
            except (TypeError, ValueError):
                importance_score = 0.5
            facts.append(
                ExtractedFact(
                    user_id=user_id,
                    session_id=session_id,
                    fact_text=fact_text,
                    importance_score=max(0.0, min(1.0, importance_score)),
                )
            )

        return facts

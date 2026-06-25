"""Tests for memory_sdk.schemas — Pydantic model validation."""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from memory_sdk.schemas import (
    ChatMessage,
    ExtractedFact,
    MemoryPayload,
    SearchQuery,
    SubstrateSection,
)


class TestChatMessage:
    def test_user_role_valid(self) -> None:
        msg = ChatMessage(role="user", content="hello")
        assert msg.role == "user"

    def test_assistant_role_valid(self) -> None:
        msg = ChatMessage(role="assistant", content="hi there")
        assert msg.role == "assistant"

    def test_system_role_valid(self) -> None:
        msg = ChatMessage(role="system", content="You are helpful.")
        assert msg.role == "system"

    def test_invalid_role_raises(self) -> None:
        with pytest.raises(ValidationError):
            ChatMessage(role="human", content="hey")  # type: ignore[arg-type]

    def test_missing_content_raises(self) -> None:
        with pytest.raises(ValidationError):
            ChatMessage(role="user")  # type: ignore[call-arg]

    def test_missing_role_raises(self) -> None:
        with pytest.raises(ValidationError):
            ChatMessage(content="hello")  # type: ignore[call-arg]


class TestMemoryPayload:
    def test_valid_creation_with_dict(self) -> None:
        payload = MemoryPayload(
            user_id="user-123",
            messages=[{"role": "user", "content": "hello"}],
        )
        assert payload.user_id == "user-123"
        assert len(payload.messages) == 1
        assert isinstance(payload.messages[0], ChatMessage)

    def test_valid_creation_with_chat_message(self) -> None:
        msg = ChatMessage(role="assistant", content="Sure!")
        payload = MemoryPayload(user_id="u", messages=[msg])
        assert payload.messages[0].role == "assistant"

    def test_session_id_auto_generated(self) -> None:
        p1 = MemoryPayload(user_id="u", messages=[])
        p2 = MemoryPayload(user_id="u", messages=[])
        assert p1.session_id != p2.session_id

    def test_session_id_can_be_set_explicitly(self) -> None:
        payload = MemoryPayload(user_id="u", messages=[], session_id="my-session")
        assert payload.session_id == "my-session"

    def test_timestamp_is_timezone_aware(self) -> None:
        payload = MemoryPayload(user_id="u", messages=[])
        assert payload.timestamp.tzinfo is not None

    def test_timestamp_is_utc(self) -> None:
        payload = MemoryPayload(user_id="u", messages=[])
        assert payload.timestamp.utcoffset().total_seconds() == 0  # type: ignore[union-attr]

    def test_timestamp_naive_raises(self) -> None:
        from datetime import datetime

        naive = datetime.now()
        with pytest.raises(ValidationError):
            MemoryPayload(user_id="u", messages=[], timestamp=naive)

    def test_timestamp_non_utc_normalized(self) -> None:
        from datetime import datetime, timezone, timedelta

        tz_tokyo = timezone(timedelta(hours=9))
        dt = datetime(2026, 6, 25, 9, 0, 0, tzinfo=tz_tokyo)
        payload = MemoryPayload(user_id="u", messages=[], timestamp=dt)
        assert payload.timestamp.tzinfo == timezone.utc
        assert payload.timestamp.hour == 0

    def test_invalid_message_role_raises(self) -> None:
        with pytest.raises(ValidationError):
            MemoryPayload(
                user_id="u",
                messages=[{"role": "human", "content": "hi"}],
            )

    def test_missing_user_id_raises(self) -> None:
        with pytest.raises(ValidationError):
            MemoryPayload(messages=[])  # type: ignore[call-arg]

    def test_missing_messages_raises(self) -> None:
        with pytest.raises(ValidationError):
            MemoryPayload(user_id="u")  # type: ignore[call-arg]


class TestExtractedFact:
    def _valid_fact(self, **overrides) -> dict:
        base = {
            "user_id": "user-abc",
            "session_id": "sess-xyz",
            "fact_text": "The backend was migrated from Flask to FastAPI.",
            "importance_score": 0.9,
        }
        return {**base, **overrides}

    def test_valid_creation(self) -> None:
        fact = ExtractedFact(**self._valid_fact())
        assert fact.fact_text == "The backend was migrated from Flask to FastAPI."
        assert fact.importance_score == 0.9

    def test_memory_id_auto_generated(self) -> None:
        f1 = ExtractedFact(**self._valid_fact())
        f2 = ExtractedFact(**self._valid_fact())
        assert f1.memory_id != f2.memory_id

    def test_timestamp_is_timezone_aware(self) -> None:
        fact = ExtractedFact(**self._valid_fact())
        assert fact.timestamp.tzinfo is not None

    def test_timestamp_is_utc(self) -> None:
        fact = ExtractedFact(**self._valid_fact())
        assert fact.timestamp.utcoffset().total_seconds() == 0  # type: ignore[union-attr]

    def test_timestamp_naive_raises(self) -> None:
        from datetime import datetime

        naive = datetime.now()
        with pytest.raises(ValidationError):
            ExtractedFact(**self._valid_fact(timestamp=naive))

    def test_timestamp_non_utc_normalized(self) -> None:
        from datetime import datetime, timezone, timedelta

        tz_tokyo = timezone(timedelta(hours=9))
        dt = datetime(2026, 6, 25, 9, 0, 0, tzinfo=tz_tokyo)
        fact = ExtractedFact(**self._valid_fact(timestamp=dt))
        assert fact.timestamp.tzinfo == timezone.utc
        assert fact.timestamp.hour == 0

    def test_importance_score_below_zero_raises(self) -> None:
        with pytest.raises(ValidationError):
            ExtractedFact(**self._valid_fact(importance_score=-0.01))

    def test_importance_score_above_one_raises(self) -> None:
        with pytest.raises(ValidationError):
            ExtractedFact(**self._valid_fact(importance_score=1.01))

    def test_importance_score_boundary_zero_is_valid(self) -> None:
        fact = ExtractedFact(**self._valid_fact(importance_score=0.0))
        assert fact.importance_score == 0.0

    def test_importance_score_boundary_one_is_valid(self) -> None:
        fact = ExtractedFact(**self._valid_fact(importance_score=1.0))
        assert fact.importance_score == 1.0

    def test_hot_consolidation_threshold_score_is_valid(self) -> None:
        fact = ExtractedFact(**self._valid_fact(importance_score=0.85))
        assert fact.importance_score == 0.85

    def test_missing_fact_text_raises(self) -> None:
        data = self._valid_fact()
        del data["fact_text"]
        with pytest.raises(ValidationError):
            ExtractedFact(**data)

    def test_missing_user_id_raises(self) -> None:
        data = self._valid_fact()
        del data["user_id"]
        with pytest.raises(ValidationError):
            ExtractedFact(**data)


class TestSubstrateSection:
    def test_valid_creation(self) -> None:
        section = SubstrateSection(
            section_name="Active Stack",
            content="Using FastAPI + PostgreSQL",
        )
        assert section.section_name == "Active Stack"
        assert section.content == "Using FastAPI + PostgreSQL"

    def test_missing_section_name_raises(self) -> None:
        with pytest.raises(ValidationError):
            SubstrateSection(content="some content")  # type: ignore[call-arg]

    def test_missing_content_raises(self) -> None:
        with pytest.raises(ValidationError):
            SubstrateSection(section_name="Header")  # type: ignore[call-arg]

    def test_empty_content_is_valid(self) -> None:
        section = SubstrateSection(section_name="Empty Section", content="")
        assert section.content == ""


class TestSearchQuery:
    def test_defaults(self) -> None:
        q = SearchQuery(query="What database are we using?")
        assert q.dense_weight == 0.7
        assert q.sparse_weight == 0.3
        assert q.top_k == 10
        assert q.offset == 0
        assert q.user_id is None
        assert q.before is None
        assert q.after is None

    def test_custom_weights_summing_to_one(self) -> None:
        q = SearchQuery(query="test", dense_weight=0.5, sparse_weight=0.5)
        assert q.dense_weight == 0.5
        assert q.sparse_weight == 0.5

    def test_weights_not_summing_to_one_raises(self) -> None:
        with pytest.raises(ValidationError, match=r"sum to 1\.0"):
            SearchQuery(query="test", dense_weight=0.6, sparse_weight=0.6)

    def test_weights_float_epsilon_accepted(self) -> None:
        # 0.1 + 0.9 has a tiny float representation error; validator must accept it
        q = SearchQuery(query="test", dense_weight=0.1, sparse_weight=0.9)
        assert q.dense_weight == 0.1

    def test_weight_below_zero_raises(self) -> None:
        with pytest.raises(ValidationError):
            SearchQuery(query="test", dense_weight=-0.1)

    def test_weight_above_one_raises(self) -> None:
        with pytest.raises(ValidationError):
            SearchQuery(query="test", sparse_weight=1.1)

    def test_top_k_must_be_positive(self) -> None:
        with pytest.raises(ValidationError):
            SearchQuery(query="test", top_k=0)

    def test_offset_cannot_be_negative(self) -> None:
        with pytest.raises(ValidationError):
            SearchQuery(query="test", offset=-1)

    def test_temporal_filters(self) -> None:
        now = datetime.now(timezone.utc)
        q = SearchQuery(query="test", after=now, before=now)
        assert q.after == now
        assert q.before == now

    def test_dates_naive_raises(self) -> None:
        from datetime import datetime

        naive = datetime.now()
        with pytest.raises(ValidationError):
            SearchQuery(query="test", before=naive)
        with pytest.raises(ValidationError):
            SearchQuery(query="test", after=naive)

    def test_dates_non_utc_normalized(self) -> None:
        from datetime import datetime, timezone, timedelta

        tz_tokyo = timezone(timedelta(hours=9))
        dt = datetime(2026, 6, 25, 9, 0, 0, tzinfo=tz_tokyo)
        q = SearchQuery(query="test", before=dt, after=dt)
        assert q.before.tzinfo == timezone.utc
        assert q.before.hour == 0
        assert q.after.tzinfo == timezone.utc
        assert q.after.hour == 0

    def test_user_id_filter(self) -> None:
        q = SearchQuery(query="test", user_id="user-999")
        assert q.user_id == "user-999"

    def test_pagination(self) -> None:
        q = SearchQuery(query="test", top_k=25, offset=50)
        assert q.top_k == 25
        assert q.offset == 50

    def test_missing_query_raises(self) -> None:
        with pytest.raises(ValidationError):
            SearchQuery()  # type: ignore[call-arg]

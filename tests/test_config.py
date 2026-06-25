"""Tests for memory_sdk.config — MemoryConfig loading and validation."""

import pytest
from pydantic import ValidationError

from memory_sdk.config import MemoryConfig, get_settings


def fresh_config(**env_overrides) -> MemoryConfig:
    """Instantiate a MemoryConfig isolated from any .env file and environment.

    Clears all MemoryConfig field names from ``os.environ`` before construction,
    then uses keyword arguments to inject field values directly, ensuring
    tests are fully hermetic even when env vars are set on the host.
    """
    import os
    from unittest.mock import patch

    env_keys = list(MemoryConfig.model_fields.keys())
    clean_env = {k: v for k, v in os.environ.items() if k not in env_keys}
    with patch.dict(os.environ, clean_env, clear=True):
        return MemoryConfig(_env_file=None, **env_overrides)


class TestMemoryConfigDefaults:
    def test_run_mode_default(self) -> None:
        assert fresh_config().RUN_MODE == "local"

    def test_vector_db_type_default(self) -> None:
        assert fresh_config().VECTOR_DB_TYPE == "pgvector"

    def test_state_db_type_default(self) -> None:
        assert fresh_config().STATE_DB_TYPE == "postgresql"

    def test_hybrid_search_enabled_default(self) -> None:
        assert fresh_config().HYBRID_SEARCH_ENABLED is True

    def test_embedding_provider_default(self) -> None:
        assert fresh_config().EMBEDDING_PROVIDER == "openai"

    def test_embedding_dimension_default(self) -> None:
        assert fresh_config().EMBEDDING_DIMENSION == 1536

    def test_dedup_threshold_default(self) -> None:
        assert fresh_config().DEDUP_SIMILARITY_THRESHOLD == 0.95

    def test_hot_consolidation_threshold_default(self) -> None:
        assert fresh_config().HOT_CONSOLIDATION_THRESHOLD == 0.85

    def test_local_json_dir_default(self) -> None:
        assert fresh_config().LOCAL_JSON_DIR == ".memory_state"

    def test_qdrant_collection_default(self) -> None:
        assert fresh_config().QDRANT_COLLECTION == "memory_archive"


class TestMemoryConfigEnvOverrides:
    def test_run_mode_server_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("RUN_MODE", "server")
        config = MemoryConfig(_env_file=None)
        assert config.RUN_MODE == "server"

    def test_vector_db_type_qdrant_override(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("VECTOR_DB_TYPE", "qdrant")
        monkeypatch.setenv("STATE_DB_TYPE", "local_json")
        config = MemoryConfig(_env_file=None)
        assert config.VECTOR_DB_TYPE == "qdrant"

    def test_state_db_type_local_json_override(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("VECTOR_DB_TYPE", "qdrant")
        monkeypatch.setenv("STATE_DB_TYPE", "local_json")
        config = MemoryConfig(_env_file=None)
        assert config.STATE_DB_TYPE == "local_json"

    def test_hybrid_search_disabled_override(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HYBRID_SEARCH_ENABLED", "false")
        config = MemoryConfig(_env_file=None)
        assert config.HYBRID_SEARCH_ENABLED is False

    def test_dedup_threshold_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DEDUP_SIMILARITY_THRESHOLD", "0.80")
        config = MemoryConfig(_env_file=None)
        assert config.DEDUP_SIMILARITY_THRESHOLD == 0.80

    def test_embedding_dimension_override(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EMBEDDING_DIMENSION", "3072")
        config = MemoryConfig(_env_file=None)
        assert config.EMBEDDING_DIMENSION == 3072

    def test_postgres_dsn_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        dsn = "postgresql+asyncpg://admin:secret@db.example.com:5432/prod"
        monkeypatch.setenv("POSTGRES_DSN", dsn)
        config = MemoryConfig(_env_file=None)
        assert config.POSTGRES_DSN == dsn


class TestMemoryConfigValidation:
    def test_invalid_run_mode_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("RUN_MODE", "cloud")
        with pytest.raises(ValidationError):
            MemoryConfig(_env_file=None)

    def test_invalid_vector_db_type_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("VECTOR_DB_TYPE", "pinecone")
        with pytest.raises(ValidationError):
            MemoryConfig(_env_file=None)

    def test_invalid_state_db_type_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("STATE_DB_TYPE", "redis")
        with pytest.raises(ValidationError):
            MemoryConfig(_env_file=None)

    def test_dedup_threshold_above_one_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DEDUP_SIMILARITY_THRESHOLD", "1.5")
        with pytest.raises(ValidationError):
            MemoryConfig(_env_file=None)

    def test_dedup_threshold_below_zero_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DEDUP_SIMILARITY_THRESHOLD", "-0.1")
        with pytest.raises(ValidationError):
            MemoryConfig(_env_file=None)


class TestGetSettings:
    def setup_method(self) -> None:
        get_settings.cache_clear()

    def teardown_method(self) -> None:
        get_settings.cache_clear()

    def test_returns_memory_config_instance(self) -> None:
        config = get_settings()
        assert isinstance(config, MemoryConfig)

    def test_returns_same_instance_on_repeated_calls(self) -> None:
        c1 = get_settings()
        c2 = get_settings()
        assert c1 is c2

    def test_cache_clear_allows_fresh_read(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LOCAL_JSON_DIR", ".custom_state")
        get_settings.cache_clear()
        config = get_settings()
        assert config.LOCAL_JSON_DIR == ".custom_state"

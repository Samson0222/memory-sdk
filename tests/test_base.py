"""Tests for memory_sdk.storage.base — ABC enforcement."""

from typing import Optional

import pytest

from memory_sdk.schemas import ExtractedFact, SearchQuery, SubstrateSection
from memory_sdk.storage.base import BaseStateStore, BaseVectorStore


class TestBaseVectorStoreABC:
    def test_cannot_instantiate_directly(self) -> None:
        with pytest.raises(TypeError):
            BaseVectorStore()  # type: ignore[abstract]

    def test_partial_implementation_raises(self) -> None:
        class PartialStore(BaseVectorStore):
            async def ingest(
                self, user_id: str, facts: list[ExtractedFact]
            ) -> list[str]:
                return []

            # hybrid_search and delete are not implemented

        with pytest.raises(TypeError):
            PartialStore()  # type: ignore[abstract]

    def test_missing_single_method_raises(self) -> None:
        class AlmostCompleteStore(BaseVectorStore):
            async def ingest(
                self, user_id: str, facts: list[ExtractedFact]
            ) -> list[str]:
                return []

            async def hybrid_search(self, query: SearchQuery) -> list[ExtractedFact]:
                return []

            # delete is missing

        with pytest.raises(TypeError):
            AlmostCompleteStore()  # type: ignore[abstract]

    def test_full_implementation_can_be_instantiated(self) -> None:
        class ConcreteStore(BaseVectorStore):
            async def ingest(
                self, user_id: str, facts: list[ExtractedFact]
            ) -> list[str]:
                return []

            async def hybrid_search(self, query: SearchQuery) -> list[ExtractedFact]:
                return []

            async def delete(self, user_id: str, memory_id: str) -> bool:
                return True

        store = ConcreteStore()
        assert isinstance(store, BaseVectorStore)

    def test_concrete_store_is_instance_of_abc(self) -> None:
        class ConcreteStore(BaseVectorStore):
            async def ingest(
                self, user_id: str, facts: list[ExtractedFact]
            ) -> list[str]:
                return []

            async def hybrid_search(self, query: SearchQuery) -> list[ExtractedFact]:
                return []

            async def delete(self, user_id: str, memory_id: str) -> bool:
                return False

        store = ConcreteStore()
        assert isinstance(store, BaseVectorStore)


class TestBaseStateStoreABC:
    def test_cannot_instantiate_directly(self) -> None:
        with pytest.raises(TypeError):
            BaseStateStore()  # type: ignore[abstract]

    def test_partial_implementation_raises(self) -> None:
        class PartialStore(BaseStateStore):
            async def get_sections(
                self,
                user_id: str,
                section_names: Optional[list[str]] = None,
            ) -> list[SubstrateSection]:
                return []

            # update_section, append_to_section, delete_section are missing

        with pytest.raises(TypeError):
            PartialStore()  # type: ignore[abstract]

    def test_missing_single_method_raises(self) -> None:
        class AlmostCompleteStore(BaseStateStore):
            async def get_sections(
                self,
                user_id: str,
                section_names: Optional[list[str]] = None,
            ) -> list[SubstrateSection]:
                return []

            async def update_section(
                self, user_id: str, section_name: str, content: str
            ) -> None:
                pass

            async def append_to_section(
                self, user_id: str, section_name: str, content: str
            ) -> None:
                pass

            # delete_section is missing

        with pytest.raises(TypeError):
            AlmostCompleteStore()  # type: ignore[abstract]

    def test_full_implementation_can_be_instantiated(self) -> None:
        class ConcreteStore(BaseStateStore):
            async def get_sections(
                self,
                user_id: str,
                section_names: Optional[list[str]] = None,
            ) -> list[SubstrateSection]:
                return []

            async def update_section(
                self, user_id: str, section_name: str, content: str
            ) -> None:
                pass

            async def append_to_section(
                self, user_id: str, section_name: str, content: str
            ) -> None:
                pass

            async def delete_section(self, user_id: str, section_name: str) -> bool:
                return False

        store = ConcreteStore()
        assert isinstance(store, BaseStateStore)

    def test_concrete_store_is_instance_of_abc(self) -> None:
        class ConcreteStore(BaseStateStore):
            async def get_sections(
                self,
                user_id: str,
                section_names: Optional[list[str]] = None,
            ) -> list[SubstrateSection]:
                return []

            async def update_section(
                self, user_id: str, section_name: str, content: str
            ) -> None:
                pass

            async def append_to_section(
                self, user_id: str, section_name: str, content: str
            ) -> None:
                pass

            async def delete_section(self, user_id: str, section_name: str) -> bool:
                return True

        store = ConcreteStore()
        assert isinstance(store, BaseStateStore)

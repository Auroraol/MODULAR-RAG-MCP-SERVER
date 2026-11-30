"""MilvusStore 的单元测试（不连 Milvus，只测表达式编译与注册）。"""

from __future__ import annotations

import pytest

from src.libs.vector_store.milvus_store import MilvusStore
from src.libs.vector_store.vector_store_factory import VectorStoreFactory


def test_provider_registered() -> None:
    assert "milvus" in VectorStoreFactory.list_providers()


def test_physical_name_sanitized() -> None:
    assert MilvusStore._physical_name("knowledge-hub") == "knowledge_hub"
    assert MilvusStore._physical_name("2024.docs") == "c_2024_docs"


def test_scalar_filter() -> None:
    expr = MilvusStore._build_filter_expr({"doc_type": "pdf", "page_num": 1})
    assert expr == 'metadata["doc_type"] == "pdf" and metadata["page_num"] == 1'


def test_bool_filter() -> None:
    assert MilvusStore._build_filter_expr({"draft": False}) == 'metadata["draft"] == false'


def test_list_filter_uses_json_contains_any() -> None:
    expr = MilvusStore._build_filter_expr({"tags": ["api", "sdk"]})
    assert expr == 'JSON_CONTAINS_ANY(metadata["tags"], ["api", "sdk"])'


def test_in_and_ne_operators() -> None:
    expr = MilvusStore._build_filter_expr(
        {"doc_type": {"$in": ["pdf", "md"]}, "status": {"$ne": "draft"}}
    )
    assert expr == (
        '(metadata["doc_type"] == "pdf" or metadata["doc_type"] == "md")'
        ' and metadata["status"] != "draft"'
    )


def test_string_literal_escaped() -> None:
    expr = MilvusStore._build_filter_expr({"title": 'a "quoted" \\ value'})
    assert expr == 'metadata["title"] == "a \\"quoted\\" \\\\ value"'


def test_unsupported_operator_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported filter operator"):
        MilvusStore._build_filter_expr({"page_num": {"$gt": 1}})


def test_invalid_key_raises() -> None:
    with pytest.raises(ValueError, match="Invalid metadata key"):
        MilvusStore._build_filter_expr({'a"] == 1 or metadata["b': "x"})

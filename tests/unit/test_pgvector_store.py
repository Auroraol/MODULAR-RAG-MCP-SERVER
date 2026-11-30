"""PgVectorStore 的单元测试（不连数据库，只测 SQL 编译与注册）。"""

from __future__ import annotations

import pytest

from src.libs.vector_store.pgvector_store import PgVectorStore
from src.libs.vector_store.vector_store_factory import VectorStoreFactory


def test_provider_registered() -> None:
    assert "pgvector" in VectorStoreFactory.list_providers()


def test_vector_literal() -> None:
    assert PgVectorStore._vector_literal([1, 0.5, -2]) == "[1.0,0.5,-2.0]"


def test_scalar_filter() -> None:
    clauses, params = PgVectorStore._build_filters({"doc_type": "pdf"})
    assert clauses == ["(metadata->>%s) = %s"]
    assert params == ["doc_type", "pdf"]


def test_bool_and_int_filter() -> None:
    clauses, params = PgVectorStore._build_filters({"draft": True, "page_num": 1})
    assert clauses == ["(metadata->>%s) = %s", "(metadata->>%s) = %s"]
    assert params == ["draft", "true", "page_num", "1"]


def test_list_filter_uses_jsonb_membership() -> None:
    clauses, params = PgVectorStore._build_filters({"tags": ["api", "sdk"]})
    assert clauses == ["(metadata->%s) ?| %s"]
    assert params == ["tags", ["api", "sdk"]]


def test_in_and_ne_operators() -> None:
    clauses, params = PgVectorStore._build_filters(
        {"doc_type": {"$in": ["pdf", "md"]}, "status": {"$ne": "draft"}}
    )
    assert clauses == ["(metadata->>%s) = ANY(%s)", "(metadata->>%s) <> %s"]
    assert params == ["doc_type", ["pdf", "md"], "status", "draft"]


def test_unsupported_operator_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported filter operator"):
        PgVectorStore._build_filters({"page_num": {"$gt": 1}})

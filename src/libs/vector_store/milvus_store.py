"""MilvusStore：基于 Milvus 的 VectorStore 实现。

与 ChromaStore 保持同一套接口约定：
- ``upsert`` 幂等（按主键 id）
- ``query`` 返回 ``{id, score, text, metadata}``，score ∈ [0, 1]
- ``get_by_ids`` 供 SparseRetriever 用 BM25 命中的 chunk_id 回查正文

一个逻辑 collection 对应一个物理 Milvus collection，元数据存 JSON 字段，
过滤条件编译成 Milvus 表达式（``metadata["doc_type"] == "pdf"``）。

依赖（可选）：
    pip install "pymilvus>=2.4"

配置（config/settings.yaml）::

    vector_store:
      provider: "milvus"
      connection_string: "http://localhost:19530"   # 或 Zilliz Cloud 地址
      # token: "username:password"
      collection_name: "knowledge_hub"
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from src.libs.vector_store.base_vector_store import BaseVectorStore

logger = logging.getLogger(__name__)

_NAME_PATTERN = re.compile(r"[^A-Za-z0-9_]")


class MilvusStore(BaseVectorStore):
    """Milvus 后端（COSINE 相似度，JSON 元数据）。"""

    def __init__(self, settings: Any, **kwargs: Any) -> None:
        try:
            from pymilvus import DataType, MilvusClient
        except ImportError as e:  # pragma: no cover - 取决于环境是否安装
            raise ImportError(
                "MilvusStore requires pymilvus. Install it with: pip install \"pymilvus>=2.4\""
            ) from e

        self._DataType = DataType
        config = settings.vector_store
        uri = getattr(config, "connection_string", None)
        if not uri:
            raise ValueError(
                "vector_store.connection_string is required when provider='milvus'"
            )

        self.collection_name = kwargs.get("collection_name") or config.collection_name
        self._collection = self._physical_name(self.collection_name)
        self.dimensions = settings.embedding.dimensions
        token = getattr(config, "token", None) or None
        self._client = MilvusClient(uri=uri, token=token)
        self._ensure_collection()

    # ------------------------------------------------------------------ #
    # DDL
    # ------------------------------------------------------------------ #

    @staticmethod
    def _physical_name(name: str) -> str:
        """Milvus 只接受 [A-Za-z_][A-Za-z0-9_]*，把非法字符换成下划线。"""
        safe = _NAME_PATTERN.sub("_", name)
        return safe if safe[:1].isalpha() or safe[:1] == "_" else f"c_{safe}"

    def _ensure_collection(self) -> None:
        if self._client.has_collection(self._collection):
            return

        dtype = self._DataType
        schema = self._client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", dtype.VARCHAR, is_primary=True, max_length=512)
        schema.add_field("embedding", dtype.FLOAT_VECTOR, dim=int(self.dimensions))
        schema.add_field("text", dtype.VARCHAR, max_length=65535)
        schema.add_field("metadata", dtype.JSON)

        index_params = self._client.prepare_index_params()
        index_params.add_index(
            field_name="embedding", index_type="AUTOINDEX", metric_type="COSINE"
        )

        try:
            self._client.create_collection(
                collection_name=self._collection,
                schema=schema,
                index_params=index_params,
            )
            self._client.load_collection(self._collection)
        except Exception as e:
            raise RuntimeError(
                f"Failed to create Milvus collection '{self._collection}': {e}"
            ) from e

    # ------------------------------------------------------------------ #
    # 写
    # ------------------------------------------------------------------ #

    def upsert(
        self,
        records: List[Dict[str, Any]],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """插入或更新记录；metadata 整体替换（Milvus upsert 语义）。"""
        self.validate_records(records)

        rows = []
        for record in records:
            metadata = record.get("metadata") or {}
            # 保证是纯 JSON 类型（Path/datetime 等转成字符串）
            metadata = json.loads(json.dumps(metadata, ensure_ascii=False, default=str))
            rows.append(
                {
                    "id": str(record["id"]),
                    "embedding": [float(v) for v in record["vector"]],
                    "text": str(metadata.get("text", record["id"])),
                    "metadata": {k: v for k, v in metadata.items() if v is not None},
                }
            )

        try:
            self._client.upsert(collection_name=self._collection, data=rows)
        except Exception as e:
            raise RuntimeError(f"Failed to upsert into Milvus: {e}") from e

    # ------------------------------------------------------------------ #
    # 读
    # ------------------------------------------------------------------ #

    def query(
        self,
        vector: List[float],
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """余弦检索；Milvus 返回的 COSINE 分数是 [-1, 1]，映射到 [0, 1]。"""
        self.validate_query_vector(vector, top_k)

        try:
            hits = self._client.search(
                collection_name=self._collection,
                data=[[float(v) for v in vector]],
                limit=top_k,
                filter=self._build_filter_expr(filters),
                output_fields=["text", "metadata"],
                search_params={"metric_type": "COSINE"},
            )
        except Exception as e:
            raise RuntimeError(f"Failed to query Milvus: {e}") from e

        output = []
        for hit in hits[0] if hits else []:
            entity = hit.get("entity") or {}
            metadata = entity.get("metadata") or {}
            output.append(
                {
                    "id": hit.get("id"),
                    "score": max(0.0, (float(hit.get("distance", 0.0)) + 1.0) / 2.0),
                    "text": entity.get("text") or "",
                    "metadata": metadata,
                }
            )
        return output

    def get_by_ids(
        self,
        ids: List[str],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """按 ID 回查（顺序与输入一致，缺失项返回空 dict）。"""
        str_ids = [str(i) for i in ids]
        if not str_ids:
            return []

        try:
            rows = self._client.get(
                collection_name=self._collection,
                ids=str_ids,
                output_fields=["text", "metadata"],
            )
        except Exception as e:
            raise RuntimeError(f"Failed to get records by IDs from Milvus: {e}") from e

        found = {
            row["id"]: {
                "id": row["id"],
                "text": row.get("text") or "",
                "metadata": row.get("metadata") or {},
            }
            for row in rows
        }
        return [found.get(i, {}) for i in str_ids]

    # ------------------------------------------------------------------ #
    # 维护
    # ------------------------------------------------------------------ #

    def delete(
        self,
        ids: List[str],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        if not ids:
            raise ValueError("IDs list cannot be empty")

        try:
            self._client.delete(
                collection_name=self._collection, ids=[str(i) for i in ids]
            )
        except Exception as e:
            raise RuntimeError(f"Failed to delete from Milvus: {e}") from e

    def clear(
        self,
        collection_name: Optional[str] = None,
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """清空 collection（Milvus 语义是 drop 后重建）。"""
        name = (
            self._collection
            if not collection_name or collection_name == self.collection_name
            else self._physical_name(collection_name)
        )
        try:
            if self._client.has_collection(name):
                self._client.drop_collection(name)
            if name == self._collection:
                self._ensure_collection()
        except Exception as e:
            raise RuntimeError(f"Failed to clear Milvus collection: {e}") from e

    def get_collection_stats(self) -> Dict[str, Any]:
        try:
            stats = self._client.get_collection_stats(self._collection)
        except Exception as e:
            raise RuntimeError(f"Failed to read Milvus stats: {e}") from e
        return {
            "count": int(stats.get("row_count", 0)),
            "name": self.collection_name,
            "metadata": {},
        }

    # ------------------------------------------------------------------ #
    # 过滤表达式
    # ------------------------------------------------------------------ #

    @staticmethod
    def _literal(value: Any) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (int, float)):
            return repr(value)
        if isinstance(value, (list, tuple)):
            return "[" + ", ".join(MilvusStore._literal(v) for v in value) + "]"
        return json.dumps(str(value), ensure_ascii=False)

    @classmethod
    def _build_filter_expr(cls, filters: Optional[Dict[str, Any]]) -> str:
        """把标准 filter dict 编译成 Milvus 表达式（AND 连接）。

        - 标量：``metadata["k"] == "v"``
        - list/tuple：``JSON_CONTAINS_ANY(metadata["k"], ["a", "b"])``
        - ``$eq`` / ``$ne`` / ``$in`` 操作符
        """
        parts: List[str] = []
        for key, value in (filters or {}).items():
            if not re.fullmatch(r"[A-Za-z0-9_]+", str(key)):
                raise ValueError(f"Invalid metadata key for Milvus filter: {key!r}")
            field = f'metadata["{key}"]'

            if isinstance(value, dict):
                op, operand = next(iter(value.items()))
                if op == "$eq":
                    parts.append(f"{field} == {cls._literal(operand)}")
                elif op == "$ne":
                    parts.append(f"{field} != {cls._literal(operand)}")
                elif op == "$in":
                    if not operand:
                        parts.append("false")
                    else:
                        parts.append(
                            "("
                            + " or ".join(
                                f"{field} == {cls._literal(v)}" for v in operand
                            )
                            + ")"
                        )
                else:
                    raise ValueError(
                        f"Unsupported filter operator '{op}' for metadata key '{key}'"
                    )
            elif isinstance(value, (list, tuple)):
                if not value:
                    parts.append("false")
                else:
                    parts.append(f"JSON_CONTAINS_ANY({field}, {cls._literal(list(value))})")
            else:
                parts.append(f"{field} == {cls._literal(value)}")

        return " and ".join(parts)

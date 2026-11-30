"""PgVectorStore：基于 PostgreSQL + pgvector 的 VectorStore 实现。

与 ChromaStore 保持同一套接口约定：
- ``upsert`` 幂等（按 ``(collection, id)`` 主键）
- ``query`` 返回 ``{id, score, text, metadata}``，score ∈ [0, 1]
- ``get_by_ids`` 供 SparseRetriever 用 BM25 命中的 chunk_id 回查正文
- metadata 存 JSONB，保留 list/dict 结构（不像 Chroma 那样压成字符串）

依赖（可选）：
    pip install "psycopg[binary]>=3.1"
    -- 数据库侧需要已安装 pgvector 扩展，或连接用户有 CREATE EXTENSION 权限。

配置（config/settings.yaml）::

    vector_store:
      provider: "pgvector"
      connection_string: "postgresql://user:pass@localhost:5432/rag"
      collection_name: "knowledge_hub"   # 逻辑集合名，存成列值
      table_name: "rag_chunks"           # 物理表名
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from src.libs.vector_store.base_vector_store import BaseVectorStore

logger = logging.getLogger(__name__)

_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class PgVectorStore(BaseVectorStore):
    """PostgreSQL + pgvector 后端。

    所有 collection 共用一张表，用 ``collection`` 列隔离；表在首次使用时
    自动创建（含 HNSW 索引，pgvector < 0.5 时降级为顺序扫描）。
    """

    def __init__(self, settings: Any, **kwargs: Any) -> None:
        try:
            import psycopg
        except ImportError as e:  # pragma: no cover - 取决于环境是否安装
            raise ImportError(
                "PgVectorStore requires psycopg. "
                "Install it with: pip install \"psycopg[binary]>=3.1\""
            ) from e

        self._psycopg = psycopg
        config = settings.vector_store
        self.connection_string = getattr(config, "connection_string", None)
        if not self.connection_string:
            raise ValueError(
                "vector_store.connection_string is required when provider='pgvector'"
            )

        self.table = str(getattr(config, "table_name", "rag_chunks"))
        if not _IDENTIFIER_PATTERN.match(self.table):
            raise ValueError(
                f"Invalid vector_store.table_name '{self.table}': "
                "expected [A-Za-z_][A-Za-z0-9_]*"
            )
        self.collection_name = kwargs.get("collection_name") or config.collection_name
        self.dimensions = settings.embedding.dimensions
        self._ensure_schema()

    # ------------------------------------------------------------------ #
    # DDL
    # ------------------------------------------------------------------ #

    def _ensure_schema(self) -> None:
        """创建扩展、表和索引（幂等）。"""
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {self.table} (
                        id TEXT NOT NULL,
                        collection TEXT NOT NULL,
                        embedding vector({int(self.dimensions)}) NOT NULL,
                        document TEXT,
                        metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                        PRIMARY KEY (collection, id)
                    )
                    """
                )
                cur.execute(
                    f"CREATE INDEX IF NOT EXISTS {self.table}_collection_idx "
                    f"ON {self.table} (collection)"
                )
        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize pgvector schema in table '{self.table}': {e}"
            ) from e

        # HNSW 需要 pgvector >= 0.5；建不出来就退回顺序扫描，不影响正确性。
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    f"CREATE INDEX IF NOT EXISTS {self.table}_hnsw_idx "
                    f"ON {self.table} USING hnsw (embedding vector_cosine_ops)"
                )
        except Exception as e:  # noqa: BLE001 - 索引是可选优化
            logger.warning(
                "HNSW index not created for '%s' (falling back to seq scan): %s",
                self.table,
                e,
            )

    # ------------------------------------------------------------------ #
    # 写
    # ------------------------------------------------------------------ #

    def upsert(
        self,
        records: List[Dict[str, Any]],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """插入或更新记录。

        与 ChromaStore 一致：向量/document 整体替换，metadata 做浅合并。
        """
        self.validate_records(records)

        rows: List[Tuple[str, str, str, str]] = []
        for record in records:
            metadata = record.get("metadata") or {}
            document = str(metadata.get("text", record["id"]))
            rows.append(
                (
                    str(record["id"]),
                    document,
                    json.dumps(metadata, ensure_ascii=False, default=str),
                    self._vector_literal(record["vector"]),
                )
            )

        sql = f"""
            INSERT INTO {self.table} (id, collection, document, metadata, embedding)
            VALUES (%s, %s, %s, %s::jsonb, %s::vector)
            ON CONFLICT (collection, id) DO UPDATE SET
                embedding = EXCLUDED.embedding,
                document = EXCLUDED.document,
                metadata = {self.table}.metadata || EXCLUDED.metadata
        """
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.executemany(
                    sql,
                    [(rid, self.collection_name, doc, meta, vec)
                     for rid, doc, meta, vec in rows],
                )
        except Exception as e:
            raise RuntimeError(f"Failed to upsert into pgvector: {e}") from e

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
        """余弦相似度检索，score 与 ChromaStore 对齐：1 - distance/2。"""
        self.validate_query_vector(vector, top_k)

        clauses, filter_params = self._build_filters(filters)
        where = "collection = %s"
        if clauses:
            where += " AND " + " AND ".join(clauses)

        vec = self._vector_literal(vector)
        sql = f"""
            SELECT id, document, metadata,
                   1 - ((embedding <=> %s::vector) / 2) AS score
            FROM {self.table}
            WHERE {where}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        args = [vec, self.collection_name, *filter_params, vec, top_k]

        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(sql, args)
                rows = cur.fetchall()
        except Exception as e:
            raise RuntimeError(f"Failed to query pgvector: {e}") from e

        return [
            {
                "id": row[0],
                "score": max(0.0, float(row[3] or 0.0)),
                "text": row[1] or "",
                "metadata": row[2] or {},
            }
            for row in rows
        ]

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

        sql = (
            f"SELECT id, document, metadata FROM {self.table} "
            f"WHERE collection = %s AND id = ANY(%s)"
        )
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(sql, [self.collection_name, str_ids])
                rows = cur.fetchall()
        except Exception as e:
            raise RuntimeError(f"Failed to get records by IDs from pgvector: {e}") from e

        found = {
            row[0]: {"id": row[0], "text": row[1] or "", "metadata": row[2] or {}}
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

        sql = f"DELETE FROM {self.table} WHERE collection = %s AND id = ANY(%s)"
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(sql, [self.collection_name, [str(i) for i in ids]])
        except Exception as e:
            raise RuntimeError(f"Failed to delete from pgvector: {e}") from e

    def clear(
        self,
        collection_name: Optional[str] = None,
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """清空一个逻辑 collection（只删行，不动表）。"""
        sql = f"DELETE FROM {self.table} WHERE collection = %s"
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(sql, [collection_name or self.collection_name])
        except Exception as e:
            raise RuntimeError(f"Failed to clear pgvector collection: {e}") from e

    def get_collection_stats(self) -> Dict[str, Any]:
        sql = f"SELECT count(*) FROM {self.table} WHERE collection = %s"
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(sql, [self.collection_name])
                count = cur.fetchone()[0]
        except Exception as e:
            raise RuntimeError(f"Failed to read pgvector stats: {e}") from e
        return {"count": count, "name": self.collection_name, "metadata": {}}

    # ------------------------------------------------------------------ #
    # 内部工具
    # ------------------------------------------------------------------ #

    def _connect(self) -> Any:
        """每次操作新建连接；线程间不共享状态（dense/sparse 会并行召回）。

        ponytail: 每次连接有握手开销，QPS 上来后换成 psycopg_pool 连接池。
        """
        return self._psycopg.connect(self.connection_string)

    @staticmethod
    def _vector_literal(vector: List[float]) -> str:
        return "[" + ",".join(str(float(v)) for v in vector) + "]"

    @staticmethod
    def _scalar_text(value: Any) -> str:
        """把 Python 标量转成 JSONB ->> 的文本表示（bool 是 true/false）。"""
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)

    @classmethod
    def _build_filters(
        cls, filters: Optional[Dict[str, Any]]
    ) -> Tuple[List[str], List[Any]]:
        """把标准 filter dict 编译成 SQL 条件 + 参数。

        - 标量：``metadata->>'k' = %s``
        - list/tuple：``metadata->'k' ?| %s``（任一元在 JSON 数组/逗号串中，
          对 Chroma 那种 ``"a,b"`` 字符串同样适用）
        - ``$eq`` / ``$ne`` / ``$in`` 操作符
        """
        clauses: List[str] = []
        params: List[Any] = []

        for key, value in (filters or {}).items():
            if isinstance(value, dict):
                op, operand = next(iter(value.items()))
                if op in ("$eq", "$ne"):
                    clauses.append(
                        f"(metadata->>%s) {'=' if op == '$eq' else '<>'} %s"
                    )
                    params.extend([key, cls._scalar_text(operand)])
                elif op == "$in":
                    clauses.append("(metadata->>%s) = ANY(%s)")
                    params.extend([key, [cls._scalar_text(v) for v in operand]])
                else:
                    raise ValueError(
                        f"Unsupported filter operator '{op}' for metadata key '{key}'"
                    )
            elif isinstance(value, (list, tuple)):
                # JSONB 数组包含任意一个值（tags 这类字段在 pgvector 里保留为数组）
                clauses.append("(metadata->%s) ?| %s")
                params.extend([key, [cls._scalar_text(v) for v in value]])
            else:
                clauses.append("(metadata->>%s) = %s")
                params.extend([key, cls._scalar_text(value)])

        return clauses, params

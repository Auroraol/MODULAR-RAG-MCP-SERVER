# Vector Store 层

向量库抽象与三个后端实现：**Chroma**（默认，本地文件）、**pgvector**（PostgreSQL 扩展）、**Milvus**。上层（`DenseRetriever` / `SparseRetriever` / `VectorUpserter`）只依赖 `BaseVectorStore`，换后端只改配置。

```
src/libs/vector_store/
├── base_vector_store.py     # 抽象基类 + 记录/查询校验
├── vector_store_factory.py  # 按 settings.vector_store.provider 创建实例
├── chroma_store.py          # ChromaDB（PersistentClient，本地目录）
├── pgvector_store.py        # PostgreSQL + pgvector（单表，JSONB 元数据）
├── milvus_store.py          # Milvus（每个 collection 一个物理 collection）
└── __init__.py              # 自动注册三个 provider
```

## 接口契约

所有 provider 实现同一组方法：

| 方法 | 用途 | 调用方 |
|---|---|---|
| `upsert(records)` | 写入/更新，幂等 | `VectorUpserter`（摄取阶段 6a） |
| `query(vector, top_k, filters)` | 稠密检索，返回 `{id, score, text, metadata}` | `DenseRetriever` |
| `get_by_ids(ids)` | 按 ID 回查 `{id, text, metadata}`，顺序与输入一致、缺失返回 `{}` | `SparseRetriever`（BM25 命中后补正文） |
| `delete(ids)` | 按 ID 删除，空列表抛 `ValueError` | 维护脚本 |
| `clear(collection_name)` | 清空一个逻辑 collection | Dashboard / 重置 |
| `get_collection_stats()` | `{count, name, metadata}` | 统计展示 |

输入记录格式固定：

```python
{
    "id": "101872d7_0000_93c6e5d0",   # str，必须
    "vector": [0.013, -0.221, ...],    # List[float]，必须，非空
    "metadata": {...},                 # 可选
}
```

`validate_records` / `validate_query_vector`（`base_vector_store.py`）只校验格式，**不校验向量维度**——维度不匹配由后端报错（pgvector 建表时固定、Milvus 建 collection 时固定、Chroma 按 collection 首次写入固定）。

## provider 对比

| | Chroma | pgvector | Milvus |
|---|---|---|---|
| 依赖 | `chromadb`（默认安装） | `psycopg[binary]>=3.1` + 库内 `vector` 扩展 | `pymilvus>=2.4` |
| 安装 | 已包含 | `pip install ".[pgvector]"` | `pip install ".[milvus]"` |
| 隔离方式 | collection | 单表 + `collection` 列 | 每个逻辑 collection 一个物理 collection |
| 元数据 | EAV 表 `embedding_metadata`，值压成标量 | JSONB，保留 list/dict | JSON 字段，保留 list/dict |
| 过滤 | `where` 等值；多条件需 `$and` | SQL over JSONB | Milvus 表达式 |
| 分数 | `1 - distance/2` | `1 - (cosine_distance)/2` | `(cosine_similarity + 1) / 2` |
| 初始化 | 自动持久化到 `persist_directory` | 自动 `CREATE EXTENSION/TABLE/INDEX` | 自动建 collection + AUTOINDEX |
| 连接 | 本地文件，无服务 | 每次操作新建连接 | 客户端单例 |

## 配置与切换

```yaml
vector_store:
  provider: "chroma"                      # chroma / pgvector / milvus
  persist_directory: "./data/db/chroma"   # chroma 专用
  collection_name: "knowledge_hub"

  # pgvector
  # connection_string: "postgresql://user:pass@localhost:5432/ragdb"
  # table_name: "rag_chunks"

  # milvus
  # connection_string: "http://localhost:19530"
  # token: "username:password"
```

`persist_directory` / `collection_name` 缺失时有默认值；`connection_string` 在 pgvector/milvus 下必填（缺失时构造 `ValueError`）。驱动未安装时实例化抛 `ImportError` 并给出安装命令，`list_providers()` 仍能看到全部 provider。

```python
from src.libs.vector_store.vector_store_factory import VectorStoreFactory

store = VectorStoreFactory.create(settings)                     # 用配置里的 collection
store = VectorStoreFactory.create(settings, collection_name="faq")  # MCP 工具按参数覆盖
```

## 写入时各后端存成什么

以同一条 chunk 为例：

```python
{
    "id": "101872d7_0000_93c6e5d0",
    "vector": [0.013, -0.221, ...],
    "metadata": {"source_path": "D:\\docs\\报告.pdf", "doc_type": "pdf",
                 "title": "...", "tags": ["api", "sdk"], "text": "...正文..."},
}
```

**Chroma**（`chroma.sqlite3` + HNSW `.bin`）

```text
embeddings          : (embedding_id='101872d7_0000_93c6e5d0', ...)
embedding_metadata  : 每个 key 一行，按类型进 string/int/float/bool 列
  ('doc_type', 'pdf'), ('title', '...'), ('tags', 'api,sdk'), ...
documents           : metadata['text'] 优先，缺失时用 id
```

- list/tuple → 逗号串；None 丢弃；dict → `str()`；清洗后为空 → `{"_placeholder": "true"}`
- `upsert` 对已存在 id：向量/document 替换，**metadata 合并**（同名 key 覆盖，旧 key 保留）

**pgvector**

```sql
CREATE TABLE rag_chunks (
    id TEXT NOT NULL,
    collection TEXT NOT NULL,
    embedding vector(1536) NOT NULL,
    document TEXT,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (collection, id)
);
```

- 同一行：向量、正文、完整 JSONB 元数据；list/dict 原样保留
- `ON CONFLICT ... metadata = rag_chunks.metadata || EXCLUDED.metadata`，与 Chroma 的合并语义一致
- HNSW 索引（`vector_cosine_ops`）建失败只打 warning，退化为顺序扫描

**Milvus**

```text
collection: knowledge_hub（非法字符替换为下划线）
fields: id VARCHAR(512, PK) | embedding FLOAT_VECTOR(1536) | text VARCHAR(65535) | metadata JSON
index:  embedding → AUTOINDEX / COSINE
```

- `upsert` 对已存在主键是**整体替换**（Milvus 语义），不是合并
- `clear` 是 drop + 重建；`metadata` 里 `None` 值被剔除（Milvus JSON 不接受 null）

## 过滤条件语义

`query(filters=...)` 收到的就是 `QueryProcessor` 解析出的 dict（`{"doc_type": "pdf", "tags": ["api", "sdk"]}`），三个后端的翻译方式：

| filter | Chroma | pgvector | Milvus |
|---|---|---|---|
| `{"doc_type": "pdf"}` | `where={"doc_type": "pdf"}` | `metadata->>'doc_type' = 'pdf'` | `metadata["doc_type"] == "pdf"` |
| `{"tags": ["api","sdk"]}` | ❌ 值不能是 list，抛错 | `metadata->'tags' ?| ARRAY['api','sdk']` | `JSON_CONTAINS_ANY(metadata["tags"], ["api","sdk"])` |
| `{"k": {"$in": [...]}}` | ✅ 原样透传 | `metadata->>'k' = ANY(...)` | 展开成多个 `==` 的 OR |
| `{"k": {"$gt": 1}}` | ✅ 原样透传 | ❌ 抛 `ValueError` | ❌ 抛 `ValueError` |
| 多个 key | ❌ `Expected where to have exactly one operator` | ✅ `AND` 拼接 | ✅ `and` 拼接 |

Chroma 的字符串字段只能整串等值（`tags` 存成 `"api,sdk"`，`tags:"api"` 查不到）；pgvector/Milvus 保留数组结构，但需要写入时就没被压成字符串——即这三家**不能直接共用同一份已摄取数据**，换后端要重新摄取。

另外 `HybridSearch` 默认还会在融合后做一遍 Python 侧 `metadata_filter_post`，所以即使某个后端过滤能力弱，最终结果仍会被兜底过滤；精确的过滤行为以后端 SQL/表达式为准。

## `get_by_ids` 与混合检索

BM25 索引只存 `chunk_id + tf + doc_length`，不存正文。`SparseRetriever` 命中后调用 `vector_store.get_by_ids()` 回查 text/metadata：

```text
BM25 postings (chunk_id) ──► vector_store.get_by_ids(ids) ──► RetrievalResult
```

因此任何新 provider 都必须实现 `get_by_ids`，否则稀疏检索路径不可用。三个实现都按输入顺序返回，找不到的位置补 `{}`。

## 已知边界

- `QueryKnowledgeHubTool` / Dashboard / `scripts` 走工厂，切后端即可；但 `list_collections`、`get_document_summary` 等 MCP 工具仍直接读 Chroma 的 `persist_directory`，pgvector/milvus 下不可用
- pgvector 需要库内已装 `vector` 扩展，或连接用户有 `CREATE EXTENSION` 权限；表维度在首次创建时固定，换 embedding 模型需重建表
- Milvus 的 collection 名会被清洗（`knowledge-hub` → `knowledge_hub`），与 Chroma 的 collection 名不完全一致
- Milvus 元数据是整体替换，重摄入时未提供的旧字段会消失
- 三个后端都没有跨存储事务：向量写入成功、BM25/图片索引写入失败时会出现不一致，需要重新摄取
- Chroma 一次 `upsert` 整批提交，受 `max_batch_size`（5461）限制，未在 store 内分片
- pgvector 每次操作新建连接，高 QPS 下应换 `psycopg_pool`

## 新增一个 provider

1. 继承 `BaseVectorStore`，实现 `upsert / query / get_by_ids / delete / clear / get_collection_stats`
2. 在 `__init__.py` 里 `VectorStoreFactory.register_provider("<name>", <Class>)`，驱动用延迟导入，缺失时抛带安装提示的 `ImportError`
3. 需要的连接参数加到 `VectorStoreSettings`（参考 `connection_string` / `table_name` / `token`）
4. 在 `config/settings.yaml` 补注释示例，`pyproject.toml` 加可选依赖
5. 单测覆盖过滤器编译 / 标识符清洗，真库验证放 integration 测试

## 测试

```bash
.venv/Scripts/python.exe -m pytest -q \
  tests/unit/test_vector_store_contract.py \
  tests/unit/test_vector_upserter_idempotency.py \
  tests/unit/test_pgvector_store.py \
  tests/unit/test_milvus_store.py
```

- `test_vector_store_contract.py`：工厂注册、创建、校验、接口契约
- `test_pgvector_store.py` / `test_milvus_store.py`：SQL / 表达式编译，不连真库
- 真库冒烟需自行准备 PostgreSQL(pgvector) 或 Milvus 实例，跑一次 `upsert → query → get_by_ids`
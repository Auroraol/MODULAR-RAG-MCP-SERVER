# 在线查询链路（query_engine）

用户查询 → 混合检索（Dense + Sparse）→ RRF 融合 → 元数据过滤 → （可选）重排序 → 响应的完整在线服务链路。

> 检索之前的意图识别 / 路由 / 查询改写见 [`planner/README.md`](planner/README.md)。
> 本链路接收的是 planner 产出的查询；planner 尚未接入 MCP 工具时，直接接收原始 query。

---

## 入口与调用方

| 入口 | 位置 | 说明 |
|---|---|---|
| MCP 工具 | `src/mcp_server/tools/query_knowledge_hub.py` → `execute()` | 线上主入口。按 collection 初始化组件并缓存，检索后按配置重排序，交给 `ResponseBuilder` 组装引用 |
| 命令行 | `scripts/query.py` | 不走 MCP，手动组装 `QueryProcessor + Dense/SparseRetriever + HybridSearch`，`--verbose` 打印中间结果 |
| Dashboard | 在线检索页 | 复用 MCP 检索链路 |

## 分层架构

```mermaid
flowchart TB
    subgraph ENTRY["入口层"]
        MCP["query_knowledge_hub<br/>MCP tool"]
        CLI["scripts/query.py"]
        DASH["Dashboard 在线检索"]
    end
    subgraph ORCH["编排层"]
        HS["HybridSearch<br/>六步编排 + 降级"]
        RR["CoreReranker<br/>可选精排"]
        RB["ResponseBuilder<br/>引用组装"]
    end
    subgraph RECALL["召回层"]
        QP["QueryProcessor"]
        DR["DenseRetriever"]
        SR["SparseRetriever"]
        FU["RRFFusion"]
    end
    subgraph EXT["外部依赖"]
        EMB["Embedding API"]
        VS[("Vector Store<br/>Chroma")]
        BM[("BM25 索引<br/>data/db/bm25/{collection}")]
        LLM["LLM / CrossEncoder"]
    end

    DASH --> MCP
    MCP --> HS
    CLI --> HS
    HS --> QP
    HS --> DR
    HS --> SR
    HS --> FU
    DR --> EMB
    DR --> VS
    SR --> BM
    SR --> VS
    MCP --> RR
    RR -. "仅 rerank.enabled=true" .-> LLM
    MCP --> RB
```

## 一次请求的完整时序

```mermaid
sequenceDiagram
    autonumber
    participant C as MCP Client
    participant T as query_knowledge_hub
    participant P as QueryProcessor
    participant H as HybridSearch
    participant D as DenseRetriever
    participant S as SparseRetriever
    participant F as RRFFusion
    participant R as CoreReranker
    participant B as ResponseBuilder
    participant TC as TraceCollector

    C->>T: tools/call { query, top_k, collection }
    T->>TC: TraceContext(trace_type="query")
    T->>T: _ensure_initialized(collection)
    Note over T: collection 未变则复用缓存的<br/>vector store / retrievers / HybridSearch

    T->>H: search(query, top_k×2 若启用 rerank)
    H->>P: process(query)
    P-->>H: ProcessedQuery{keywords, filters}

    par 并行召回
        H->>D: retrieve(original_query, filters)
        D-->>H: dense_results
    and
        H->>S: retrieve(keywords, collection)
        S-->>H: sparse_results
    end

    alt 两路都成功
        H->>F: fuse([dense, sparse], top_k)
        F-->>H: fused_results
    else 一路失败
        Note over H: 用另一路结果，used_fallback=True
    else 两路都失败
        H-->>T: RuntimeError
    end

    H-->>T: results / HybridSearchResult
    opt rerank.enabled = true
        T->>R: rerank(query, results, top_k)
        R-->>T: RerankResult
    end
    T->>B: build(results, query, collection)
    B-->>T: MCPToolResponse{content, citations}
    T->>TC: collect(trace)
    T-->>C: JSON-RPC response
```

缓存策略（`QueryKnowledgeHubTool._ensure_initialized`）：

- **永不失效**：embedding 客户端、reranker、query processor、settings
- **collection 变化才重建**：vector store、dense retriever、hybrid search
- **每次查询重载**：BM25 索引（`SparseRetriever._ensure_index_loaded()` 每次从磁盘读，保证 Dashboard 新摄入的数据立即可见）

---

## 六步流程（`hybrid_search.py` 的 `search()`）

```mermaid
flowchart TB
    A["HybridSearch.search(query, top_k, filters, trace)"] --> B{"query 为空?"}
    B -- 是 --> E1["ValueError"]
    B -- 否 --> C["步骤1 QueryProcessor.process()<br/>→ ProcessedQuery{keywords, filters}"]
    C --> D["合并 filters<br/>显式参数覆盖查询内解析"]
    D --> G{"可用路径判定<br/>run_dense = enable_dense 且 retriever 非空<br/>run_sparse = enable_sparse 且 retriever 非空 且 keywords 非空"}
    G -- "都不可用" --> E2["RuntimeError<br/>No retriever configured"]
    G -- "双路可用 且 parallel_retrieval" --> P["步骤2 并行召回<br/>ThreadPoolExecutor(2)<br/>单路 30s 超时"]
    G -- "其余情况" --> SQ["步骤2 串行召回<br/>依次执行可用路径"]
    P --> J{"错误判定"}
    SQ --> J
    J -- "两路都报错" --> E3["RuntimeError<br/>Both retrieval paths failed"]
    J -- "仅 dense 报错" --> K1["只用 sparse<br/>used_fallback=True"]
    J -- "仅 sparse 报错" --> K2["只用 dense<br/>used_fallback=True"]
    J -- "都成功但为空" --> K3["结果 = []"]
    J -- "都成功" --> R["步骤4 RRF 融合<br/>score = Σ 1/(k + rank)"]
    M{"步骤5 有 filters<br/>且 metadata_filter_post?"}
    K1 --> M
    K2 --> M
    K3 --> M
    R --> M
    M -- 是 --> N["元数据过滤"]
    M -- 否 --> O
    N --> O["步骤6 截断 top_k"]
    O --> Q["返回 List[RetrievalResult]<br/>或 HybridSearchResult"]
```

### 1. 查询处理（`query_processor.py`）

```mermaid
flowchart LR
    Q["原始 query"] --> N1["归一化<br/>压缩空白"]
    N1 --> F1["解析 key:value 过滤语法<br/>collection / doc_type / source_path / tags"]
    F1 --> T1["分词<br/>src.core.text_utils.tokenize"]
    T1 --> S1["去停用词<br/>中英默认表"]
    S1 --> U1["保序去重 + 最小长度"]
    U1 --> C1["截断 max_keywords (20)"]
    C1 --> OUT["ProcessedQuery<br/>{original_query, keywords, filters}"]
```

- 分词**与索引侧 SparseEncoder 必须一致**，否则 BM25 匹配失效
- 同一份 keywords 供 sparse 检索，dense 检索用原始 query

#### filter 语法：什么情况下返回 filters

只有查询串里出现 `key:value`（正则 `(\w+):([^\s]+)`）且 `enable_filter_parsing=True`（默认）时才会返回非空 `filters`。命中片段会从查询里删掉，不参与分词。

| 输入 | filters | 说明 |
|---|---|---|
| `collection:docs 如何配置` | `{"collection": "docs"}` | `col` / `c` 是别名 |
| `type:pdf 接线` | `{"doc_type": "pdf"}` | `doc_type` / `t` 是别名 |
| `source:manuals 报错` | `{"source_path": "manuals"}` | `src` / `s` 是别名 |
| `tag:api,sdk 认证` | `{"tags": ["api", "sdk"]}` | 逗号分隔，重复出现累加 |
| `author:zhang 什么配置` | `{"author": "zhang"}` | 未知 key 原样透传 |

白话提问**不会**产生 filters：

- `"FAQ 里的退货政策是什么"` → `{}`
- `"只查产品手册中防水等级"` → `{}`

两个坑：

1. **URL / 时间会被误解析**：`https://example.com 怎么配置` → `{"https": "//example.com"}`；`10:30 的日志` → `{"10": "30"}`
2. **同名 key 后者覆盖前者**（`collection:a collection:b` → `b`），只有 `tags` 累加；`tag:a,` 尾逗号会产生空字符串元素

返回后由 `HybridSearch._merge_filters` 与显式 `filters` 参数合并（**显式优先**），再传给两路检索和融合后的 metadata 过滤。

> 限制集合更推荐用工具参数 `collection`（`query_knowledge_hub(collection="faq")`），不依赖字符串解析，也不会被 URL 误伤。

### 2a. 稠密检索（`retriever/dense_retriever.py`）

```mermaid
flowchart LR
    Q["原始 query"] --> E["Embedding 客户端<br/>query 向量化"]
    E --> V["Vector Store 相似度检索<br/>top_k = dense_top_k (20)"]
    V --> R["RetrievalResult[]<br/>chunk_id / score / text / metadata"]
```

- 抓语义：能召回不含原词但意思相近的 chunk

### 2b. 稀疏检索（`retriever/sparse_retriever.py`）

```mermaid
flowchart LR
    K["keywords"] --> L["加载 BM25 索引<br/>data/db/bm25/{collection}<br/>每次查询重载"]
    L --> BQ["BM25 查询<br/>chunk_id + score"]
    BQ --> G["vector_store.get_by_ids()<br/>补回 text / metadata"]
    G --> R["RetrievalResult[]"]
```

- `top_k` 默认 `settings.retrieval.sparse_top_k`（20）
- 抓关键词：型号、缩写、专有名词这类语义模型容易漏的内容
- 无 keywords 时直接返回空（不算失败），索引缺失时 warn 并返回空

### 3. 降级矩阵

| dense | sparse | 行为 |
|---|---|---|
| ✅ | ✅ | RRF 融合 |
| ❌ | ✅ | 只用 sparse，`used_fallback=True` |
| ✅ | ❌ | 只用 dense，`used_fallback=True` |
| ❌ | ❌ | 抛 `RuntimeError`（两路错误信息都在异常里） |
| 成功但为空 | 成功但为空 | 返回空列表 |

`return_details=True` 时返回 `HybridSearchResult`，含 `dense_results / sparse_results / dense_error / sparse_error / used_fallback / processed_query`，调试和坏例分析用。

### 4. RRF 融合（`fusion.py`）

RRF（Reciprocal Rank Fusion，倒数排名融合）的作用是**把两路检索结果合并成一个排名，而且只看名次、不看分数**。

**为什么不能直接加分数**：两路的分数量纲不同——

```text
dense（余弦相似度）:  a:0.82  b:0.79  c:0.71
sparse（BM25 分数）:  b:12.5  d:9.1   a:8.4
```

0.82 和 12.5 直接相加（或加权）结果完全由量纲决定；做 min-max 归一化又依赖本次召回的分布，换个 query 就变。而**名次在不同检索算法之间是可比的**。

```
RRF_score(d) = Σ 1 / (k + rank(d))     # k 默认 60，retrieval.rrf_k
```

- `rank(d)`：该 chunk 在某一路列表中的名次，从 1 开始
- `k`：平滑常数，越大名次间差距越被抹平（原文推荐 60）
- 两路都出现的 chunk 会**累加两次**

实际算一遍（k=60）：

```text
dense:  a(1)  b(2)  c(3)
sparse: b(1)  d(2)  a(3)
```

| chunk | dense 贡献 | sparse 贡献 | RRF 合计 |
|---|---|---|---|
| a | 1/61 = .01639 | 1/63 = .01587 | **.03226** |
| b | 1/62 = .01613 | 1/61 = .01639 | **.03252** |
| c | 1/63 = .01587 | — | **.01587** |
| d | — | 1/62 = .01613 | **.01613** |

最终顺序 `b, a, d, c`：两路都命中的 chunk 排到单路命中的前面（语义 + 关键词一致认为相关），只在单路出现的也不会丢。

实现细节：

- 按 `chunk_id` 去重聚合，融合后 `score` 字段存的是 RRF 分数（约 0.016~0.033 量级），原始余弦分 / BM25 分被丢弃
- `text` / `metadata` 取**第一次出现**的那份（先遍历到的列表）
- 相同分数按 `chunk_id` 决胜，保证确定性
- 只在两路**都有结果**时调用；单路径直接截断，见下

**只走一路检索结果时不需要 RRF**。`Search()` 的分支已经处理：

| 情形 | 行为 |
|---|---|
| dense 失败，sparse 成功 | 直接用 sparse 结果，`used_fallback=True` |
| sparse 失败，dense 成功 | 直接用 dense 结果 |
| 两路都成功但都为空 | `[]` |
| 其余（两路都有结果） | 调 `_fuse_results()` |

`_fuse_results` 里还有 `len(ranking_lists) == 1` 的保护，直接截断返回。所以以下情况 RRF 完全不参与、`rrf_k` 配多少都无影响：

- `enable_dense: false` / `enable_sparse: false`，只启用一路
- sparse 因为没有有效 keywords 返回空（不算失败），只剩 dense 结果
- 某一路报错触发降级

### 5. 元数据过滤

不管走的是双路、单路还是降级，返回给调用方的每条结果都必须满足 filters。匹配规则：

| key | 规则 |
|---|---|
| `collection` | 匹配 `metadata.collection` 或 `metadata.source_collection` |
| `doc_type` | 精确匹配 |
| `tags` | 列表取交集，非空即通过 |
| `source_path` | 子串匹配 |
| 其他 | 精确匹配 |

### 6. 重排序（`reranker.py`）

精排一定是重排序，重排序不一定是精排（比如按时间、按分数重新排一下，也能叫重排序）

```
RRF 只看两路的名次，从头到尾没有读过 query 和文档内容的关系。它解决的是“两路结果怎么合并”，不解决“这一条到底有多相关”。
两路都可能被关键词带偏（比如 query 里带个型号，BM25把它排第一，但语义上完全不相关的一件事）。
Reranker 是真正把 (query, chunk.text) 一起喂给模型的对比打分，精度更高、速度更慢，所以只对少量候选做。


  召回 recall       dense / sparse      抓完整性，量大，粗
    ↓
  融合 fusion       RRF              按名次合并两路，仍然不看内容
    ↓
  （粗排 coarse）   本项目没有           轻量模型把候选缩到几十条
    ↓
  精排 / 重排序     CoreReranker         模型逐条读 query+正文，精度高，只跑少量候选
    ↓
  业务规则           top_k / 去重 / 引用
```

```mermaid
flowchart TB
    A["rerank(query, results, top_k)"] --> B{"results 为空<br/>或只有 1 条?"}
    B -- 是 --> Z["原样返回"]
    B -- 否 --> C{"enabled 且后端非 NoneReranker?"}
    C -- 否 --> D["按原顺序截断 top_k<br/>reranker_type=none"]
    C -- 是 --> E["候选转换<br/>RetrievalResult → candidates"]
    E --> F["后端打分<br/>cross_encoder / llm"]
    F -- 成功 --> G["结果映射回 RetrievalResult<br/>排序 + 截断 top_k"]
    F -- "异常 (fallback_on_error)" --> H["回落原始顺序<br/>used_fallback=True"]
```

- 后端三选一：`none`（默认）/ `cross_encoder` / `llm`
- 重排序失败不阻断链路，`RerankResult.used_fallback` / `fallback_reason` 可观测
- 工具层在启用重排序时用 `top_k × 2` 做初始召回，给精排留余量
- 打点 stage `rerank`：provider、输入/输出条数、chunk 快照





---

## 配置（`config/settings.yaml`）

```yaml
retrieval:
  dense_top_k: 20     # 稠密召回条数
  sparse_top_k: 20    # BM25 召回条数
  fusion_top_k: 10    # 融合后条数
  rrf_k: 60           # RRF 平滑常数
  enable_dense: true         # 关闭则跳过向量检索
  enable_sparse: true        # 关闭则跳过 BM25 检索
  parallel_retrieval: true   # 双路并行；false 时串行
  metadata_filter_post: true # 融合后按 metadata 过滤

rerank:
  enabled: false
  provider: "none"    # none / cross_encoder / llm
  model: "cross-encoder/ms-marco-MiniLM-L-6-v2"
  top_k: 5
```

工厂函数会把 settings 映射进各组件的 `*Config`；不传 settings 时全部用默认值，便于单测。

---

## Trace 打点

`HybridSearch` 与工具层通过 `TraceContext.record_stage()` 记录：

| stage | 记录内容 |
|---|---|
| `initialization` | collection、冷启动判断（>500ms） |
| `query_processing` | 原始 query、keywords |
| `dense_retrieval` | provider、top_k、命中数、chunk 快照（id/score/text/source） |
| `sparse_retrieval` | keyword 数、top_k、命中数、chunk 快照 |
| `fusion` | 输入列表数、top_k、融合后 chunk 快照 |
| `rerank` | provider、输入/输出条数、chunk 快照 |

最终由 `TraceCollector` 落盘到 JSONL，供 Dashboard 与评估模块消费。

---

## 目录

```
query_engine/
├── query_processor.py        # 步骤1：分词/停用词/filter 语法解析
├── hybrid_search.py          # 编排入口：六步流程 + 降级
├── fusion.py                 # 步骤4：RRF
├── reranker.py               # 可选精排（CoreReranker + 工厂）
├── retriever/
│   ├── dense_retriever.py    # 步骤2a：Embedding → 向量检索
│   └── sparse_retriever.py   # 步骤2b：BM25 → vector store 补全
└── planner/                  # 检索之前的意图/路由/改写（见其 README）
```

---

## 手动组装

```python
from src.core.query_engine.hybrid_search import create_hybrid_search
from src.core.query_engine.query_processor import QueryProcessor
from src.core.query_engine.retriever.dense_retriever import create_dense_retriever
from src.core.query_engine.retriever.sparse_retriever import create_sparse_retriever
from src.ingestion.storage.bm25_indexer import BM25Indexer
from src.libs.embedding.embedding_factory import EmbeddingFactory
from src.libs.vector_store.vector_store_factory import VectorStoreFactory

embedding = EmbeddingFactory.create(settings)
store = VectorStoreFactory.create(settings, collection_name="default")

hybrid = create_hybrid_search(
    settings=settings,
    query_processor=QueryProcessor(),
    dense_retriever=create_dense_retriever(settings, embedding, store),
    sparse_retriever=create_sparse_retriever(
        settings, BM25Indexer(index_dir="data/db/bm25/default"), store,
    ),
)

results = hybrid.search("BOM25 怎么接线", top_k=5, trace=trace)
```

## 测试

```bash
.venv/Scripts/python.exe -m pytest -q \
  tests/unit/test_query_processor.py \
  tests/unit/test_dense_retriever.py \
  tests/unit/test_fusion_rrf.py \
  tests/unit/test_llm_reranker.py
```

## 已知边界

- 融合后再做元数据过滤，靠前过滤可以让召回更准，后续可下沉到 retrieval 层
- RRF 只用排名，单路内部分差信息被丢弃；需要分数信息时可换加权融合
- 多查询召回（planner 的 `SUBQUERY` 模式）尚未接入，接入时可在本层对多路结果做二次 RRF
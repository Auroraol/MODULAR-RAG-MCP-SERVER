# Reranker 层

检索链路的**第二阶段精排**：拿到 RRF 融合后的少量候选，用模型逐条读 `(query, 正文)` 重新打分排序。本目录只负责「打分 + 排序」；输入输出转换、top_k、trace、失败回退在 `src/core/query_engine/reranker.py`（`CoreReranker`）里。

```
召回（dense / sparse）
  → RRF 融合（只看名次）
  → CoreReranker：转候选 / 调后端 / 转回 RetrievalResult / 截断 / 回退
  → libs.reranker：真正打分的 provider          ← 本目录
```

```
src/libs/reranker/
├── base_reranker.py          # BaseReranker 抽象 + 输入校验 + NoneReranker
├── cross_encoder_reranker.py # sentence-transformers CrossEncoder
├── llm_reranker.py           # LLM + 结构化提示词（0~3 分）
└── reranker_factory.py       # 按 settings.rerank.provider 创建
```

## 接口

```python
class BaseReranker:
    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],   # [{id, text, score, metadata}, ...]
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]: ...
```

约定：

- 输入 `candidates` 每项至少要有 `id` 和 `text`（`text` 缺失时兼容 `content`）
- 返回**新的列表**，按相关性降序，每项附带 `rerank_score`；不要原地改输入
- `BaseReranker.validate_query` / `validate_candidates` 负责非空、类型、dict 结构校验
- 失败抛 `RuntimeError` 子类（`CrossEncoderRerankError` / `LLMRerankError`），由 Core 层决定是否回退

## 三个 provider

| provider | 打什么分 | 分数范围 | 依赖 | 特点 |
|---|---|---|---|---|
| `none`（默认） | 不打分 | — | 无 | `NoneReranker` 校验后原样返回，零成本 |
| `cross_encoder` | `model.predict((query, text))` | 模型原始 logit（无界，通常 -10~10） | `sentence-transformers` | 本地模型，精度高、延迟稳定 |
| `llm` | LLM 按提示词给 0~3 分 | 0 / 1 / 2 / 3 | 已有 LLM 配置 | 可解释（带 reasoning），慢且贵 |

### NoneReranker

`enabled=false` 或 `provider=none` 时由工厂返回。只做校验、返回 `list(candidates)` 浅拷贝。

### CrossEncoderReranker

- 模型不写死，来自 `rerank.model`；项目默认 `cross-encoder/ms-marco-MiniLM-L-6-v2`
  （MS MARCO passage 排序数据集上训练的 6 层 MiniLM，约 22M 参数，HuggingFace 模型名，首次使用会下载）
- 构造时懒加载 `sentence-transformers` 的 `CrossEncoder`
  （`pip install sentence-transformers`，不在默认依赖里）
- `rerank()`：把所有候选拼成 `(query, passage)` 对，一次 `model.predict(pairs)` 批量打分
- 排序后返回前 `kwargs["top_k"]` 个（不传则全部）；Core 层实际不传，靠外层截断
- 任何异常包成 `CrossEncoderRerankError`
- 支持注入 `model=` 做单测，不下载模型

 cross-encoder/ms-marco-MiniLM-L-6-v2 是 HuggingFace 上的一个预训练权重，不是一个要单独起的服务。sentence_transformers.CrossEncoder(model_name) 的工作方式是：
  1. 首次调用时按模型名自动从 HuggingFace 下载权重（约 90 MB，fp32 / 2270 万参数）
  2. 缓存到本地（默认 ~/.cache/huggingface/hub，Windows 上通常在 C:\Users\<你>\.cache\huggingface\hub）
  3. 之后直接进程内加载，用 PyTorch 在 CPU 或 GPU 上跑前向推理

### LLMReranker

- 提示词固定从 `config/prompts/rerank.txt` 读（构造时可覆盖路径），评分标准是 0~3 分
- 期望 LLM 返回：

  ```json
  [{"passage_id": "chunk_1", "score": 3, "reasoning": "..."}]
  ```

- 解析器会剥掉 markdown 代码块，严格校验「顶层是数组、每项有 `passage_id` 和数值 `score`」
- 按 `passage_id` 映射回原候选，写入 `rerank_score` 再降序排序
- **LLM 没返回的候选会被丢弃**（不是补到末尾）
- 只有 1 个候选时直接返回，不调 LLM
- 所有候选拼进**一个** prompt，候选多时注意上下文长度和费用
- 任何调用/解析失败抛 `LLMRerankError`

## Cross-Encoder 与 LLM 精排对比

+ **Reranker**：/riːˈræŋkər/ 排序

- **Cross**：/krɔːs/   交叉
- **Encoder**：/ɪnˈkoʊdər/   编码器

两者是同一接口（`BaseReranker.rerank`）的两种 provider，区别只在「相关性分数怎么算」。

### 本质差异

- **Cross-Encoder**：判别式排序模型（如 ms-marco-MiniLM）。把 `[query, passage]` 拼成一条序列一次 forward，输出**连续 logit**。分数是训练时隐式学出来的，不可解释，但同一次调用内候选之间可比。
- **LLM Reranker**：把全部候选塞进一个 prompt，让 LLM 按提示词给出 **0~3 离散等级** 和 `reasoning`。分数显式、可读，是自然语言层面的语义判断。

### 对比表

| 维度 | `cross_encoder` | `llm` |
|---|---|---|
| 打分类别 | 判别式模型打分 | 生成式模型按提示词评级 |
| 调用粒度 | 每个 `(query, passage)` 对一次 forward，batch 并行 | 整个候选列表**一次** chat 调用 |
| 分数 | 连续 logit（无界，通常 -10~10） | 0 / 1 / 2 / 3 离散等级 |
| 单次开销 | 几十 ms 量级（小模型 CPU 可跑） | 秒级，prompt 可达数千 token |
| 成本 | 本地推理，零边际成本 | 按 token 计费，受 rate limit 影响 |
| 延迟 | 稳定、可预测 | 波动大 |
| 精度 | 强于 bi-encoder，弱于大模型 | 通常最强：能处理否定、多跳、复杂语义 |
| 可解释性 | 无 | 有 `reasoning` |
| 确定性 | 确定（同一输入同一分数） | 非确定，同一输入可能不同输出 |
| 依赖 | `sentence-transformers` + 模型文件 | LLM provider 凭据 + `config/prompts/rerank.txt` |
| 候选数量 | 无上限（逐对打分） | 受上下文长度限制 |
| 离线可用 | 是（模型先下载） | 取决于 LLM 是否本地部署 |

### 分数语义不可混用

- Cross-Encoder 的 `rerank_score` 是任意实数，排序信息量高。
- LLM 的 `rerank_score` 只有 4 个取值，**大量并列**。并列项靠 Python 稳定排序保持 RRF 原顺序，所以 LLM 实际更像「粗分级 + 保持原序」，而非精细排序。
- 两种 provider 的 `rerank_score` 彼此不可比，只能在本 provider 内排序，切换 provider 不要直接沿用旧的阈值。

### 失败模式差异

| 场景 | `cross_encoder` | `llm` |
|---|---|---|
| 模型/服务不可用 | 构造期抛 `ImportError` / `RuntimeError`，Core 回退 `NoneReranker` | 调用期抛 `LLMRerankError`，Core 按 `fallback_on_error` 回退原顺序 |
| 输出格式异常 | 不适用 | 非 JSON / 非数组 / 缺字段 / 非数值分数 → `LLMRerankError`；markdown 代码块会被剥掉 |
| 候选丢失 | 不会：分数与候选一一对应 | **LLM 未返回或返回未知 `passage_id` 的候选被静默丢弃**，不补齐 |
| 单候选 | 正常打分 | 直接返回，不调 LLM |
| 超时 | 未实现（`timeout` 只存不用） | 未实现（靠 LLM 客户端自身的超时） |
| 超长输入 | 无（逐对） | prompt 可能超上下文，需在调用方限制候选数 |

### 选型建议

- **延迟敏感 / 候选多 / 无 GPU / 离线部署** → `cross_encoder`。配置里预置的 `cross-encoder/ms-marco-MiniLM-L-6-v2` 即此场景默认。
  中文为主的知识库可换 `BAAI/bge-reranker-base`、`BAAI/bge-reranker-v2-m3` 或 `jina-reranker-v2-base-multilingual`。
- **候选少（建议 ≤10）/ 需要最强语义判断 / 需要可解释理由 / 能接受秒级延迟与费用** → `llm`。
- 生产常见组合是「cross-encoder 粗排到 10 → LLM 终排」，但当前 `RerankerFactory` 只支持单一 provider，**没有级联配置**，需要自行在上层实现。

## 工厂

```python
from src.libs.reranker.reranker_factory import RerankerFactory

reranker = RerankerFactory.create(settings)
```

- `llm` / `cross_encoder` 延迟导入并注册，避免启动时就拉模型/循环依赖
- `enabled=false` 或 `provider=none` → 直接返回 `NoneReranker`
- 未知 provider → `ValueError`，报错里列出可用 provider
- provider 构造失败 → `RuntimeError`（`CoreReranker` 会捕获并降级为 `NoneReranker`）

## 配置

```yaml
rerank:
  enabled: false          # 总开关；false 时 provider 配什么都返回 NoneReranker
  provider: "none"        # none / cross_encoder / llm
  model: "cross-encoder/ms-marco-MiniLM-L-6-v2"
  top_k: 5                # 由 Core / 调用方截断，见下
```

注意 `top_k` 的实际生效位置：`CoreReranker` 在拿到排序结果后自己 `[:top_k]`，并没有把 `top_k` 往下传给 provider（`CrossEncoderReranker` 支持 `kwargs["top_k"]`，但当前无人传）。改 `rerank.top_k` 影响的是最终返回条数，不是模型打分的候选集。

`llm` provider 复用 `settings.llm` 的模型与凭据；提示词文件是唯一的 prompt 入口。

## 与 Core 层的分工

| 职责 | 位置 |
|---|---|
| 把 `RetrievalResult` 转成候选 dict / 转回 | `CoreReranker._results_to_candidates / _candidates_to_results` |
| 决定是否启用（`is_enabled`） | `CoreReranker` |
| 截断 `top_k`、写 `original_score` / `rerank_score` / `reranked` 元数据 | `CoreReranker` |
| 失败回退到原顺序（`used_fallback` + `fallback_reason`） | `CoreReranker` |
| 记录 trace stage `rerank` | `CoreReranker` |
| 真正打分、排序 | 本目录的 provider |

调用方：`query_knowledge_hub` 在启用精排时先召回 `top_k × 2`，精排后再截到 `rerank.top_k`；`scripts/query.py` 同理。

## 失败与降级

```text
provider 抛 XRerankError
  → CoreReranker 捕获（fallback_on_error=True）
  → 返回原始顺序前 top_k 条，metadata 标记 reranked=False / rerank_fallback=True
  → MCP 工具层再兜一层：任何异常都退回原始顺序
```

所以精排挂掉不会让查询失败，只是退化成 RRF 顺序。

## 已知问题

- `CoreReranker` 的 `timeout` 配置（默认 30s）没有真正使用，后端卡住会一直阻塞；`CrossEncoderReranker.timeout` 也只在构造参数里存着，未包超时
- `CoreReranker._extract_config` 把 `fallback_on_error` 硬编码为 `True`，`RerankSettings` 没有该字段，生产配置无法关闭回退（`raise RerankError` 分支只能靠手写 `RerankConfig` 触发）
- 回退分支没有 trace 打点，Dashboard 上看起来像“没跑精排”
- `CrossEncoderReranker._log_trace` 只是 debug 日志占位，provider 层不写 trace
- LLM 精排一次请求塞进全部候选，候选多时可能超上下文；未返回的候选会被静默丢弃
- 不同 provider 的 `rerank_score` 不可比（logit vs 0~3），只用于本 provider 内排序
- `CrossEncoderReranker` 的模块 docstring 声称「支持基于 API 的端点」，但实现只有本地 `sentence-transformers` 路径，没有 API 分支；实际模型名必须能在本地解析（HuggingFace 名或本地路径）

## 测试

```bash
.venv/Scripts/python.exe -m pytest -q \
  tests/unit/test_reranker_factory.py \
  tests/unit/test_cross_encoder_reranker.py \
  tests/unit/test_llm_reranker.py \
  tests/unit/test_reranker_fallback.py
```

- 工厂：注册、`none` 降级、未知 provider、构造失败
- Cross-Encoder：注入 mock model，断言打分、排序、`rerank_score`
- LLM：注入 mock LLM / 临时 prompt，覆盖 markdown 包裹、schema 错误、非法分数
- fallback：后端抛错时返回原顺序，`fallback_on_error=false` 时抛 `RerankError`

## 新增一个 provider

1. 继承 `BaseReranker`，实现 `rerank()`，失败抛 `RuntimeError` 子类
2. 在 `reranker_factory.py` 的 `create()` 里延迟注册（参照 `llm` / `cross_encoder`）
3. 输入只依赖 `id` / `text`，输出必须附 `rerank_score` 且不修改输入对象
4. 补一个单测：注入 mock，断言「排序 + 分数 + 异常路径」
5. 如果 provider 需要 `top_k`，从 `kwargs` 取，不要读全局配置
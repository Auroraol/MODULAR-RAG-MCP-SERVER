# MCP Server 层

本项目对外暴露的知识库接口层：用官方 Python MCP SDK 把 `query_knowledge_hub`、`list_collections`、`get_document_summary` 三个工具以 MCP 工具形式提供给 Claude Code / Cursor 等客户端。本目录只负责**协议接入与工具注册**；检索、重排、存储等业务逻辑在 `src/core`、`src/libs`、`src/ingestion`。

```
src/mcp_server/
├── server.py             # 进程入口：CLI 参数、transport、日志重定向、预导入
├── protocol_handler.py   # ProtocolHandler + create_mcp_server（SDK 装配）
└── tools/
    ├── query_knowledge_hub.py
    ├── list_collections.py
    └── get_document_summary.py
```

## 启动链路

```
.mcp.json / 终端命令
   ↓
src/mcp_server/server.py:main()          ← 真正入口，argparse 解析 --transport
   ├─ stdio（默认）→ run_stdio_server()
   └─ http          → run_http_server()
   ↓
create_mcp_server()  (protocol_handler.py:212)
   ↓
mcp.server.lowlevel.Server(on_list_tools=..., on_call_tool=...)   ← 官方 SDK
   ↓
ProtocolHandler.execute_tool() → src/mcp_server/tools/*.py 的 handler
```

## 两个入口

| 命令 | 路径 | 说明 |
|---|---|---|
| `python -m src.mcp_server.server` | `server.py:main()` 直接执行 | **主要入口**，`.mcp.json` 用的就是它 |
| `python main.py` | 根目录 `main.py:26` | 先 `load_settings()` + 按配置初始化 logger，再委托 `server.py:main()`；settings 只用于打日志，没有传给 server |

`.mcp.json` 的实际配置：

```json
{
  "mcpServers": {
    "modular-rag": {
      "type": "stdio",
      "command": ".venv\\Scripts\\python.exe",
      "args": ["-m", "src.mcp_server.server"],
      "env": { "PYTHONIOENCODING": "utf-8" }
    }
  }
}
```

## `.mcp.json` 是客户端配置，不是服务端配置

`.mcp.json` 是**纯客户端侧**的文件，服务端代码完全不读它（全仓 grep 无任何 `.py` 打开它）。

```
Claude Code（客户端）
  │ 启动时扫描项目根目录的 .mcp.json
  │ 首次会弹窗请求批准（project-scoped MCP server）
  ↓
按 "type": "stdio" 拉起子进程：
  .venv\Scripts\python.exe -m src.mcp_server.server
  ↓
子进程走 stdin/stdout 讲 JSON-RPC —— MCP 协议
```

服务端只认命令行参数（`--transport / --host / --port`）和环境变量（`SETTINGS_PATH`、`PYTHONIOENCODING`），对 `.mcp.json` 一无所知。

### 它不是通用格式，而是各客户端各读各的

| 客户端 | 配置文件位置 |
|---|---|
| Claude Code | 项目根 `.mcp.json`（项目级）或 `~/.claude.json`（用户级），也可用 `claude mcp add` 注册 |
| Claude Desktop | `%APPDATA%\Claude\claude_desktop_config.json` |
| VS Code / Copilot | `.vscode/mcp.json` |
| Cursor | `~/.cursor/mcp.json` |

字段名（`mcpServers` / `command` / `args` / `env`）这几个客户端通用，内容可互相复制；但**文件名和地址由各客户端自己定**。

### 两个注意点

1. **`command` 用了相对路径** `.venv\Scripts\python.exe`。客户端用 `Popen` 起进程，不做 shell 路径解析，能否命中取决于客户端以哪个 cwd 拉起；不确定时改绝对路径：

   ```json
   "command": "C:\\Users\\<you>\\Documents\\GitHub\\MODULAR-RAG-MCP-SERVER\\.venv\\Scripts\\python.exe"
   ```

2. **这里只能配 stdio**。要用 HTTP 模式（`--transport http`），不能改 `.mcp.json` 的 `args` 就完事——需要先手动起 HTTP 服务，再在客户端写 URL 型条目：

   ```bash
   python -m src.mcp_server.server --transport http
   ```

   ```json
   { "url": "http://127.0.0.1:8000/mcp" }   # Cursor 等客户端的 URL 型条目
   ```

小结：`.mcp.json` 是**给 Claude Code 看的「怎么启动这个 MCP 服务」的说明书**，决定 fork 哪个可执行文件、传什么参数、注入什么环境变量；服务端按收到的命令行参数运行。

## 在 Claude Code 里使用

已接入时，`claude mcp list` 会显示：

```
modular-rag: .venv\Scripts\python.exe -m src.mcp_server.server - ✔ Connected
```

`claude mcp get modular-rag` 可确认来源是项目级配置：

```
Scope: Project config (shared via .mcp.json)
Type: stdio
Command: .venv\Scripts\python.exe
Args: -m src.mcp_server.server
Environment: PYTHONIOENCODING=utf-8
```

![image-20261207220107708](REDEME.assets/image-20261207220107708.png)

### 三种调用方式

| 方式 | 示例 |
|---|---|
| **自然语言** | 「查一下知识库里关于 X 的内容」「列出所有集合」——Claude 自己选工具 |
| **显式点名** | 「用 `list_collections` 看看有哪些集合」 |
| **直接调用** | 会话内工具名带命名空间：`mcp__modular-rag__query_knowledge_hub`、`mcp__modular-rag__list_collections`、`mcp__modular-rag__get_document_summary` |

工具参数：

| 工具 | 参数 | 返回 |
|---|---|---|
| `query_knowledge_hub` | `query`（必填）、`top_k`、`collection` | 混合检索 + 重排结果，可能含图片块 |
| `list_collections` | `include_stats` | 集合名 + 文档数 |
| `get_document_summary` | 文档标识 / 集合 | 单文档摘要 |

权限方面，`.claude/settings.local.json` 已包含 `"modular-rag"` 条目，调用这些工具不会逐次弹权限确认。换机器 / 新克隆仓库时，Claude Code 首次会弹窗要求批准项目级 MCP server——这是 project-scoped 配置的安全默认行为。

### 用起来之前必须满足的三个前提

**1）知识库不能为空。** 全新环境里集合可能存在但文档数为 0，先入库：

```bash
.venv/Scripts/python.exe scripts/ingest.py --path <文档目录> --collection knowledge_hub
```

- `--path` 必填，可文件或目录（目录会递归处理所有支持格式）
- `--collection` 默认 `default`
- `--force` 强制重复处理、`--dry-run` 只列出待处理文件、`--config` 指定其他配置文件

入库完成后用 `list_collections` 验证 `count > 0`。

**2）`config/settings.yaml` 里的 API Key 不能是占位符。** 默认配置 `llm.provider=openai`、`embedding.provider=openai`，模板里是 `api_key: "YOUR_API_KEY_HERE"`。这里有个容易踩的坑：`OpenAILLM` 的取值顺序是「显式参数 > settings > 环境变量」：

```python
# src/libs/llm/openai_llm.py:71
api_key or getattr(settings.llm, 'api_key', None) or os.environ.get("OPENAI_API_KEY")
```

由于 `"YOUR_API_KEY_HERE"` 是**非空字符串**，它会挡住 `OPENAI_API_KEY` 环境变量，导致请求直接 401。必须把 settings.yaml 里 `llm.api_key` 和 `embedding.api_key` 改成有效值（或删除该行让环境变量生效）。

**3）改完配置要重启 MCP 服务。** stdio 子进程是在批准 `.mcp.json` 时 fork 的，运行中不会重读 `settings.yaml`（工具内部 `load_settings()` 只在首次构造时执行一次）。重启方式任选：

```bash
claude mcp remove modular-rag -s project && \
claude mcp add --scope project modular-rag -- .venv/Scripts/python.exe -m src.mcp_server.server
```

或退出 `claude` 重新进入（最省事），或在会话内用 `/mcp` 面板重连。

## 两种 transport

```bash
python -m src.mcp_server.server                        # stdio（默认）
python -m src.mcp_server.server --transport http       # http://127.0.0.1:8000/mcp
python -m src.mcp_server.server --transport http --host 0.0.0.0 --port 9000
```

### stdio（默认，`server.py:90-130`）

不是常驻网络服务，而是**被 MCP 客户端拉起的子进程**，通过 stdin/stdout 收发 JSON-RPC 2.0。

- 没有端口；进程生命周期跟随客户端，客户端退出即退出。
- **stdout 是协议通道**：`_redirect_all_loggers_to_stderr()`（`server.py:33`）把 root logger 的 StreamHandler 全部替换为 stderr handler。任何 `print()` 或默认 stdout 日志都会破坏协议流。
- 主循环：`asyncio.run(...)` → `stdio_server()` 上下文 → 把 `read_stream / write_stream` 交给 `server.run(..., create_initialization_options())`。

### http（`server.py:133-162`）

真正的常驻服务：`Server.streamable_http_app(streamable_http_path="/mcp", host=host)` 生成 ASGI app，再由 `uvicorn.run(app, host, port)` 监听。

- 默认 `127.0.0.1:8000/mcp`，可用 `--host` / `--port` 覆盖。
- `uvicorn` 已随 MCP SDK 传递依赖装入（当前环境 0.54.0），但**未列在 `pyproject.toml` 直接依赖**，换环境需注意。
- `--host 0.0.0.0` 会无鉴权暴露整个知识库；对外部署请在前面加反向代理 / 令牌校验。

### 预导入防死锁（`server.py:55-87`）

两种 transport 启动时都会先 `_preload_heavy_imports()`：在主线程预导入 `chromadb` 及各 retriever 模块。原因是工具 handler 里会 `asyncio.to_thread(...)`，若工作线程首次 `import chromadb`（牵入 onnxruntime / numpy / sqlite3 C 扩展），会和 anyio 的 stdin 读取线程争 Python 全局 import lock 而死锁。预导入后后续 `import` 只命中 `sys.modules`。

## 协议装配（`protocol_handler.py`）

当前环境为 **mcp 2.3.0**。SDK 2.x 移除了 `@server.list_tools()` / `@server.call_tool()` 装饰器，改为构造参数回调，签名从 `()` / `(name, arguments)` 变为 `(ctx, params)`：

```python
Server(
    server_name,
    version=server_version,
    on_list_tools=handle_list_tools,   # (ctx, params) -> ListToolsResult
    on_call_tool=handle_call_tool,     # (ctx, params) -> CallToolResult
)
```

- `handle_list_tools` → `ProtocolHandler.get_tool_schemas()`，返回 `types.Tool(name, description, inputSchema)` 列表。
- `handle_call_tool` → `ProtocolHandler.execute_tool(params.name, params.arguments or {})`，内部 `await tool.handler(**arguments)`。
- 返回值归一化（`execute_tool:140-155`）：`CallToolResult` / `str` / `list` / 其他 → 统一转成 content block。
- 错误处理（`:157-180`）：
  - 未知工具 → `isError=True` 的文本结果
  - `TypeError`（参数不匹配）→ "Invalid parameters"
  - 其他异常 → 记 `logger.exception`，只回 "Internal server error"，**不泄露堆栈**

## 工具注册与初始化

`_register_default_tools()`（`protocol_handler.py:193`）硬编码三个工具，每个工具模块导出 `TOOL_NAME` / `TOOL_DESCRIPTION` / `TOOL_INPUT_SCHEMA` / `register_tool(protocol_handler)`：

| 工具 | 用途 |
|---|---|
| `query_knowledge_hub` | 混合检索 + 重排，返回文本/图片多模态结果 |
| `list_collections` | 列举集合及（可选）统计信息 |
| `get_document_summary` | 获取单文档摘要 |

注册时**只存元数据与函数引用**，不建任何重资源。初始化是懒加载：

- 各工具构造时 `load_settings()`（`src/core/settings.py:351`）。默认路径是 repo 下的绝对路径，与 CWD 无关，不做全局缓存——改 `settings.yaml` 后新请求会读到新配置。
- `query_knowledge_hub` 首次调用触发 `_ensure_initialized(collection)`（`query_knowledge_hub.py:141`）：
  - **完全缓存**：embedding client、reranker、query processor、settings
  - **集合变化时重建**：vector store、dense retriever、hybrid search（以便其他进程写入的数据立即可见）
  - **每次查询重载**：BM25 稀疏索引
- 阻塞操作统一 `await asyncio.to_thread(...)`（`:265`、`:273`），避免卡住事件循环。

## 已知注意点

- 默认 stdio 形态没有端口；需要长期运行 / 远程访问才用 `--transport http`。
- `server.py:main()` 不初始化 settings/logger（`get_logger(log_level="INFO")` 硬编码），`main.py` 才是按 `observability.log_level` 初始化。
- `server._protocol_handler = ...`（`protocol_handler.py:275`）是给测试用的私有属性，不是正式扩展点。
- HTTP 模式未实现鉴权与 TLS；默认绑 `127.0.0.1`。
- stdio 模式下向 stdout 输出任何非协议内容都会让客户端解析失败。

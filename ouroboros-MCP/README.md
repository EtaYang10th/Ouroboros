# ouroboros-MCP

给任意 agent 使用的长期演化接口。agent 执行自己的任务，MCP 负责推送相关 memory / skill、从提交的执行轨迹中蒸馏经验，并在有正确答案（GT）时判断已推送资产是否有用或有害。

本目录包含独立运行所需的 Manager、Judge、存储代码和默认配置。默认使用 `all-MiniLM-L6-v2` 嵌入模型，首次启动时由 Hugging Face 下载并缓存；运行不需要相邻的 `ouroboros-framework`，也不绑定任何 benchmark、patch 或预置资产池。

提供两种源码包：通用包不含 `.sea/`，适合从空池开始；附带池的包额外包含 `.sea/golden_cgur_flash37/`，可用 `--pool golden_cgur_flash37` 打开。后者只是在同一 MCP 旁附带可选资产，不改变服务器的通用接口。

## 安装

需要 Python 3.11 或更高版本。进入解压后的独立目录安装：

```bash
tar -xzf ouroboros-mcp.tar.gz
cd ouroboros-MCP
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
```

直接从本目录使用时也执行相同的 `pip install .`，开发时可用 `pip install -e '.[dev]'`。嵌入模型使用 CPU 即可；当前源码树和安装包不包含模型权重，首次启动需联网下载约 90 MB，之后使用 Hugging Face 缓存。离线部署时先下载模型，再把 `embedding.local_model` 设为模型目录的绝对路径。Python 依赖仍需从所用的包源安装。

MCP SDK 固定为 `2.3.0`。检索依赖固定为已验证的组合：`sentence-transformers 5.5.1`、`transformers 4.49.0`、`tokenizers 0.21.4`、`qdrant-client 1.18.0`；安装时会使用这些版本。

## 配置

```bash
cp .env.example .env
```

填写 `.env` 中的密钥和服务地址，然后检查 `config.yaml` 的 `llm.model`。模型名及 `base_url` 需要匹配所用的 LiteLLM 服务。`.env.example` 只列变量名，不包含密钥；已有进程环境变量优先于 `.env`。

常用配置：

| 配置项 | 含义 |
|---|---|
| `pool.name` | 资产池名称 |
| `pool.dir` | 数据根目录；资产写入 `<pool.dir>/.sea/<pool.name>/` |
| `pool.qdrant` | `local` 为本地文件存储；`host:port` 使用 Qdrant 服务 |
| `env_file` | 环境变量文件 |
| `llm.model` | Manager 和 Judge 共用模型 |
| `llm.manager_model` / `llm.judge_model` | 分别覆盖模型，空值沿用共用模型 |
| `llm.api_key_env` / `llm.base_url_env` | 保存密钥、服务地址的环境变量名 |
| `embedding.local_model` | Hugging Face 模型名或本地模型目录 |
| `evolve.memory` / `evolve.skills` | 是否允许写入新记忆、新 skill |
| `retrieval` | 候选数量、相关度门槛及推送数量 |
| `retrieval.keyword_pack` | 默认 `true`：关键词检索同时匹配记忆正文和它的补充包（只用于检索的额外关键词，不进向量、不推送给模型），候选按关键词稀有度排序；写入、合并时维护补充包。`false` 恢复只匹配正文、按存储顺序截断 |
| `governance` | 合并、治理、压缩等维护间隔；`0` 关闭对应自动维护 |

配置文件中的相对路径以该配置文件所在目录为基准。默认模型名为 `sentence-transformers/all-MiniLM-L6-v2`；离线使用时将 `embedding.local_model` 改为已有模型目录的绝对路径，或确保模型已在 Hugging Face 缓存中。复用现有资产池时应保持相同的模型和向量维度。`evolve.tools` 目前必须为 `false`：已有 skill 可以引用调用方的工具名，但 MCP 不生成或执行工具代码。

启动参数可覆盖资产池名称和数据根目录，也可使用 `OURO_MCP_CONFIG`、`OURO_MCP_POOL`、`OURO_MCP_POOL_DIR` 环境变量。建议显式指定配置和可写数据目录，便于区分多个 agent 的资产池：

```bash
ouroboros-mcp --config /path/to/ouroboros-MCP/config.yaml \
  --pool my_agent --pool-dir /path/to/agent-data
```

这会在 `/path/to/agent-data/.sea/my_agent/` 保存资产；无需在 `--pool-dir` 后额外添加 `.sea`。本地 Qdrant 模式下，同一个池只能由一个服务器进程打开；多个 agent 可以连接同一个 MCP 服务器。

不指定配置时，优先使用源码目录的 `config.yaml`，不存在时使用包内默认配置。使用包内默认配置且未指定数据根目录时，资产根目录为 `$XDG_DATA_HOME/ouroboros-mcp`；未设置 `XDG_DATA_HOME` 则为 `~/.local/share/ouroboros-mcp`，不会写入 Python 的安装目录。

## 连接 agent

### stdio

MCP 客户端的配置示例：

```json
{
  "mcpServers": {
    "ouroboros": {
      "command": "/path/to/ouroboros-MCP/.venv/bin/ouroboros-mcp",
      "args": [
        "--config", "/path/to/ouroboros-MCP/config.yaml",
        "--pool", "my_agent",
        "--pool-dir", "/path/to/agent-data"
      ]
    }
  }
}
```

不同客户端的外层配置格式可能不同；保留相同的启动命令和参数即可。stdio 由客户端启动服务器，日志写入 stderr。

### HTTP

```bash
ouroboros-mcp --config /path/to/ouroboros-MCP/config.yaml \
  --pool my_agent --pool-dir /path/to/agent-data \
  --transport streamable-http --host 127.0.0.1 --port 8765
```

客户端连接 `http://127.0.0.1:8765/mcp`。多个 agent 连接此地址即可共用服务器和资产池。此服务不自带身份认证，默认绑定本机。

### 没有内置 MCP 客户端的 Python agent

可选的 `ouroboros_mcp.client` 负责连接服务器、按任务保存 `delivery_id`，并把宿主报告的真实步骤整理成轨迹。它不依赖某一种 agent 框架或 benchmark；任务执行仍由原 agent 负责。已有 MCP 客户端可直接使用上面的 stdio / HTTP 连接和下文的六个工具，不需要这个 Python 模块。其他语言也可按相同的六工具协议接入。

```python
from ouroboros_mcp.client import open_stdio_client

async with open_stdio_client(
    command="ouroboros-mcp",
    args=["--config", "/path/to/config.yaml", "--pool", "my_agent"],
) as client:
    task = client.task(task_text, task_id=task_id)
    pushed = await task.retrieve(query=task_text)
    # 将 pushed["context"] 交给你的 agent，作为可参考的历史经验。

    # 在宿主的真实工具调用回调中记录输入，以及执行后的输出或错误。
    call_id = task.start_tool(tool_name, tool_input)
    task.finish_tool(call_id, output=actual_tool_result)
    # 若工具失败，则调用 task.finish_tool(call_id, error=actual_error)。

    task.finish(actual_final_answer)
    await task.distill(outcome=observed_outcome)
    if verified_ground_truth and task.delivery_ids:
        await task.label(verified_ground_truth)
```

这段代码展示接入点；`task_text`、工具事件、最终答案和结果判断均由宿主提供。helper 不会自动监听任意框架的工具调用，宿主需要把实际的调用前后事件接到 `start_tool` / `finish_tool`；只有完整事件时可用 `record_tool(name, tool_input, output=..., error=...)`。真实的思考或观察可用 `add_step(kind, content)` 记录，不要补写 agent 未执行的步骤。检索或补查成功后，helper 才会把该任务的 `delivery_id` 加入 `task.delivery_ids`；`task.trajectory` 可查看待提交轨迹。每个任务使用单独的 `task` 对象及 `task_id`。连接已有 HTTP 服务器可用 `open_http_client("http://127.0.0.1:8765/mcp")`；已有 MCP `ClientSession` 可用 `OuroborosClient(session)`，无需新开 stdio 进程。

`finish(actual_final_answer)` 表示任务已经结束，之后才能蒸馏。helper 的 `distill` 总要显式收到 `success`、`failure` 或 `partial` 的真实结果判断；这不是 Judge 验证。`label` 只应由能取得可信 GT 的外部评估流程调用。无法取得 GT 时跳过标记。每个任务对象对 `distill` 和 `label` 各只尝试一次；网络超时后提交结果可能不明，helper 不会自动重试。MCP 工具报错会作为 `McpToolError` 抛给宿主，不会被当成成功检索。

## 让 agent 使用演化接口

把 [skills/ouroboros-mcp/SKILL.md](skills/ouroboros-mcp/SKILL.md) 安装到调用方的 Skill 目录，或将其内容加入调用方的运行说明。包内同时提供该 Skill；安装后可查找位置：

```bash
python -c 'from importlib.resources import files; print(files("ouroboros_mcp").joinpath("resources/skills/ouroboros-mcp/SKILL.md"))'
```

工具及典型调用顺序：

1. `ouro_retrieve(query, scene, keywords)`：任务开始时检索并由 Manager 选择资产。使用返回的 `context`，保存 `delivery_id`。
2. `ouro_search_memory(query, keywords)`：任务中途补查记忆，同样保存 `delivery_id`。
3. `ouro_distill(task, trajectory, outcome, delivery_ids, task_id)`：任务结束后提交真实执行轨迹，蒸馏记忆和成功任务中的 skill。
4. `ouro_label(task, trajectory, ground_truth, delivery_ids, task_id)`：仅在有可核验 GT 时标记资产。没有 GT 就跳过，不能用 agent 自己的结论代替 GT。
5. `ouro_pool_status` 查看池状态；`ouro_govern` 主动执行维护。

同一任务的蒸馏和标记使用相同 `task_id`。轨迹应包含实际工具输入、输出和错误，提交时还应提供最终答案；仅提交总结会丢失可蒸馏的执行细节。没有 GT 时仍可用自报 `outcome` 蒸馏，这不代表 Judge 验证任务成功。无论是否使用 Python helper，调用方都必须实际执行并报告这些步骤。

这些调用由调用方策略决定：可由 agent 主动发起，也可由宿主在任务前后触发。连接 MCP 或安装 Skill 不会强制取资产、交轨迹或提交 GT；需要检查调用日志，才能确认是否执行了完整流程。MCP 不接管调用方的任务循环。

## 资产池与迁移

新名称对应空池，后续由蒸馏累积资产。文件布局与主框架一致，均位于数据根目录的 `.sea/<pool>/`。已有池可以整体复制到新数据根目录，再通过相同 `--pool` 名称打开；本地文件模式复制前应停止打开该池的进程。复用向量库时保留相同的嵌入模型和维度。

例如，将附带的池复制到另一个数据根目录：

```bash
mkdir -p /path/to/agent-data/.sea
cp -a .sea/golden_cgur_flash37 /path/to/agent-data/.sea/
ouroboros-mcp --config /path/to/ouroboros-MCP/config.yaml \
  --pool golden_cgur_flash37 --pool-dir /path/to/agent-data
```

旧池的工具登记文件可能引用原机器上的源码绝对路径。迁移工具可把所声明的 Python 工具源码及静态导入的同目录私有 helper 复制进池内，并把 `code_path` 改为相对路径。请对停机池或交付副本执行：

```bash
python -m ouroboros_mcp.portable_pool --help
python -m ouroboros_mcp.portable_pool /path/to/agent-data/.sea/my_pool
```

`--copy-only` 只复制并校验源码，保留原登记文件不变。该命令不导入或执行工具，不复制环境文件，也不安装工具的运行依赖；遇到同名异内容的文件会报错。附带池的分发包已在交付副本中完成路径迁移。MCP 仍只管理和推送资产，调用方负责提供自己的实际执行工具。

独立目录和安装包包含引擎，但不包含嵌入模型权重；运行产生的 `.sea/`、本地 `.env`、虚拟环境、模型和缓存不应放进通用分发包。迁移一个已有池时单独复制该池，密钥通过目标机器的环境变量或 `.env` 配置。

打包本目录的示例（在其父目录执行）：

```bash
tar --exclude='*/__pycache__' --exclude='ouroboros-MCP/ouroboros_mcp/resources/models' -czf /tmp/ouroboros-mcp.tar.gz \
  ouroboros-MCP/pyproject.toml ouroboros-MCP/README.md \
  ouroboros-MCP/.env.example ouroboros-MCP/config.yaml \
  ouroboros-MCP/skills ouroboros-MCP/ouroboros_mcp
```

解压后按上面的安装、配置和启动步骤使用即可。

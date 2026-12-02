# Agent Benchmark

从 Ouroboros 真实运行轨迹恢复 Judge、Manager、Worker 的固定考卷。**考卷只有一份**：`data/manifests/agent_benchmark.json`，共 1,608 道角色题（Judge 684、Manager 300、Worker 624）；分角色清单为同目录的 `agent_benchmark_<role>.json`。题量、指标和模型成绩见[合并报告](agent_benchmark_construction_plan.md)。

## 考卷组成

| 部分 | 题数 | 测什么 | 标签来源 |
| --- | ---: | --- | --- |
| 资产贡献题 `data/asset_contribution_v1/`（AppWorld、PAST、LifelongAgentBench） | Judge 240、Manager 300 | Judge 的 useful 资产召回；Manager 应选命中 | 确定性规则：记忆点名了该子任务成功调用的操作为 useful |
| 五个资产来源的 Worker 局部检索题（AppWorld、PAST、LifelongAgentBench、SkillFlow、SkillsBench） | Worker 624 | Worker 动作遵循与交付 | 冻结的工具观察与独立交付核验 |
| 任务级 Judge 题 `data/native_task_judge_v1/`、`data/scienceworld/task_judge_v1/` | 390 + 54 | Judge 判断整条运行成败 | 各基准原生评测器，成功/失败各半 |

Judge 结果判定只来自任务级题（含 ScienceWorld）；资产贡献题没有结果目标。SkillFlow 和 SkillsBench 的注入记忆从不点名被调用的操作，留不下资产贡献题，这两个来源只有 Judge 结果判定和 Worker 题。

## 运行环境

在 `ouroboros-framework/` 下运行，使用 `ouroboros` conda 环境：

```bash
conda activate ouroboros
python -m pip install -r agent-benchmark/requirements.txt
```

## 测模型

每个模型的答卷在 `reports/<model>/`（每题一个文件），评分在 `reports/<model>_score.json`：

```bash
python agent-benchmark/runtime/run_trace_benchmark.py \
  --manifest agent-benchmark/data/manifests/agent_benchmark.json \
  --output-dir agent-benchmark/reports/<model> \
  --mode model --profile <profile> \
  --max-tokens 16384 --timeout-seconds 900 --concurrency 8
python agent-benchmark/scoring/score_trace_suite.py \
  --manifest agent-benchmark/data/manifests/agent_benchmark.json \
  --result-dir agent-benchmark/reports/<model> \
  --output agent-benchmark/reports/<model>_score.json
```

runner 按输入、渲染消息、模型和运行参数（含 timeout、max_tokens）缓存回答，中断后用同样参数重跑会续上；参数不同则会重跑并覆盖已有答卷，所以只补缺题时用对应的子清单。缺答的题按失败计入分母，评分 JSON 的 `response_status` 里会列出 `missing_response` 数量。

可用 profile：`gemini-2.5-pro`、`gemini-3.5-flash`、`gemini-3.7-flash`、`seed-2.0-lite`、`gpt-6.1-sol`。Gemini 2.5 Pro 用 `OURO_LLM_API_KEY`，Gemini 3.5/3.7 Flash 用 `OURO_LLM_API_KEY_2`，二者共用 `OURO_LLM__BASE_URL`；Seed 用 `SEED_API_KEY`、`SEED_API_URL`；GPT 用 `OPENAI_API_KEY`、`OPENAI_BASE_URL`（`.bashrc` 里的已失效，改用 `.env` 的 `tokken_openai_key`、`tokken_openai_url`，需经 openai SDK 访问）。

```bash
MODEL_PATH=models/Qwen3.5-9B SERVED_NAME=qwen3.5-9b ./scripts/serve_local_model.sh start
# 27B：MODEL_PATH=models/Qwen3.8-27B SERVED_NAME=qwen3.8-27b TP=2 DP=4 MAX_LEN=65536
export LOCAL_LLM_BASE_URL=http://127.0.0.1:8100/v1 LOCAL_LLM_API_KEY=EMPTY
python agent-benchmark/runtime/run_trace_benchmark.py \
  --manifest agent-benchmark/data/asset_contribution_v1/manifest.json \
  --output-dir agent-benchmark/reports/qwen3.5-9b \
  --mode model --profile qwen3.5-9b --model qwen3.5-9b \
  --max-tokens 16384 --timeout-seconds 900 --concurrency 16
```

本地 Qwen 的 Judge/Manager 默认用函数调用提交，先挑几道烟测，确认 `asset_verdicts`（Judge）和 `selected_*_ids`（Manager）能被评分读出。Qwen3.5-9B 的 thinking 模式按模型卡片固定 `presence_penalty=1.5`（runner 的 `SAMPLING` 已写死）。

## 评分规则

各指标单独计分，不合成总分：Judge 结果判定（题）、useful/harmful 召回（正例资产标签）；Manager 应选命中（选择要求）、有害避开（有害候选）；Worker 动作遵循（动作规则）、正确交付（题）。资产贡献题里，一题有多条记忆都点名了被调用操作时，Manager 选中其中任一条即算命中；Judge 题和 Manager 候选里插入的无关记忆只用来干扰，不计分。

评分测的是决策，不是输出格式。截断的 JSON 补齐后解析，Python 字面量照常读取，答案包在 `output_schema` 等字段里也能取出，反引号包裹、整段 base64、坏 JSON 后跟完整答案块也能读出，只用文字写出唯一结论（如 `outcome: failure`）也计入；照抄格式说明或模板占位符的回答不算作答。Manager 可用候选在题面上显示的工具名或技能名指代它（同类内唯一时）。Worker 参数忽略换行符差异、行尾空格和首尾空行；交付时原样交上整条观察、多或少包一层单键对象或单元素列表、`1/4` 与 `0.25` 这类写法差异都算同一结果，内容不同仍算错。包装里的来源名、`observation_id`、请求参数、JSON 字符串形式的结果，以及把来源写成 `submit` 或被转发的操作名（如 `notes_list`），仅在某条成功回放的公开观察能逐项对上这些字段并且内容完整一致时展开。

工具回放对冻结请求的嵌套参数做完整匹配；评分中的必需动作仍按声明的参数子集检查。同一请求对应多个不同记录时，错误响应列出公开的 `record_ids`，模型可用可选参数 `record_id` 明确选择，选择过程保存在原始 actions 中。

本地 Qwen profile 的 Judge/Manager 默认通过函数调用提交答案（约束解码，避免照抄格式说明），回答为空时关闭思考重问一次；其他模型保持原方式，可用 `--answer-mode tool` 切换。

Judge 和 Manager 的回答先按公开题面做协议规范化：恢复答案包装、等价字段、单项列表、重复项和唯一可解析的资产引用，不读取 GT，原始回答不改，每次修复记录在逐题的 `protocol_normalization` 中。无法恢复的决策移出对应分母并报告覆盖率；明确提交的空列表、错误资产类型、超预算和错误结论照常计分。Worker 的 PAST 服务包装只在与公开请求唯一、完整匹配时恢复，参数值和提交结果不改。

## 构建与审计

考卷已冻结，直接使用即可，不需要重建。它由三部分合成：`data/build_inputs/base_cases.json`（Worker 局部检索题，其中的旧 ScienceWorld 350 题合卷时跳过；已按 `screening_exclusions.json` 剔除可从公开输入还原答案的题）、任务级 Judge 题和资产贡献题。

```bash
python agent-benchmark/extraction/build_native_task_judge.py --dry-run   # 只看题池统计
python agent-benchmark/extraction/build_native_task_judge.py
python agent-benchmark/extraction/build_scienceworld_task_judge.py
python agent-benchmark/extraction/build_asset_contribution.py --dry-run
python agent-benchmark/extraction/build_asset_contribution.py
python agent-benchmark/extraction/build_trace_manifest.py --benchmark
python agent-benchmark/extraction/validate_dataset.py \
  agent-benchmark/data/manifests/agent_benchmark.json --output /tmp/audit.json
```

构建脚本拒绝覆盖已有输出，要重建先手动移走旧文件。

任务级 Judge 题：每题是一整条运行，题面为任务、工具调用与观察、agent 最终回答，删除运行 ID、评分字段、Judge 自己的判定、重试反馈和"评分读取何处"的环境提示，memory 检索结果隐藏，长轨迹保留首尾并注明省略步数。标签取原生评测器：AppWorld 数据库测试、LifelongAgentBench 离线评分、SkillFlow/SkillsBench 测试（部分得分算失败）；PAST 满分为成功、低于 0.5 为失败，中间丢弃。只用第一次尝试；剔除评测不可用、计时敏感、已知评分缺陷、参考解也过不了的任务族、以及读取过基准或框架内部文件的轨迹；不复用局部检索题用过的轨迹。每个原任务一题，来源内按层（难度、子集或任务族）成功/失败各半。

资产贡献题：每题对应一个录下的子任务，每个原任务最多一题，Judge 与 Manager 优先用不同任务。Judge 题按线上资产评判的样子重建：完整子任务轨迹（每条观察截到 4,000 字符）、当时注入的记忆与技能、调用过的工具，提问用 Ouroboros 线上的 `JUDGE_SUBTASK_ASSETS_SYSTEM` 原文，不给 GT 和评测结果；AppWorld、PAST 题另随机插入一条无关记忆作干扰（不计分；LifelongAgentBench 的任务只用 `query_kg`，找不到能确定无关的记忆）。Manager 题按线上选择的样子重建：只看子任务描述，用 `DELIVER_CURATION_SYSTEM` 原文提问，候选为当时注入的记忆，AppWorld、PAST 题再加三条无关记忆作干扰（不计分），打乱顺序；记忆预算为 1 条，超出预算整题判错。标签只来自 `extraction/asset_contribution_rules.py`，不读取任何历史 Judge 判定；审计会从源轨迹重新推导每条标签。

ScienceWorld 并入任务级：`build_scienceworld_task_judge.py` 取旧 350 题（`trace_exams_v5/`）里全部 27 道非满分题标为失败（部分完成算失败），再按任务类型各配同样数量的满分题标为成功，优先选其他录下运行常丢分的题；题面原样复制，旧答卷照常可评。答 partial 的计为判失败。

审计检查 schema、公开输入与 oracle 哈希、机制证据、历史时间截断、原生标签与题面可从源文件复现，以及公开输入中的禁用字段。`errors` 必须为空；`complete=false` 只表示某个子清单不覆盖全部角色和来源。

## 主要产物

| 位置 | 内容 |
| --- | --- |
| `data/manifests/agent_benchmark.json` | 考卷；`agent_benchmark_<role>.json` 为分角色清单 |
| `data/build_inputs/` | 合成考卷用的底卷与筛查排除记录，不单独测评 |
| `data/<source>/trace_exams_v1/`、`trace_exams_v3/` | Worker 局部检索题的公开输入、fixture 与隐藏 GT（目录名是建题批次，不是考卷版本） |
| `data/native_task_judge_v1/` | 任务级 Judge 题 |
| `data/asset_contribution_v1/` | 资产贡献 Judge、Manager 题 |
| `data/scienceworld/task_judge_v1/` | ScienceWorld 任务级 Judge 题（54 题） |
| `data/scienceworld/trace_exams_v5/`、`source_pool/` | 旧 ScienceWorld 350 题与候选池，只作建题来源 |
| `reports/<model>/` | 各模型逐题答卷，与考卷题目一一对应 |
| `reports/<model>_score.json` | 各模型评分 |

## 回归验证

```bash
LITELLM_LOCAL_MODEL_COST_MAP=true python -m pytest agent-benchmark/tests -q
```

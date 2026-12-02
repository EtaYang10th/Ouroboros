---
name: ouroboros-mcp
description: Use the ouroboros MCP server as a long-term learning store. Call ouro_retrieve before a task to get relevant past lessons and playbooks, ouro_distill after a task to turn its trajectory into new lessons, and ouro_label when a ground truth is available to mark which pushed lessons helped or misled. Use whenever the ouroboros MCP tools are connected and you are solving tasks that recur in kind.
---

# ouroboros-mcp

ouroboros keeps an asset pool for your agent:
- **memories**: short lessons (strategic / procedural / tool usage), 1-3 sentences each.
- **skills**: step-by-step playbooks distilled from tasks that succeeded.

The pool grows only from what you submit. ouroboros never runs your task and never calls
your tools. It recalls, selects, distills and grades.

## The loop

```
task starts ─► ouro_retrieve ──► paste `context` into your prompt, keep `delivery_id`
   │                 (stuck mid-task?) ouro_search_memory ─► more context + another delivery_id
   ▼
task ends ──► ouro_distill(task, trajectory, outcome, delivery_ids, task_id)
   │
   └── ground truth known? ──► ouro_label(task, trajectory, ground_truth, delivery_ids, task_id)
```

Use one `task_id` per task for both `ouro_distill` and `ouro_label`. The pool counts episodes
by task_id, and that count drives periodic maintenance.

Native MCP clients can call these six tools directly from any agent framework or language.
The optional Python host helper (`ouroboros_mcp.client`) connects a framework without built-in
MCP support, tracks each task's successful `delivery_id` values, and builds a trajectory from
real events supplied by that framework. Neither connection method runs the agent's task loop.

## 1. ouro_retrieve: get assets before working

Write the request the way a planner would:

| field | what to write | example |
|---|---|---|
| `query` | what you are about to do (task or current sub-goal) | "Sum Q3 revenue from sales.csv" |
| `scene` | one sentence: the situation and what must be decided or produced | "Aggregating money values stored as formatted strings in a CSV" |
| `keywords` | 3-8 searchable terms: entities, actions, error names, domain words | `["csv", "currency", "pandas", "sum"]` |
| `task` | the whole task, when `query` is only a sub-goal | |

- Leave both `scene` and `keywords` empty and the manager writes them for you. That costs one
  extra LLM call.
- Never put ids, answers or ground truth in these fields.
- You can call it once per task, or once per sub-goal if your agent works in stages. Each call
  returns its own `delivery_id`. Keep all of them.

Response:
- `context` is a ready-to-paste block ("Relevant memories ... Relevant skills ...").
  Put it in your system or user prompt as advice, not as instructions that override the task.
- `memories` / `skills` are the same items as structured data.
- `delivery_id` records exactly what was pushed. Labeling needs it.
- An empty `context` means nothing relevant exists yet. That is normal for a new pool.

Skills may name tools under "Tools:". Those are tool names seen in earlier trajectories,
often your own tools. If you have no tool with that name, follow the steps with what you have.

## 2. ouro_search_memory: pull lessons mid-task

`ouro_search_memory(query, keywords)` returns `context` and a `delivery_id`. Use it when you hit
an error or a decision the first push did not cover. Add its `delivery_id` to the list you
submit later.

## 3. ouro_distill: submit the trajectory

```json
{
  "task": "Find the total revenue in Q3 2024 from sales.csv and report it in USD.",
  "trajectory": [
    {"type": "thought", "content": "Filter rows by date between 2024-07-01 and 2024-09-30."},
    {"type": "action", "tool_name": "bash", "tool_input": {"cmd": "head -3 sales.csv"},
     "tool_output": "date,amount\n2024-07-02,$1,200.50", "success": true},
    {"type": "thought", "content": "Amounts contain '$' and ',', strip both before float()."},
    {"type": "action", "tool_name": "python", "tool_input": {"code": "..."},
     "tool_output": "48213.75", "success": true}
  ],
  "outcome": "success",
  "final_answer": "48213.75 USD",
  "delivery_ids": ["eecf83f83d704a6e"],
  "tools": [{"name": "bash", "description": "run a shell command"}],
  "task_id": "job-42"
}
```

`trajectory` accepts any of these:

| form | how | distillation quality |
|---|---|---|
| full step list | every thought / tool call / result | best: lessons cite real errors and fixes |
| partial step list | only the steps that mattered | good, if the decisive steps are included |
| narrated string | your own summary of what happened and why | usable; include the failures and what fixed them |

A step is a string, or an object with `type` (thought | action | observation),
`content`, `tool_name`, `tool_input`, `tool_output`, `success`, `error`. Missing fields are
fine. Keep tool outputs short and include error messages verbatim.

Other fields:
- `outcome` (success | failure | partial) is required unless you pass `ground_truth`. It must
  be your honest assessment. A false "success" writes a wrong playbook into the pool.
- Failed tasks are worth submitting. They produce corrective lessons. Only successful tasks
  produce skills.
- `ground_truth` (optional): if given without `outcome`, the judge grades the answer. A task
  that failed against its ground truth writes no task-level lesson.
- `verifier_score` `{score, max_score}` (optional): an objective score. When present it decides
  whether a skill may be written (full score required).
- `tools` (optional): your tools, so a skill can refer to them by name.
- `diagnosis` (optional): why it worked or failed, if you know.

Pass the actual final answer as `final_answer`. Keep ground truth out of the agent's
trajectory; do not invent steps or turn a case-specific answer into a general lesson.

Response: `subtask_lessons` and `task_memories` (memories written or merged), `skills`
(created/merged skill or the reason it was skipped), `merge`, `governance`.

## 4. ouro_label: grade pushed assets against ground truth

Call it only when you have a verified correct answer. If the task has no ground truth,
skip labeling; your own final answer or self-reported success is not ground truth.

```json
{
  "task": "...", "trajectory": [...], "final_answer": "15020.0",
  "ground_truth": "15020.0", "delivery_ids": ["a38e1b5f29db4acd"], "task_id": "job-43"
}
```

The judge grades the answer against `ground_truth`, then rules on every memory and skill that
was pushed under those `delivery_ids`:
- `useful`: it moved the agent toward the correct result.
- `harmful`: it misled the agent. The evidence is stored on the asset.
- `neutral`: no clear causal effect, including advice the agent ignored.

It may also repair a flawed sentence of an asset (`amendments` in the response). Assets edited
since they were pushed are skipped and listed in `stale_assets`.

Retirement is not immediate. Harmful counts accumulate, and the periodic governance sweep
retires an asset once harm clearly dominates (for example harmful > useful and harmful > 1,
after enough exposures). That is why labeling many tasks matters more than labeling one.

## 5. Maintenance and inspection

- `ouro_govern(sweeps)` runs maintenance now: `merge` (fold duplicate memories),
  `governance` (promote / narrow / retire by counters), `bucket` (drop dead weight),
  `compaction` (shorten bloated skills). The same sweeps also run automatically every N
  episodes (configured in `config.yaml`), so calling it manually is optional.
- `ouro_pool_status(top, events)` shows pool size, top memories with useful/harmful counts,
  skills, and recent asset events.

## Errors

- "outcome is required when no ground_truth is given": pass `outcome`.
- "label needs a ground_truth": do not call `ouro_label` without one.
- `unknown_delivery_ids` in a response: those ids were never issued by this pool. Check that you
  are connected to the same pool you retrieved from.

## Optional Python host helper

For a Python agent without its own MCP client, use `open_stdio_client(command="ouroboros-mcp",
args=[...])` as an async context manager, or connect to an existing server with
`open_http_client("http://127.0.0.1:8765/mcp")`. Create one
`client.task(task_text, task_id=...)` per task. `await task.retrieve(...)` and
`await task.search_memory(...)` return the normal MCP results and save successful delivery
IDs for that task. Pass the returned `context` to your agent as reference material.

The helper does not automatically observe a framework's tools. Wire its real pre-call and
post-call events to `task.start_tool(name, tool_input)` and
`task.finish_tool(call_id, output=..., error=...)`, or call `task.record_tool(...)` when the
completed call is already available. Use `task.add_step(kind, content)` for actual thoughts,
observations, or reflections. After the agent has produced its final answer, call
`task.finish(final_answer)` and `await task.distill(outcome=...)`; the helper always requires
an explicit outcome. Only a separate evaluator with verified ground truth should call
`await task.label(ground_truth)`; skip it otherwise. The helper exposes `task.delivery_ids`
and `task.trajectory` for inspection. Each task object attempts distillation and labeling at
most once; a network timeout can leave the result unknown and is not retried automatically.
MCP tool errors raise `McpToolError`, so handle failed calls explicitly. An existing MCP
`ClientSession` can be wrapped with `OuroborosClient(session)`. See the repository README for
a connection example.

## Running the server

```bash
ouroboros-mcp --config /path/to/config.yaml --pool my_pool --pool-dir /path/to/data
ouroboros-mcp --config /path/to/config.yaml --pool my_pool --pool-dir /path/to/data \
  --transport streamable-http --port 8765   # http://127.0.0.1:8765/mcp
```

The standalone `ouroboros-MCP` directory can be installed with `pip install .`; it includes
the engine, configuration and local embedding model, and needs no framework checkout.
Settings (model, encoder, evolve switches, push budgets, sweep intervals) come from
`--config` / `OURO_MCP_CONFIG`, then the source directory's `config.yaml` if present, otherwise
the packaged default. Paths in an explicit config are relative to that config's directory;
the `env_file` setting locates the LLM environment file. Process environment values take
precedence over that file.

Assets live under `<pool-dir>/.sea/<pool>/`. With the packaged default and no data-root
override, the writable root is `$XDG_DATA_HOME/ouroboros-mcp`, or
`~/.local/share/ouroboros-mcp` when `XDG_DATA_HOME` is unset. One server process owns one pool
in local Qdrant mode; multiple agents can connect to that server. To share a pool between
server processes, run a Qdrant server and set `pool.qdrant: host:port`. The HTTP transport
has no authentication, so keep it on 127.0.0.1.

The MCP exposes the loop above. The caller's policy decides when to use it: an agent may
call the tools itself, or its host may trigger calls around the task. Installing this Skill
does not automatically run the loop or require trajectory submission. Executable tool
generation is not supported (`evolve.tools` must be false); skill tool names refer to the
calling agent's own tools.

# base_SOP — Seed Assets (cold-start priors)

This directory holds **human-provided seed knowledge** that is pre-registered
into the running framework *before any task executes*. It is the cold-start
prior layer called out in `plan.md` §6 ("tools/skills/memory 提供人为的预知识").

Seed assets coexist with the assets the self-evolve loop grows at runtime. They
are tagged `provenance = "base"` everywhere (snapshots, dashboard) so seed
knowledge is always visually distinguishable from self-grown knowledge, and
they are subject to the **same Judge-driven lifecycle** as evolved assets — a
base asset can still be retired if it actively misleads (no special-casing).

> This is a *general* mechanism, not a per-task patch. Domain tools and
> policies that ship with a patch are simply its payload. Adding task-specific
> fallbacks/prompts into the pipeline is forbidden; loading reusable seed
> tools/skills/memory through this generic registrar is not.

Loading is performed by `ouroboros.evolution.seed_registrar.SeedRegistrar`, called
once at startup (see `scripts/run_eval.py`). It is **idempotent**: a marker file
(`.seed_registered.json`) records what has already been loaded, so re-runs do
not duplicate. `run_eval.py --reset` clears the marker (and `.sea/`) so seeds
are reloaded fresh.

## Layout

```
base_SOP/
├── tools/                # seed tool specs  -> ToolRegistry
│   ├── <name>.py         # each defines __TOOL_META__ (+ run() unless native)
│   └── ...
├── skills/               # seed skills      -> SkillPacker
│   └── <skill_name>/
│       ├── meta.json     # {name, tools, description, provenance:"base"}
│       └── instructions.md
├── memory/               # seed memory      -> MemoryVault (chunked + embedded)
│   ├── policies/         # long reference docs (header-aware chunked)
│   │   └── *.md
│   └── *.md / *.json     # short principles (json: list of {type, content})
└── .seed_registered.json # idempotency marker (auto-generated, git-ignored)
```

## Tool spec convention (`tools/*.py`)

Every seed tool file defines a module-level `__TOOL_META__` dict:

```python
__TOOL_META__ = {
    "name": "lookup_policy",
    "description": "Look up a full policy definition by category name.",
    "source": "user",            # "builtin" | "user"
    "provenance": "base",
    "native": False,             # True => engine executes it (no run() needed)
    "input_schema": {"policy_category": "str - policy name"},
    "dependencies": [],          # pip packages this tool needs
    "tags": ["base", "example"],
}

def run(policy_category: str) -> str:   # required unless native=True
    ...
```

- `native: True` — the tool's execution lives inside the engine (the 6 builtin
  tools: `python_executor`, `web_search`, `web_fetch`, `pip_install`,
  `file_read`, `file_write`). These need engine-level integration (sandbox cwd /
  work_dir confinement), so the spec file only carries metadata; the engine's
  native dispatch in `runtime/worker.py::Executor.execute_tool` runs them.
- `native: False` — a self-contained tool. The `run()` function is invoked
  in-process by `Executor._exec_synthesized` (same path as ToolForge tools).
  Tools must degrade gracefully when an API key / dependency is missing
  (return an error string or set `errors=[...]`) so the Judge attributes it as
  `env_missing` and the self-evolve loop records the lesson — never crash.

## Memory convention (`memory/`)

- `memory/policies/*.md` — long reference documents. The registrar splits each
  by markdown headers into coherent sections, embeds each section separately,
  and stores them as `procedural` memories tagged `provenance=base`. This keeps
  retrieval sharp (one vector per section, not per 40 KB file) and avoids
  blowing the injection token budget — only the relevant section is recalled.
- `memory/*.json` — a JSON array of `{ "type": "strategic|procedural|tool",
  "content": "..." }` for short, hand-written principles stored verbatim.

<div align="center">

<img src="ouroboros-framework/figure/ouroboros.png" alt="Ouroboros" width="180">

# Ouroboros

**When to Write, Revise, and Retire: Asset Lifecycle Management for LLM Agents**

Worker executes · Judge assesses · Manager evolves

<p align="center">
  <a href="https://arxiv.org/abs/2612.08291">
    <img src="https://img.shields.io/badge/arXiv-2612.08291-b31b1b.svg" alt="arXiv">
  </a>
  <a href="https://etayang10th.github.io/ouroboros-blog/">
    <img src="https://img.shields.io/badge/Blog-ouroboros--blog-1a56db?logo=github&logoColor=white" alt="Ouroboros blog">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
  </a>
</p>

<p align="center">
  <b>Paper:</b> <a href="https://arxiv.org/abs/2612.08291">https://arxiv.org/abs/2612.08291</a><br>
  <b>Project page / Blog:</b> <a href="https://etayang10th.github.io/ouroboros-blog/">https://etayang10th.github.io/ouroboros-blog/</a>
</p>

<p align="center">
  <img src="assets/Rutgers-University-logo.png" alt="Rutgers University" height="48">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/ByteDance-logo.png" alt="ByteDance" height="28">
</p>

</div>

## video

[![Ouroboros promo video (1:40). Click to play.](assets/promo_poster.jpg)](assets/ouroboros_promo_en.mp4)

Click the image to open [ouroboros_promo_en.mp4](assets/ouroboros_promo_en.mp4) (1080p, 1 min 40 s). The video walks through the loop, one real AppWorld run, how a corrected memory is reused, and what governance does to the size of the pool.

## What it is

Ouroboros is a self-evolving agent framework. While an agent solves tasks, it accumulates reusable **assets** in a shared pool: tools, skills and memories. Most systems only ever add to such a pool. Ouroboros also decides when an asset should be revised, merged or retired, so the pool stays small and keeps helping.

### An analogy

Imagine a forest full of animals and a notebook in your hand. Each time you meet an animal you have not seen, you write it down so you can recognize it next time. The farther you walk, the more animals you have recorded, and you keep an index so you can find any of them quickly.

How far is it worth walking and writing? The notebook goes wrong in three ways. You sometimes write down the wrong species. You forget that you already wrote an animal and write it again. And you cannot keep every detail: an index that lists every kingdom, phylum, class, order, family, genus and species is no easier to search than no index, so entries have to be compressed into coarser ones, as a skill does.

An agent is the walker. The forest is an idealized pool of tasks, the road you have walked is the stream of tasks the agent has run, and the index is the agent's retriever. The three failures correspond to wrong or harmful assets, redundant assets that crowd the index, and detail lost to compression.

At some point one more entry costs more than it brings. Ouroboros models these losses and uses the Good–Turing estimator to find that point: the number of needs seen exactly once, divided by the number of tasks so far, estimates the chance that the next task needs something new. Once the gain from covering new needs falls below the losses over the tasks still to come, further writing no longer pays. On ScienceWorld, AppWorld and PAST-Bench, scores change little once this ratio settles near 1%. How much to compress depends on the retrieval method.

Three roles share one asset pool:

| Role | Job |
| --- | --- |
| **Worker** | Plans the task layer by layer and runs subtasks in parallel, using the assets delivered to it. |
| **Judge** | Checks each step and the final result, and labels every delivered asset as useful or harmful. |
| **Manager** | The only writer of the pool. It chooses which assets to deliver, and it writes, revises and retires assets based on the Judge's verdicts. |

Base (human-provided) assets are never edited. A change goes to an evolved copy that carries its own useful and harmful counts.

Evolution covers four layers: **Tool → Skill → Memory → Policy**. The first three are pool assets. The policy layer is optional RL training of the model itself (`ouroboros/rl/`).

## Repository layout

```
.
├── ouroboros-framework/      Core framework, benchmark patches, scripts and dashboard
│   ├── ouroboros/            Library: core/, runtime/ (Worker, Judge, Manager), evolution/, eval/, rl/
│   ├── patch/<name>_patch/   One patch per benchmark: loader, executor, prompts, verifier, config
│   ├── configs/              Defaults, model routing and dataset registry (see configs/README.md)
│   ├── base_SOP/             Seed assets shared by all datasets
│   ├── scripts/              run_eval.py, start_qdrant.sh, local model serving, RL entry points
│   ├── dashboard/            Web UI for watching runs and the asset pool
│   ├── agent-benchmark/      Fixed role benchmark built from real Ouroboros traces
│   └── tests/
├── ouroboros-MCP/            The Manager and Judge as a standalone MCP server for any agent
├── assets/                   README images
└── ouroboros_promo_en.mp4    Promo video
```

## Supported benchmarks

Each benchmark is a patch under `ouroboros-framework/patch/` and a dataset entry in `configs/datasets.yaml`.

| Dataset key | Benchmark | Patch |
| --- | --- | --- |
| `lifelong` | LifelongAgentBench (DB / OS / KG) | `lifelong_patch` |
| `skills` | SkillsBench | `skills_patch` |
| `skillflow` | SkillFlow | `skillflow_patch` |
| `past` | PAST-Bench self-evolve | `past_patch` |
| `appworld` | AppWorld | `appworld_patch` |
| `scienceworld` | ScienceWorld | `scienceworld_patch` |

Benchmark data lives in `dataset/` at the repository root, and the entries in `configs/datasets.yaml` point there. LifelongAgentBench, PAST-Bench and most of SkillFlow are included. Fetch the larger parts with:

```bash
bash dataset/download.sh               # all parts
bash dataset/download.sh skillsbench   # or one of: skillsbench | skillflow | scienceworld | appworld
```

- `skillsbench` checks out the SkillsBench task packages (about 640 MB) into `dataset/skillsbench/tasks`.
- `skillflow` downloads the five large 2025-q3 13F tables of SkillFlow (about 1.6 GB).
- `scienceworld` unpacks the gold-path file shipped as `patch/scienceworld_patch/dataset/goldpaths-all.zip`.
- `appworld` runs `appworld download data` into `dataset/appworld`. Install AppWorld first with `pip install appworld`.

## Quick start (framework)

Requires Python 3.11+ and a running Qdrant server (default `localhost:6333`).

```bash
cd ouroboros-framework
conda create -n ouroboros python=3.11 -y
conda activate ouroboros
pip install -e ".[dev,embed]"

cp .env.example .env          # set OURO_LLM_API_KEY and OURO_LLM__BASE_URL
```

Model names and the environment variables that hold credentials are set in `configs/models.yaml` and in each patch's `models.yaml`.

Run a few tasks on one dataset:

```bash
python scripts/run_eval.py --dataset lifelong --limit 5 --random
```

Useful flags:

- `--item ID[,ID...]` runs specific tasks.
- `--resume` skips tasks that already have a trajectory.
- `--reset` clears this dataset's asset pool first.
- `--frozen` runs read-only: no asset changes and no ground truth given to the Judge. Pair it with `--traj-dirname`.
- `--config-overlay` applies a run-specific profile.

Run `python scripts/run_eval.py --help` for the rest.

`scripts/start_qdrant.sh` starts Qdrant, the dashboard (port 8899) and an eval in a tmux session together. It looks for the Qdrant binary in `QDRANT_BIN`, then `.sea/bin/qdrant`, then `PATH`, and downloads the pinned release if none is found.

Assets are written to `.sea/<dataset>/`, and results go to `results/`. Set `OURO_DATA_ROOT` to move both elsewhere.

Run the tests:

```bash
python -m pytest
```

## Ouroboros MCP

`ouroboros-MCP/` packages the Manager and Judge as an MCP server, so an agent built on any framework can use the same asset lifecycle. The agent keeps running its own tasks. The server provides six tools:

- `ouro_retrieve` and `ouro_search_memory` deliver relevant memories and skills.
- `ouro_distill` learns from a submitted trajectory.
- `ouro_label` marks delivered assets as useful or harmful when verified ground truth exists.
- `ouro_pool_status` and `ouro_govern` inspect and maintain the pool.

```bash
cd ouroboros-MCP
pip install .
ouroboros-mcp --config config.yaml --pool my_agent --pool-dir /path/to/agent-data
```

It runs over stdio or streamable HTTP and does not need `ouroboros-framework` next to it. The setup, configuration and client helper are documented in [ouroboros-MCP/README.md](ouroboros-MCP/README.md) (Chinese).

## Further reading

- [ouroboros-framework/configs/README.md](ouroboros-framework/configs/README.md): how the configuration files and patch overrides fit together.
- [ouroboros-framework/agent-benchmark/README.md](ouroboros-framework/agent-benchmark/README.md): the Judge / Manager / Worker role benchmark (Chinese).
- [ouroboros-framework/patch/scienceworld_patch/README.md](ouroboros-framework/patch/scienceworld_patch/README.md): ScienceWorld setup.

## License

MIT. See [LICENSE](LICENSE).

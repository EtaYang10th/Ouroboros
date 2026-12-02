# ScienceWorld

This patch uses the native Ouroboros Worker, Judge and Manager. The task-owned
Executor loads the requested ScienceWorld task and variation, serializes access
to its JVM, and resets the simulation before a whole-task retry. Configuration,
tools, scoring and data loading live here; the shared dataset registry contains
only the patch entry point.

The loader reads each variation's official `fold` from `dataset/goldpaths-all.json`.
`--limit` counts individual variations. Reference actions and observations are
excluded from the task context. Environment validation generates reference paths
with the installed JVM, since the bundled historical paths use older action names.

From the framework directory:

```bash
conda activate ouroboros
python -m patch.scienceworld_patch.run_evaluation preflight --limit 3
python -m pytest patch/scienceworld_patch -q
```

Preflight registers the actual native tool and replays current JVM reference actions in the
real simulator. It makes no model calls and keeps all temporary files in `/tmp`.
An environment or registration failure stops a run before LLM clients are created.
The automatic startup probe chooses a task from the selected fold and generates
its reference actions in a temporary simulator. This does not change the
experiment's selected tasks or expose reference actions to the model.

The two experiment arms use the same selection, simulator and execution budget:

```bash
python -m patch.scienceworld_patch.run_evaluation run --arm evolution --limit 10 --random --seed 0
python -m patch.scienceworld_patch.run_evaluation run --arm baseline --limit 10 --random --seed 0
```

The default cross-task concurrency is four, with one serial subtask per simulation.
Each subtask has at most 100 model turns. The native action/time budget remains
200; step attempts and JVM moves are separate counters. Use `--concurrency 1`
when the exact order of online asset accumulation matters.

`evolution` enables the native asset lifecycle. `baseline` runs with `--frozen`,
zero memory and skill delivery, and no evolved tools. Both retain the simulator
action tool and the framework's execution capabilities. File assets, vector
storage and results are isolated under `runs/evolution/` and `runs/baseline/`;
`--data-root` can select a different location. An existing baseline root containing
evolved tools is rejected.

The simulator wrapper reports scores on `[-100, 100]`, with `100` indicating
success and `-100` indicating terminal failure. Its underlying JVM reports
`[-1, 1]`; these scales must not be mixed. Native scores, including partial
scores, are recorded in tool output. Judge outcomes are separate from native
benchmark success. Both arms use the simulator's publicly observable score as
the objective grade; the frozen arm still forbids asset evolution. Metrics are
also collected afterwards from native evidence in the saved trajectories.
At each subtask boundary, the asset-inspection Judge receives the latest native
score, completion flags and stop reason from recorded tool output. Missing,
invalid or conflicting evidence is reported as a verifier error. The feedback
does not contain reference actions; a score does not establish an unobserved
failure mechanism or validate an unexecuted remedy.
Each run writes `results/scienceworld/native_metrics.json` under its arm's data
root. The summary includes every selected item, excludes stale trajectories and
fails explicitly if native evidence is missing or the simulator reports an error.

The installed `scienceworld` package and Java runtime are required. The patch
does not download data or install dependencies during evaluation.
The task-owned SDK wrapper closes idempotently so the SDK's destructor does not
repeat gateway shutdown after explicit task cleanup.

Memory distillation reads all actual simulator tool inputs and outputs, including
the final native score and stop reason, and keeps observed failure lessons scoped
to their conditions. Prose answers are not simulator evidence. With the current
single terminal subtask, the shared Manager disables skill packing and tool forging;
this setup evolves memories but creates no new skills or tools.
When the model-turn budget expires, the Executor produces a local native-state
summary with `model_step_limit`, without an extra model request. This does not
mark the simulator as complete.

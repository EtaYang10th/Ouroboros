# Configuration map

The files in this directory define framework defaults and dataset registration.
Dataset-specific runtime choices live beside each patch, under
`patch/<name>_patch/`. Keep experimental overrides in an explicitly named
overlay so the base config remains a stable reference.

| File | Role |
| --- | --- |
| `default.yaml` | Shared runtime, worker, judge, manager and store defaults. |
| `models.yaml` | Shared model routing and embedding defaults. Credentials come from environment variables. |
| `datasets.yaml` | Dataset names, input locations, loaders and patch selection. A dataset name also selects its `.sea` asset pool. |
| `rl.yaml` | Shared RL training defaults. |
| `canary_combos.yaml` | Framework-wide canary profiles and acceptance rules. |
| `patch/<name>_patch/config.yaml` | Domain runtime overrides and dashboard defaults. |
| `patch/<name>_patch/models.yaml` | Domain model routing overrides. |
| `patch/<name>_patch/overlay_*.yaml` | Explicit, run-specific profiles passed with `--config-overlay`. |
| `patch/<name>_patch/canary.yaml` | Domain canary protocol. It is documentation, not a runtime input. |

Settings environment overrides use `SEA_` and nested names such as
`SEA_WORKER__PLANNER__TEMPERATURE`. Model credentials are separate; the default
credential variable is `OURO_LLM_API_KEY`. `OURO_DATA_ROOT` relocates runtime
products (`.sea/` and `results/`) without moving code or configuration.

When changing a value, check the patch override and any overlay that can
replace it. Keep domain measurements and tuning decisions beside that patch.

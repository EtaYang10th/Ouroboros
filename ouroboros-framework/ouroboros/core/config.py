"""Configuration management using Pydantic Settings.

Loads from YAML files with environment variable overrides.
Settings overrides use the SEA_ prefix; model credentials use OURO_LLM_API_KEY.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Literal, Optional, get_args

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, EnvSettingsSource

logger = logging.getLogger(__name__)


# Resolve config directory relative to this file.
# Layout: <root>/ouroboros/core/config.py  ->  <root>/configs
_CONFIG_DIR = Path(__file__).resolve().parent.parent.parent / "configs"
# Framework root (holds configs/, ouroboros/, base_SOP/, and — by default — the
# runtime data dirs .sea/ and results/).
_FRAMEWORK_ROOT = _CONFIG_DIR.parent


def get_data_root() -> Path:
    """Root dir for RUNTIME PRODUCTS that an online deployment must not let users
    pollute: the evolving assets (.sea/) and run outputs (results/).

    Controlled by the OURO_DATA_ROOT env var:
      - unset  -> the framework dir itself (local dev; behavior unchanged).
      - set    -> that dir (e.g. an online deployment points it at a `run_data`
                  dir so all reads/writes land there and never touch the dev tree).

    A relative OURO_DATA_ROOT is resolved against the PROJECT root (two levels
    above the framework dir, i.e. <project>/code/ouroboros-framework -> <project>),
    so `OURO_DATA_ROOT=run_data` maps to <project>/run_data.
    Code/config (configs/, prompts.py, base_SOP/) are NOT rooted here — they stay
    shared so every deployment uses one source of truth. The dir is created on
    demand by callers; this helper only resolves the path.
    """
    raw = os.environ.get("OURO_DATA_ROOT", "").strip()
    if not raw:
        return _FRAMEWORK_ROOT
    p = Path(raw).expanduser()
    if not p.is_absolute():
        # Relative paths resolve against the project root (<project>/code/ouroboros-framework),
        # so a value like `run_data` lands at <project>/run_data.
        p = (_FRAMEWORK_ROOT.parents[1] / p)
    return p.resolve()


def get_sea_dir(dataset_name: Optional[str] = None) -> Path:
    """Root dir for a dataset's FILE assets (tools/, skills/, seed markers,
    sweep_state.json).

    Assets are isolated per dataset so running e.g. ``lifelong`` never reads or
    overwrites the tool/skill/memory pool evolved for ``skills``. The layout is
    ``<data_root>/.sea/<dataset>/...`` — one ``.sea`` root with a per-dataset
    subtree (mirrors how ``results/<dataset>/`` is already split).

    ``dataset_name`` None/empty => the ``.sea`` root itself. This is used for
    GLOBAL, cross-dataset artifacts only: the shared Qdrant server storage dir
    (``.sea/qdrant_server/``) and server pid/log files. Per-dataset callers must
    always pass the dataset name.
    """
    root = get_data_root() / ".sea"
    if not dataset_name:
        return root
    return root / dataset_name


def get_log_root() -> Path:
    """The GLOBAL dashboard log root: ``<data_root>/results/log``.

    Holds cross-dataset artifacts that are NOT namespaced per dataset:
    ``ouroboros_state.json`` (the "which dataset last ran" pointer that the
    dashboard/chat fall back to) and ``uploads/`` (chat media, dataset-agnostic).
    Per-dataset navigation (the task grid + replay snapshots) lives under
    :func:`get_dataset_log_dir` instead, so different datasets never share one
    grid.
    """
    return get_data_root() / "results" / "log"


def get_dataset_log_dir(dataset_name: Optional[str] = None) -> Path:
    """Per-dataset dashboard log dir: ``<data_root>/results/log/<dataset>/``.

    This is where a dataset's navigation index (``ouroboros_index.json``) and
    per-task replay snapshots (``tasks/<slug>.json``) live, so each dataset gets
    its OWN dashboard grid — running ``lifelong`` never mixes into ``skills``'s
    task list. Mirrors how ``results/<dataset>/`` and ``.sea/<dataset>/`` are
    already split per dataset.

    ``dataset_name`` None/empty => the global log root itself (legacy layout);
    callers with a dataset must always pass it.
    """
    root = get_log_root()
    if not dataset_name:
        return root
    return root / dataset_name


def migrate_legacy_log_layout() -> Optional[str]:
    """One-time, idempotent migration of the legacy GLOBAL log layout into the
    per-dataset layout.

    Older runs wrote a single global ``results/log/ouroboros_index.json`` +
    ``results/log/tasks/`` shared by every dataset. Now each dataset owns
    ``results/log/<dataset>/{ouroboros_index.json,tasks/}``. This moves any
    legacy global index (and its tasks dir) into ``results/log/<dataset>/`` using
    the index's own top-level ``dataset`` field (defaulting to ``legacy`` when
    the index does not name one). No-op when there is no legacy global
    index (already migrated / fresh tree), so it is safe to call on every
    startup. Returns the dataset it migrated into, or None if nothing moved.
    """
    import shutil

    log_root = get_log_root()
    legacy_index = log_root / "ouroboros_index.json"
    legacy_tasks = log_root / "tasks"
    if not legacy_index.is_file():
        return None  # nothing legacy to move (already per-dataset or fresh)

    # Determine the destination dataset from the legacy index's own field.
    dataset = "legacy"
    try:
        payload = json.loads(legacy_index.read_text(encoding="utf-8"))
        dataset = str(payload.get("dataset") or "legacy").strip() or "legacy"
    except Exception:  # noqa: BLE001 — fall back to the generic legacy bucket
        pass

    dest_dir = log_root / dataset
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_index = dest_dir / "ouroboros_index.json"
    dest_tasks = dest_dir / "tasks"

    # Move the index (don't clobber an already-migrated per-dataset index).
    if not dest_index.exists():
        shutil.move(str(legacy_index), str(dest_index))
        logger.info(f"Migrated legacy log index -> {dest_index}")
    else:
        legacy_index.unlink()
        logger.info(f"Removed legacy log index (per-dataset already exists): {legacy_index}")

    # Move the tasks dir. If a per-dataset tasks/ already exists, merge files in.
    if legacy_tasks.is_dir():
        if not dest_tasks.exists():
            shutil.move(str(legacy_tasks), str(dest_tasks))
            logger.info(f"Migrated legacy tasks/ -> {dest_tasks}")
        else:
            for f in legacy_tasks.glob("*.json"):
                target = dest_tasks / f.name
                if not target.exists():
                    shutil.move(str(f), str(target))
            try:
                legacy_tasks.rmdir()  # only removes if now empty
            except OSError:
                pass
            logger.info(f"Merged legacy tasks/ into {dest_tasks}")
    return dataset


def get_qdrant_collection(base_collection: str, dataset_name: Optional[str] = None) -> str:
    """Namespace a Qdrant collection name by dataset.

    The single shared Qdrant server holds ONE storage dir, so per-dataset memory
    isolation is done by collection name: ``sea_memories`` -> ``sea_memories_<dataset>``.
    Running ``lifelong`` only ever touches ``*_lifelong`` collections; ``skills``
    only ``*_skills``. ``--reset --dataset X`` drops only X's collections.

    ``dataset_name`` None/empty => the base name unchanged (task-agnostic / global).
    """
    if not dataset_name:
        return base_collection
    return f"{base_collection}_{dataset_name}"


def _load_yaml(filename: str) -> dict[str, Any]:
    """Load a YAML config file from the configs directory."""
    path = _CONFIG_DIR / filename
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _load_json(filename: str) -> dict[str, Any]:
    """Load a JSON config file from the configs directory ({} if absent/empty)."""
    path = _CONFIG_DIR / filename
    if not path.exists():
        return {}
    try:
        with open(path) as f:
            return json.load(f) or {}
    except Exception as e:
        # A malformed tags file must never break startup — degrade to "no tags".
        logger.warning(f"Ignoring malformed config file {path}: {e}")
        return {}


class LLMConfig(BaseModel):
    """LLM provider configuration.

    `provider` selects the LiteLLM routing prefix:
      - "openai" (default): route as openai/<model> through LiteLLM's
        OpenAI-compatible client (base_url + /chat/completions). Used by
        apicursor-style proxies.
      - "azure": route as azure/<model> through LiteLLM's Azure client
        (base_url + /openai/deployments/<model>/chat/completions?api-version=).
        The modelhub crawl host also speaks this protocol, so Gemini is reached
        via the azure route with no custom transport code.

    `api_version` (azure only): the Azure api-version query param, e.g.
    "2024-03-01-preview".

    `thinking` (optional): Gemini-style reasoning control, passed through
    verbatim via the request's extra_body, e.g.
    {"include_thoughts": false, "budget_tokens": 1024}. Leave None to use the
    API's own default budget — thinking stays ENABLED either way (default 8192
    on gemini-2.5-pro-priority); this only CAPS it. NOTE: reasoning tokens are
    drawn from the same `max_tokens` budget as the visible answer, so keep
    max_tokens well above any thinking budget. (gemini-2.5-pro-priority does NOT
    support budget_tokens:0, i.e. thinking cannot be fully disabled on that line.)
    """

    provider: str
    # Qwen3.5-native thinking control. Qwen3.5 thinks by DEFAULT and does NOT
    # honor the /think /nothink soft switch; the only way to turn it off is the
    # request-time flag extra_body={"chat_template_kwargs":{"enable_thinking":
    # False}}. This is DISTINCT from the gemini-style `thinking` budget dict
    # below. None => inject nothing (native default: thinking ON for qwen, and
    # the field is never sent to non-qwen backends like the gemini gateway, so
    # that path is byte-for-byte unchanged). True/False => set the flag verbatim.
    # A per-call `enable_thinking=` kwarg to chat()/generate() overrides this.
    enable_thinking: Optional[bool] = None
    # Which reasoning-control dialect the BACKEND speaks. Callers always author
    # budgets in the gemini shape ({"budget_tokens": N}); LLMClient._adapt_thinking
    # translates at request time.
    #   "gemini" (default): forward extra_body={"thinking": {...}} verbatim.
    #   "ark": Ark has NO token-level cap and IGNORES budget_tokens silently (a
    #     256-token budget still spends ~900), so budgets are mapped to its coarse
    #     reasoning_effort tiers instead. Set this for the ark-i18n gateway.
    reasoning_dialect: str = "gemini"
    base_url: str = ""
    # Optional env var names. The values stay in .env / the process env; YAML
    # names only the variables to read, so role configs can point at different
    # credentials without committing secrets.
    api_key_env: str = "OURO_LLM_API_KEY"
    base_url_env: str = "OURO_LLM__BASE_URL"
    # api_key is the ONE field NOT sourced from yaml: it is a secret injected
    # from the environment (OURO_LLM_API_KEY) by from_yaml(). Keep a default so a
    # missing key doesn't crash config load (the LLM call will surface it).
    api_key: str = ""
    default_model: str
    temperature: float
    max_tokens: int
    timeout: int
    api_version: str
    thinking: Optional[dict]
    nonproductive_max_retries: int
    # Max attempts for a single LLM request on transport/exception failure
    # (exponential backoff between tries). Distinct from nonproductive_max_retries
    # (which re-requests valid-but-empty turns) and from the runtime replan
    # budgets (which re-run subtasks/tasks). This is the lowest-level network retry.
    max_retries: int
    # Application-level HARD deadline (seconds) for ONE streaming attempt: the
    # request + the ENTIRE stream consumption, wrapped in asyncio.wait_for. This
    # is the ONLY thing that saves us from a "half-dead" connection where the peer
    # half-closes the socket after the handshake and then sends no bytes — httpx's
    # `timeout` is a per-read deadline that never fires when NO read is pending, so
    # the coroutine hangs forever at zero CPU with the socket in CLOSE-WAIT (this
    # has stalled a run for over half a day). MUST be > `timeout`
    # so httpx's finer-grained read timeout handles the normal case first and this
    # only acts as a last-resort deadlock breaker. On timeout the attempt raises
    # asyncio.TimeoutError and is retried with backoff. None => derive as
    # int(timeout * 1.2) in the validator below (kept > timeout by construction).
    stream_hard_timeout: Optional[int] = None
    # Attempts reserved specifically for 429 / rate-limit rejections, spent on top
    # of `max_retries`. A QPM ceiling resets on a per-MINUTE boundary, so the
    # shared 1+2+4s backoff provably cannot outlast it; measured at 192 in-flight
    # requests, 33 exhausted the shared budget and became hard task failures that
    # would distort accuracy metrics. These attempts wait `rate_limit_base_wait`
    # seconds, doubling and jittered, so a burst de-synchronizes instead of all
    # callers retrying in lockstep.
    rate_limit_max_retries: int = 5
    rate_limit_base_wait: float = 15.0

    @model_validator(mode="after")
    def _resolve_env_refs(self) -> "LLMConfig":
        """Resolve api_key/base_url from the env var names stored in this config."""
        # Derive the streaming hard-deadline from the httpx read timeout when the
        # config does not set it explicitly, so it is ALWAYS strictly greater than
        # `timeout` (httpx handles the fine-grained case; this is the last-resort
        # deadlock breaker). 1.2x mirrors the "略大" guidance and needs no separate
        # tuning knob for the common case.
        if self.stream_hard_timeout is None:
            self.stream_hard_timeout = int(self.timeout * 1.2)
        if self.api_key_env:
            api_key = os.environ.get(self.api_key_env, "")
            if api_key:
                self.api_key = api_key
        if self.base_url_env:
            base_url = os.environ.get(self.base_url_env, "")
            if base_url:
                self.base_url = base_url
        return self


class RoleLLMConfig(LLMConfig):
    """LLM config override for a role, inheriting unspecified fields from llm."""


class EmbeddingConfig(BaseModel):
    """Embedding model configuration."""

    backend: str  # Only "local" (sentence-transformers) supported
    local_model: str
    dimensions: int


class VerifierConfig(BaseModel):
    """Objective task score fed to the Judge (see ouroboros.core.verifier).

    The Judge's asset rulings used to rest on the agent's own trajectory alone.
    This section decides whether the benchmark's deterministic scorer is run per
    episode and its SCALAR handed to the Judge as the authoritative signal. The
    expected answer is never passed — only the score and non-revealing metadata.

    ``enabled: false`` is the trajectory-only ABLATION and the shipped default,
    so no run changes behavior until it is turned on. Nothing here is specific to
    one agent configuration: a baseline arm gets the identical signal by setting
    the identical keys, which is what makes the comparison meaningful.
    """

    # Master switch. False => the Judge sees no score.
    enabled: bool = False
    # Whether a FROZEN/READ-ONLY run (--frozen) may still receive the reward.
    # False by design, not by preference: the score comes from a HELD-OUT verifier
    # that often hardcodes expected values, so feeding it back on a frozen run is
    # optimizing against the answer key. It would also contradict frozen_mode's own
    # behavior next door, which WITHHOLDS ground_truth from the Judge.
    allow_on_frozen: bool = False
    # Wall-clock ceiling for ONE item's scoring. Exceeding it is an ERROR (never
    # a zero). None => no ceiling (the scorer's own timeout governs).
    timeout_sec: Optional[float] = 900.0
    # Pass the NAMES of failed checks to the Judge. Off by default: a name like
    # `test_default_font_size` narrows the answer space by itself, so opting in is
    # a per-dataset judgement about that dataset's own check names.
    expose_failed_check_names: bool = False
    # Let the score override the Judge's task grade when the two disagree. The
    # score IS the benchmark's verdict, so on by default whenever a score exists;
    # False keeps the LLM grade as the recorded outcome while still showing the
    # score to the Judge (useful for measuring how often they disagree).
    override_task_grade: bool = True
    # ABANDON the task when the scorer could not produce a score (ERROR: crash,
    # timeout, no reward file) instead of spending the replan budget on it.
    #
    # Off by default, because whether this is right depends on what a replan
    # COSTS the dataset. It is on for SkillsBench: an attempt there is tens of
    # minutes of container work, and a replan is triggered by the Judge's own
    # verdict — which, with no score to anchor it, is the ~3x-optimistic signal
    # the anchor exists to correct. Retrying under a blind Judge burns the budget
    # on an item that will not be gradeable anyway. When on, the outcome is
    # recorded as FAILURE and labelled in the diagnosis so an offline reader can
    # tell an abandoned item from a wrong answer; it is NOT scored 0.
    abandon_on_verifier_error: bool = False


class JudgeConfig(BaseModel):
    """Judge role configuration.

    max_tokens=None means "use the model's own default" — important for
    reasoning models whose thinking alone can exceed a small cap. No input
    truncation is applied to the Judge; subtask-level inspection keeps the
    context naturally short.

    thinking_budget_tokens caps the per-call reasoning budget for the Judge's
    two LLM phases (subtask inspection + task grading), injected verbatim as
    extra_body={"thinking": {"budget_tokens": N}}. None => model default (no
    cap). gemini-2.5-pro-priority cannot go below 1024 and cannot be set to 0.
    """

    temperature: float
    max_tokens: Optional[int]
    thinking_budget_tokens: Optional[int] = None
    # Compact prompt views. False sends the full trajectory instead.
    compact_asset_evidence: bool = True
    # Characters of each injected skill's body shown to the Judge's asset pass.
    skill_body_chars: int = 4000
    compact_task_grade_evidence: bool = True
    # Run the asset pass on read-only/frozen runs too. On by default: a frozen
    # run does not evolve assets, but it still RECORDS the Judge's contribution
    # markers (with a frozen_* mirror), and this pass is the only thing that
    # produces them. False skips it, saving one LLM call per subtask.
    asset_pass_in_readonly: bool = True
    # Re-grade a COMPACT *success* on the full trajectory too, not just a compact
    # non-success. The compact view omits tool OUTPUT, which is where the
    # disconfirming evidence sits (build errors, non-zero exits), so re-checking
    # only non-successes makes the second look one-directional: a failure gets a
    # chance to become a success but never the reverse. False saves one LLM call
    # per compact success at the cost of that asymmetry.
    recheck_compact_success: bool = True


class PlannerConfig(BaseModel):
    """Planner role configuration (decompose + replan)."""

    temperature: float
    max_tokens: Optional[int]


class AggregatorConfig(BaseModel):
    """Task-level answer synthesis configuration.

    temperature=None means "reuse planner.temperature" — planner (decompose) and
    aggregator (synthesize) are both Worker generation steps, so they share ONE
    temperature knob (planner.temperature) instead of two near-identical values.
    """

    temperature: Optional[float] = None
    max_tokens: Optional[int]
    # When a plan has MULTIPLE terminal (sink) nodes, collapse the ruling set to
    # only the DEEPEST sink(s) — those at the end of the longest dependency
    # chain, i.e. the most-informed decision layer — before synthesis. If that
    # leaves exactly one sink, its result is returned VERBATIM (no LLM), so an
    # early/shallow analysis sink can no longer dilute the true decision layer.
    # Purely topological (domain-blind). False => every sink contributes.
    collapse_multi_sink_to_deepest: bool = True


class ExecutorConfig(BaseModel):
    """Executor output limits (prevent context blow-up, not Judge truncation).

    These bound the size of tool outputs fed back into the model. Generous
    defaults; tune via config rather than hard-coding in code.
    """

    observation_chars: int      # observation step content shown
    tool_message_chars: int     # tool result fed back into messages
    web_fetch_chars: int        # web_fetch returned text
    file_read_chars: int        # file_read returned text
    # Builtin tool runtime params (config-driven):
    web_search_count: int       # results requested per web_search
    web_search_timeout: int     # web_search HTTP timeout (seconds)
    web_fetch_timeout: int      # web_fetch HTTP timeout (seconds)
    pip_install_timeout: int    # pip_install subprocess timeout (seconds)
    # Wall-clock deadline (seconds) for one isolated synthesized-tool worker.
    # On timeout its entire process group is terminated and reaped.
    synthesized_tool_timeout: int = 180
    # Worker-process limits are separate from builtin tool capacity. The global
    # limit is shared by task runners on one asyncio loop; the task limit bounds
    # calls accepted concurrently by one task-scoped supervisor.
    synthesized_tool_global_concurrency: int = 32
    synthesized_tool_task_concurrency: int = 4
    # SIGTERM grace before escalating a stuck call process group to SIGKILL.
    synthesized_tool_terminate_grace: float = 1.0
    # Per-phase thinking budget for the Executor's tool-call loop ONLY.
    # The Executor drives a native tool-call ReAct loop where long chain-of-
    # thought adds latency without much benefit (the reasoning lives in the
    # tool sequence, not in a single turn's thinking). Capping its thinking
    # budget shaves wall-time off every executor step without touching the
    # judgement-heavy phases (curate/judge), which keep the model default.
    # Injected verbatim as extra_body={"thinking": {"budget_tokens": N}} on
    # executor calls only. None => no override (model default budget, behavior
    # unchanged). NOTE: gemini-2.5-pro-priority cannot disable thinking (a value
    # below 1024 is raised to 1024 by the backend); 0 is NOT supported there.
    thinking_budget_tokens: Optional[int] = None
    # Pure observation for stage 3.1: estimate repeated ToolResult sends and
    # detect later path/ID/key references. False removes these extra raw_io
    # metrics while leaving model messages and tool results unchanged.
    observe_tool_result_reuse: bool = True
    # Collapse a tool result whose body is byte-identical to one already in this
    # execution's message list into a short pointer at the SECOND and later
    # occurrences. The first occurrence is always sent in full, so no information
    # is lost -- the model can still read the content earlier in the same
    # conversation. Every message is resent on every tool-calling turn, so an
    # identical body repeated k times is billed k times per turn. False restores
    # verbatim repetition.
    dedupe_repeated_tool_results: bool = False
    # Bodies shorter than this are never collapsed: the pointer text would not be
    # meaningfully cheaper than the body itself.
    dedupe_min_chars: int = 200


class MemorySamplingConfig(BaseModel):
    """Probabilistic sampling over screened memory candidates (replaces hard top-k).

    Two legs are sampled INDEPENDENTLY with DIFFERENT weight signals, then merged
    (so the keyword leg is never polluted by a cosine notion it does not have):

    - SEMANTIC leg: a dynamic logistic sigmoid over cosine similarity drives the
      sampling weight. p(s) = 1 / (1 + exp(-(s - c) / b)), where the curve is
      DYNAMIC per recall (each bucket's similarity range differs):
        c = the `sigmoid_center_pct` percentile of THIS recall's similarities,
        b = (p90 - p10) / `sigmoid_alpha`  (floored at sigmoid_b_floor).
      Steepest in the middle, flat at both ends, and SATURATING at 1 toward the
      top so the few highest-similarity items do not devour the budget — the
      mid-upper band (where reachable long-tail lessons sit) gets a real chance.
      Gumbel-top-k with `temperature` (lower => sigmoid dominates / more
      deterministic; higher => more exploration).

    - KEYWORD leg: NO similarity signal. Weight is a pure QUALITY draw from a
      Beta-Bernoulli posterior over the memory's accumulated contribution
      (core/harmful) + outcome (success/failure) counts, so a memory whose
      wording drifted from the query embedding but is genuinely high-value can
      win on merit. It uses the SAME top_k budget as the semantic leg and is
      union-merged + de-duped by id (no reserved slots); `quality_outcome_weight`
      folds success/failure into the posterior alongside core/harmful.

    temperature <= 0 disables sampling on the semantic leg (degrades to
    deterministic top-k by recall order), preserving reproducible behavior.
    """

    # --- Semantic leg: dynamic sigmoid over cosine ---
    temperature: float = 0.0          # 0 => deterministic top-k (no sampling); >0 => sample
    recall_pool_multiplier: float = 2.0  # recall this x the per-bucket top-k, then sample down
    sigmoid_center_pct: float = 50.0  # c = this percentile of the recall's similarities (median)
    sigmoid_alpha: float = 5.0        # b = (p90-p10)/alpha; larger => steeper mid-slope
    sigmoid_b_floor: float = 0.03     # floor on b so a degenerate (near-flat) recall stays sane
    # --- Keyword leg: pure quality (Beta-Bernoulli). Same budget as the
    #     semantic leg (top_k); union-merged and de-duped, no reserved slots.
    #     The Beta prior is a fixed symmetric Beta(1,1), hard-coded in
    #     _quality_sample (modeling constant, not a tuning knob). ---
    quality_outcome_weight: float = 0.3  # weight of success/failure (vs core/harmful) in the posterior
    # --- Tag-affinity re-ranking (both legs): a candidate whose stored tags
    #     intersect the case's planner-emitted tags gets a positive bump to its
    #     sampling log-score, so same-tag lessons are PREFERRED within the
    #     recalled pool. This is a soft re-rank INSIDE the pool — it never lowers
    #     a score threshold nor drops a candidate, so it can never make a memory
    #     unretrievable (honors the memory_tags "never gate retrieval" invariant).
    #     Added to the leg's log-score before Gumbel-top-k, so it competes with
    #     ~unit-scale Gumbel noise: ~1 is a gentle nudge, ~2-3 a strong same-tag
    #     preference. 0.0 disables it (behavior identical to pre-tag recall). ---
    tag_boost: float = 2.0
    # --- Signal ablation switches. All default True/False = production behavior;
    #     they exist so an arm can remove ONE recall signal while every other
    #     stage (buckets, budgets, curation) stays byte-identical. Turning a leg
    #     off drops that leg entirely rather than reweighting it, because the
    #     question these answer is "does the signal carry anything", not "how
    #     much". `random_retrieval` outranks both legs when set. ---
    use_semantic: bool = True     # False => drop the cosine leg (keyword-only recall)
    use_keyword: bool = True      # False => drop the full-text leg (semantic-only recall)
    random_retrieval: bool = False  # True => uniform sample from the filtered pool, ignoring both legs
    # How the keyword leg picks its recall pool before quality sampling.
    # "store": the first matches in store order. "rarity": each keyword adds
    # 1/(number of memories it matches) to every memory it matches; the pool is
    # the highest totals, so a memory hit by a rare keyword is not cut off by
    # memories that only share common words.
    keyword_rank: Literal["store", "rarity"] = "store"
    keyword_fetch_limit: int = 1000  # "rarity": max matches read per keyword


class RetrievalConfig(BaseModel):
    """Asset retrieval (Manager.deliver) configuration.

    Delivery is always a two-stage pipeline: cheap embedding/token coarse-screen
    produces candidates, then ONE LLM curation pass picks the relevant subset.
    Coarse-screen total recall is intentionally LARGER than the curated inject
    cap (recall wide, then narrow): memory screens candidate_budget_default per
    bucket across 4 buckets (evolved strategic/procedural/tool + base-as-one,
    ~4x) vs. max_inject_memory as the final cap.

    NOTE: "candidate_budget_*" is the PER-BUCKET budget — how many memories each
    bucket hands to the Manager — NOT a cosine top-k. When sampling is on it is
    the number drawn (by sigmoid/quality) from a wider recall pool; when off it
    is a plain recall count.
    """

    # --- Stage 1: coarse-screen (per-bucket candidate budget) ---
    candidate_budget_default: int  # memory candidates PER BUCKET (fallback for unset buckets)
    # Optional PER-BUCKET overrides. None => fall back to candidate_budget_default.
    # Buckets: evolved strategic / procedural / tool + base (seed, all types).
    candidate_budget_strategic: int | None = None
    candidate_budget_procedural: int | None = None
    candidate_budget_tool: int | None = None
    candidate_budget_base: int | None = None
    skill_top_k: int               # skill candidates (abstract-cosine ranked)
    tool_top_k: int = 12           # tool candidates (embedding-ranked); 0 = no screen (full list)
    memory_min_cosine: float       # memory recall cosine threshold
    skill_min_cosine: float        # skill abstract cosine threshold
    tool_min_cosine: float = 0.15  # tool embedding cosine threshold (liberal; curation does precision)
    # --- Stage 2: LLM curation (final injection) ---
    max_inject_memory: int         # cap on memories injected after curation (also caps fail-safe fallback)
    # Char cap on the task content fed to BOTH the plan-stage curator (which names
    # the scene in the SAME LLM pass as asset selection) and the Planner
    # prompt — one shared budget so both see the same bounded slice.
    task_content_chars: int
    # --- Skill injection ---
    skill_inject_max_tokens: int = 8192
    # Sampling temperature over cosine + Beta(useful, harmful) for skills; 0 = top-k.
    skill_temperature: float = 0.3  # max approx instruction tokens per injected skill (0 = no limit)
    # --- Probabilistic sampling over screened memory candidates ---
    sampling: MemorySamplingConfig = Field(default_factory=MemorySamplingConfig)


class VectorStoreConfig(BaseModel):
    """Qdrant vector store configuration."""

    host: str
    port: int
    path: str  # If set, use local file mode instead of server
    collection_tools: str
    collection_memories: str
    collection_experiences: str
    # Per-request timeout for the Qdrant HTTP client. The client's own default is
    # 5s, which counts time queued in its connection pool as well as server work,
    # so it fires under high caller concurrency even when the server is idle (a
    # 16-process run produced 207 timeouts against a server at 2.6% CPU). Default
    # here since the field was added after the config file was written.
    timeout_s: float = 120.0


class HostIsolationConfig(BaseModel):
    """Filesystem view of host-executed agent code (see core/host_isolation.py).

    ``mask`` directories are hidden behind an empty tmpfs; ``allow`` paths are
    bound back in. ``{project_root}`` / ``{framework_root}`` / ``~`` expand.
    Each call's own work dir is always allowed.
    """

    enabled: bool = True
    required: bool = True
    mask: list[str] = Field(default_factory=lambda: [
        "/tmp/sea", "/root", "~", "{project_root}",
    ])
    allow: list[str] = Field(default_factory=lambda: ["~/.cache"])
    strip_env: list[str] = Field(default_factory=lambda: [
        "*API_KEY*", "*SECRET*", "*PASSWORD*", "*TOKEN*", "*CREDENTIAL*",
    ])
    keep_env: list[str] = Field(default_factory=list)


class SandboxConfig(BaseModel):
    """Code execution sandbox configuration.

    NOTE: deployment/environment constants (python interpreter path, cache_dir,
    gpu_detect_timeout) are NOT here — they are hard-coded in ouroboros/core/sandbox.py
    (cache root overridable via OURO_SANDBOX_CACHE_DIR) because they describe
    WHERE the framework runs, not WHAT it does, and must never be a runtime knob.
    """

    timeout: int
    max_output_length: int
    host_isolation: HostIsolationConfig = Field(default_factory=HostIsolationConfig)


class MemoryVaultConfig(BaseModel):
    """Memory vault evolution configuration."""

    distill_max_tokens: int
    # Write-time semantic dedup (distill): before storing a freshly distilled
    # memory, search for a near-duplicate (same type) above this cosine. On a
    # hit, LLM-merge new+old into one and UPDATE the old entry (preserving its
    # id => access_count/score history); skip the new write. Prevents the library
    # from accreting dozens of near-identical lessons.
    write_dedup_cosine: float       # cosine similarity to treat as duplicate at write time
    # Post-hoc pairwise merge (Mode B): a WHOLE-LIBRARY pairwise sweep every N
    # completed tasks. 0 disables the global sweep (Mode A per-task still runs).
    merge_interval: int = 0
    merge_pair_cosine: float = 0.75  # cosine bar for two memories to be a candidate merge pair
    # Hard cap on pairs one sweep hands to the LLM. On a large pool this cap, not
    # merge_pair_cosine, is what bounds the merge volume, so a threshold sweep has
    # to raise it too or it measures a flat line.
    #
    # An already-evolved pool is a censored sample: write_dedup_cosine culls
    # same-type near-duplicates at write time, so the high-similarity region is
    # empty by construction and a post-hoc sweep understates the threshold's
    # effect. Vary merge_pair_cosine DURING evolution, not over the survivors.
    merge_max_pairs: int = 50
    # Target body length for ONE memory, surfaced to the Judge's amend prompt.
    # Advisory, not enforced: the amend path applies structured ops, so a hard
    # truncation would cut a rule mid-sentence.
    #
    # Measured need: the Judge's amend vocabulary is replace/append/remove, and
    # amend is the ONLY way to correct a wrong boundary (its verdicts are
    # keep/amend/retire — there is no "supersede with a new entry" branch). So
    # every correction lands on the existing body, and 71.3% of 1877 real ops
    # were `append` (median +257 chars) while 93.5% of `replace` ops also GREW
    # the text (median +115). 374 amends grew one entry to 132k chars, whose own
    # harm note reads "the extreme length of this memory caused the agent to
    # overlook the existing 'potential future' qualifier". Telling the Judge the
    # current size and this ceiling gives it a reason to rewrite instead of pile on.
    memory_max_chars: int = 1000
    # Keyword pack (ouroboros/core/keyword_pack.py). When on, every write keeps
    # a per-memory list of extra keyword-recall words:
    # - the writing task's planner-keyword words that no memory text contains;
    # - on a dedup merge, discard or pairwise merge: the union of the merged
    #   memories' packs.
    # A word already in more than keyword_pack_max_df memory texts or packs is
    # not added (common words recall by content already). A pack keeps at most
    # keyword_pack_max_words, dropping the oldest first.
    keyword_pack: bool = False
    keyword_pack_max_df: int = 20
    keyword_pack_max_words: int = 80


class ToolForgeConfig(BaseModel):
    """Tool synthesis / consolidation configuration."""

    # Max self-repair cycles when a forged tool fails its sandbox test.
    max_repair_attempts: int
    # Post-hoc tool consolidation (Manager.forge_task_tools): skip forging
    # a tool from working code when an existing evolved tool's description
    # already overlaps the new tool by at least this fraction (token overlap).
    # Conservative guard against accreting near-identical tools.
    dedup_overlap: float


class SkillDistillConfig(BaseModel):
    """Skill creation from whole successful task trajectories."""

    # A verifier score at or above this counts as a pass (normalized 0..1).
    pass_score: float = 1.0
    # A distilled skill whose abstract is at least this close to an existing
    # skill is merged into it instead of added.
    merge_cosine: float = 0.8
    # Trajectory rendering budget handed to the distiller.
    trajectory_chars: int = 60000
    step_input_chars: int = 1500
    step_output_chars: int = 1500
    # Skills one task may produce.
    max_skills_per_task: int = 1
    # Upper bound on one skill body; longer drafts are rejected.
    max_instruction_chars: int = 6000


class ToolForgeSourceConfig(BaseModel):
    """Which executed code a subtask may contribute to tool forging."""

    # Output fragments that mark a step's code as not working.
    failure_markers: list[str] = Field(default_factory=lambda: [
        "Traceback (most recent call last)", "No such file or directory",
        "does not exist", "FileNotFoundError", "ModuleNotFoundError",
        "command not found", "Permission denied",
    ])


class FreezeAssetsConfig(BaseModel):
    """Asset-freeze switches: stop ADDING new evolved assets of a kind.

    A frozen kind blocks only the creation of NEW evolved assets at runtime
    (tool forging / skill packing / memory distillation writes). It does NOT
    touch the asset's evolve lifecycle otherwise: amend (repair), tool scoring,
    retirement, memory feedback, and retrieval/delivery all stay active. This
    lets the framework converge a runaway asset pool without losing the ability
    to fix the assets it already has.

    Defaults are all False (nothing frozen) so an absent config section keeps
    the historical behavior.
    """

    tools: bool = False    # freeze stage 6.4 (post-hoc tool forging)
    skills: bool = False   # freeze stage 6.3 (skill packing)
    memory: bool = False   # freeze stages 6.1 / 11 (memory writes)


class MemoryGovernanceConfig(BaseModel):
    """Periodic, cross-task accumulated-evidence memory governance.

    A LAYER on top of the per-subtask immediate retire/amend (unchanged) and the
    Mode B pairwise merge sweep. Runs on a periodic cadence (NOT per task) and
    uses the Judge's accumulated CONTRIBUTION attribution (Memory.useful_count /
    harmful_count) plus score to decide per mature memory:
      - PROMOTE: fold a proven (high useful, no harm) memory INTO a matched
        skill via a structured diff. Patches may allow evolved skills as targets.
      - AMEND  : a memory with a good record (useful>0) that recently caused harm
        gets its scope narrowed instead of being retired ("give it a chance").
      - RETIRE : a harm-dominant memory (harm>useful and harm>1) or a purely
        useless one (useful==0 & harm==0 & success==0, seen enough times) is
        retired (complements, does not replace, the immediate retire path).

    interval == 0 disables the whole sweep. All thresholds live here (no magic
    numbers in code).

    Deliberately SHARED with the periodic TOOL sweep (Manager.govern_tool_assets),
    which reads min_review_access / max_actions_per_sweep and the same
    harm-dominant rule (harmful > useful and harmful > 1) against a tool's own
    useful_count / harmful_count. Tool and memory maturity/harm evidence are the
    same kind of accumulated Judge attribution, so they take the same bar; adding
    a parallel set of tool_* keys would only let the two drift apart.

    FROZEN runs feed these counters too (subset semantics: the normal counter and
    its frozen_* mirror both increment). A frozen run never sweeps, but the
    evidence it accumulates IS visible to the next non-frozen run's sweep. That
    is the accepted cost of keeping markers auditable across both modes; use the
    frozen_* mirror to tell how much of a verdict came from frozen traffic.
    """

    interval: int = 0                 # run governance every N completed tasks; 0 = disabled
    min_review_access: int = 5        # a memory must have been in play >= this many times to be reviewed
    # Master switch for the PROMOTE branch (folding a proven memory INTO a base
    # skill). When False, no memory is ever promoted into a skill — governance
    # still runs AMEND/RETIRE. Turn off to keep skills at their curated size and
    # stop append-only skill growth from promotions. AMEND/RETIRE are unaffected.
    promote_enabled: bool = True
    promote_to_evolved_skills: bool = False  # allow independently evolved skills as promotion targets
    promote_useful_min: int = 3      # min useful_count to be eligible for promotion into a skill
    promote_harmful_max: int = 0     # absolute harmful_count floor: <= this is ALWAYS promotable (proven-clean bar for low-traffic memories)
    # Ratio gate (complements the absolute floor above). A high-traffic memory
    # accrues occasional harmful hits just by being retrieved often; judging it
    # by an absolute count of 0 permanently caps proven workhorses. So a memory
    # ALSO qualifies for promotion when its harm RATE is low enough:
    #   harmful_count <= promote_harmful_max  OR  harmful_count/access_count <= promote_harmful_rate_max
    # The rate is guarded by promote_harmful_rate_min_access so it only kicks in
    # once there is enough traffic for a ratio to be meaningful (a 1/3 memory is
    # not "low rate"). Set promote_harmful_rate_max = 0 to disable the ratio gate
    # and fall back to the absolute floor alone.
    promote_harmful_rate_max: float = 0.05   # max harmful_count/access_count tolerated for promotion (5%)
    promote_harmful_rate_min_access: int = 20  # min access_count before the ratio gate applies
    promote_skill_min_cosine: float = 0.25  # min abstract-cosine to attach a memory to a skill
    amend_useful_min: int = 1        # "give it a chance": min useful_count to amend (not retire) a harmful memory
    # Pure-dead retirement (complements the harmful path). A memory accessed
    # >= retire_useless_min_access times that has NEVER been decisive (useful==0),
    # NEVER caused harm (harm==0), AND was never in play when a subtask succeeded
    # (success_count==0) is pure dead weight occupying a recall slot. Retired
    # (base refused). The success_count==0 clause is deliberate: a useful==0 memory
    # that has chaperoned successful subtasks is stable BACKGROUND knowledge, not
    # dead weight, and must NOT be retired. 0 disables this path.
    retire_useless_min_access: int = 5  # min access to retire a never-useful (useful==0 & harm==0 & success==0) memory
    max_actions_per_sweep: int = 20  # hard cap on governance actions per sweep (bounds LLM fan-out)

    # --- Bucket sweep (see ouroboros/evolution/asset_buckets.py) ---
    # The branches above draw candidates gated on access_count >= min_review_access,
    # so a NEVER-RETRIEVED memory (access_count==0) is structurally unreachable by
    # governance. This sweep is the path that reaches them.
    #
    # EMPTY LIST = DISABLED. It deletes assets, so it must be opted into explicitly.
    # It also shifts Good-Turing readings (f1 lives in buckets C/G), which is why the
    # sweep report carries f1_removed — a swept pool's f1/T is not comparable to an
    # unswept pool's.
    bucket_sweep_buckets: list[str] = Field(default_factory=list)
    bucket_sweep_interval: int = 100  # run every N completed tasks (0 = with governance)
    bucket_d_access_min: int = 10  # retrieved >= this ...
    bucket_d_inject_ratio_max: float = 0.05  # ... and injected in <= this share of recalls
    bucket_max_actions: int = 200  # hard cap per sweep (0 = unlimited)
    bucket_protect_recent: int = 50  # shield N newest: access==0 there means "too new"


class SkillCompactionConfig(BaseModel):
    """Periodic skill compaction (complements memory governance).

    Promotions / amends only ever APPEND to a skill's instructions, so the
    {base}_amended carriers grow monotonically and accrete near-duplicate and
    procedural-noise bullets. This sweep periodically rewrites OVER-LONG evolved
    skills via agent-produced SEARCH/REPLACE blocks (merge near-duplicate
    bullets, drop redundant noise) WITHOUT touching the L1-L5 decision skeleton.

    Trigger is BOTH cadence AND length: only evolved skills whose instructions
    exceed trigger_chars are reviewed, and only on the interval. base skills
    never participate (base is an immutable anchor). interval == 0 disables the
    whole sweep. All thresholds live here (no magic numbers in code).
    """

    interval: int = 0                # run compaction every N completed tasks; 0 = disabled
    trigger_chars: int = 10240       # only compact an evolved skill whose instructions exceed this many chars
    max_skills_per_sweep: int = 5    # hard cap on skills compacted per sweep (bounds LLM fan-out)
    # Safety floor: a rewrite that shrinks the skill below this fraction of the
    # original length is suspected to have deleted the decision skeleton, so it
    # is rejected and the original is kept (fail-safe, never hard-cut a skill).
    min_shrink_ratio: float = 0.4
    # Safety ceiling: compaction must SHRINK. A rewrite landing at or above this
    # fraction of the original length contradicts the sweep's purpose (it grew
    # the skill instead of compacting it) and is rejected, original kept. 1.0 =
    # must end strictly smaller than the original.
    max_grow_ratio: float = 1.0


class MemoryTagsConfig(BaseModel):
    """Optional memory tagging taxonomy (loaded from configs/memory_tags.json).

    Externalizes the task-specific classification scheme so framework code stays
    task-agnostic: it only knows there are N named axes, each with a controlled
    set of {value: definition}. Tags ONLY shape how the agent WRITES memory
    (format/content discipline at distillation) and the write-time dedup
    near-neighbor search; they NEVER gate retrieval. An empty config (no file /
    `{}`) disables tagging entirely — memory writes degrade to untagged.

    - axes: {axis_name: {description: str, values: {tag: definition}}}
    - apply_to: which MemoryType.value strings must carry tags (e.g. ["strategic"]).
    - multi_value: whether an axis may carry more than one tag value.
    """

    axes: dict[str, dict[str, Any]] = Field(default_factory=dict)
    apply_to: list[str] = Field(default_factory=list)
    multi_value: bool = True
    # Operator-supplied template injected VERBATIM into the distill prompts as
    # the single source of "how to write a lesson" guidance. Empty => nothing is
    # injected (no hardcoded syntax rules live in code). Only takes effect when
    # the taxonomy is otherwise enabled (axes + apply_to present).
    lesson_format: str = ""
    # Soft length budget for a distilled lesson's content (characters). Surfaced
    # to the writer in the prompt (via lesson_format) as a target, and enforced
    # at write time ONLY as a warning — over-budget lessons are still stored
    # intact (never truncated/dropped), so a long-but-valuable boundary clause is
    # never silently cut. 0 disables the check entirely.
    max_lesson_chars: int = 0

    @property
    def enabled(self) -> bool:
        return bool(self.axes) and bool(self.apply_to)

    def applies_to(self, memory_type_value: str) -> bool:
        """Whether memories of this type should be tagged."""
        return self.enabled and memory_type_value in self.apply_to

    def axis_values(self, axis: str) -> dict[str, str]:
        """{tag: definition} for an axis (empty if axis unknown)."""
        spec = self.axes.get(axis) or {}
        return spec.get("values", {}) or {}

    def axis_level(self, axis: str) -> str:
        """The decision level of an axis: 'task' or 'subtask'.

        Defaults to 'task' when the axis omits a `level` (a task-wide tag is the
        safe default — it is decided once, not per step). Any value other than
        'subtask' normalizes to 'task'."""
        spec = self.axes.get(axis) or {}
        lvl = str(spec.get("level", "task") or "task").strip().lower()
        return "subtask" if lvl == "subtask" else "task"

    def axes_for_level(self, level: str) -> list[str]:
        """Axis names whose decision level matches `level` ('task'/'subtask')."""
        want = "subtask" if str(level).strip().lower() == "subtask" else "task"
        return [ax for ax in self.axes if self.axis_level(ax) == want]

    def render_axes_for_level(self, level: str) -> str:
        """Render only the axes at `level` as a compact prompt block ("" if none)."""
        axes = self.axes_for_level(level)
        if not axes:
            return ""
        lines: list[str] = []
        for axis in axes:
            desc = (self.axes.get(axis) or {}).get("description", "")
            lines.append(f'- axis "{axis}": {desc}')
            for tag, definition in self.axis_values(axis).items():
                lines.append(f'    - "{tag}": {definition}')
        return "\n".join(lines)

    def sanitize_for_level(self, tags: Any, level: str) -> dict[str, list[str]]:
        """Like `sanitize`, but keep only axes whose level matches `level`."""
        cleaned = self.sanitize(tags)
        allowed = set(self.axes_for_level(level))
        return {ax: vals for ax, vals in cleaned.items() if ax in allowed}

    def render_axes_for_prompt(self) -> str:
        """Render the taxonomy as a compact block to inject into a distill prompt.

        Returns "" when disabled, so callers can unconditionally concatenate it
        (empty => prompt is unchanged, behavior identical to no-tags).
        """
        if not self.enabled:
            return ""
        lines: list[str] = []
        for axis, spec in self.axes.items():
            desc = (spec or {}).get("description", "")
            lines.append(f'- axis "{axis}": {desc}')
            for tag, definition in self.axis_values(axis).items():
                lines.append(f'    - "{tag}": {definition}')
        return "\n".join(lines)

    def sanitize(self, tags: Any) -> dict[str, list[str]]:
        """Coerce a raw LLM-produced tags object to the controlled vocabulary.

        Drops unknown axes and unknown tag values; enforces multi_value (keeps
        only the first value when single-valued). Returns {} when disabled or on
        any malformed input — a bad tag block never blocks the write.
        """
        if not self.enabled or not isinstance(tags, dict):
            return {}
        out: dict[str, list[str]] = {}
        for axis in self.axes:
            raw = tags.get(axis)
            if raw is None:
                continue
            values = raw if isinstance(raw, list) else [raw]
            allowed = self.axis_values(axis)
            kept = [v for v in values if isinstance(v, str) and v in allowed]
            if not kept:
                continue
            if not self.multi_value:
                kept = kept[:1]
            # De-dup preserving order.
            seen: set[str] = set()
            kept = [v for v in kept if not (v in seen or seen.add(v))]
            out[axis] = kept
        return out


class EvolutionConfig(BaseModel):
    """Evolution engine configuration."""

    asset_feedback_mode: Literal["subtask", "task_end"] = "subtask"
    # Shared temperature for ALL auxiliary asset-operation LLM calls (delivery
    # curation, experience distillation, dedup/pairwise merge, governance diffs).
    # Near-deterministic structured-output tasks; max_tokens uses the model default.
    aux_temperature: float = 0.2
    # Shared per-call thinking budget for ALL Manager/evolution LLM calls (curate,
    # search-memory gate, distill, pairwise merge, skill compaction, promote/
    # scope-amend). Injected verbatim as extra_body={"thinking":{"budget_tokens":N}}.
    # None => model default (no cap). gemini-2.5-pro-priority floors at 1024.
    thinking_budget_tokens: Optional[int] = None
    memory_vault: MemoryVaultConfig
    tool_forge: ToolForgeConfig
    skill_distill: SkillDistillConfig = Field(default_factory=SkillDistillConfig)
    tool_forge_source: ToolForgeSourceConfig = Field(default_factory=ToolForgeSourceConfig)
    freeze_assets: FreezeAssetsConfig = Field(default_factory=FreezeAssetsConfig)
    memory_governance: MemoryGovernanceConfig = Field(default_factory=MemoryGovernanceConfig)
    skill_compaction: SkillCompactionConfig = Field(default_factory=SkillCompactionConfig)


class WorkerConfig(BaseModel):
    """Worker role: plan · execute · aggregate · sandbox.

    Groups the four Worker-side generation/execution sub-configs under one
    top-level section (mirrors the dashboard's Worker category).
    """

    planner: PlannerConfig
    aggregator: AggregatorConfig
    executor: ExecutorConfig
    sandbox: SandboxConfig


class ManagerConfig(BaseModel):
    """Manager role: asset retrieval + evolution engine.

    Groups the two Manager-side sub-configs under one top-level section
    (mirrors the dashboard's Manager category).
    """

    retrieval: RetrievalConfig
    evolution: EvolutionConfig


class BaseSOPConfig(BaseModel):
    """Seed (cold-start prior) asset registration.

    Points at the base_SOP/ directory holding human-provided seed tools,
    skills, and memory that are pre-registered before any task runs. These
    coexist with runtime-evolved assets and are tagged provenance=base.
    """

    # Directory holding seed assets (tools/, skills/, memory/). Resolved
    # relative to the framework root when not absolute.
    dir: str
    enabled: bool


class DatasetConfig(BaseModel):
    """Single dataset registration.

    LOADER-PRIVATE KEYS ARE PASSED THROUGH, NOT DECLARED HERE. The whole config
    is handed to the loader (``loader_cls(ds_config.model_dump())``) and the
    loader picks out what it needs, so a dataset may register any additional key
    its own loader reads (a cache dir, a label column) WITHOUT the core learning
    that field.

    ``extra="allow"`` is what makes that true, and it is load-bearing rather than
    permissive: pydantic's default is ``ignore``, so an undeclared key in
    datasets.yaml was DROPPED SILENTLY -- no error, no warning, the loader simply
    never saw it. The only way to add a loader-private field was therefore to
    declare it in this core model, which is how domain-shaped fields
    (``policy_field``, and a default that meant one benchmark's label column)
    ended up here. Allowing extras removes that pressure: the core declares only
    what the CORE reads.
    """

    model_config = {"extra": "allow"}

    name: str = ""
    # Path to the dataset's primary data file OR directory (loader-interpreted:
    # a JSON/CSV file, a parquet-subset root for LifelongAgentBench, a
    # tasks/ dir for SkillsBench, ...). Loader-agnostic on purpose — the core
    # does not assume a format. Renamed from the old `json_path`.
    data_path: str = ""
    dataloader: str = ""
    id_field: str = "item_id"
    # Whether this dataset's labels are authoritative enough to hand the Judge as
    # ground_truth. False for silver/model-voted labels: the loader then emits no
    # ground_truth AT ALL, so the label cannot leak regardless of run mode. This
    # is a DATA-side guarantee, orthogonal to the run-side `--frozen` guard.
    # Declared (not left to the extras) because it states a GUARANTEE about the
    # data plane, and a typo silently defaulting to True would leak silver labels.
    authoritative_gt: bool = True
    # Optional ADDITIONAL data sources merged into this dataset's data plane.
    # Each entry is a loader-interpreted dict of the same shape as the dataset's
    # own path fields (e.g. {"name":..., "csv_path":...,
    # "authoritative_gt":...}). Every declared source is joined: a dataset is
    # evaluated as ONE whole set, so there is no per-source gate to apply.
    # Generic on purpose: the core only carries the declaration; how the extra
    # source is joined is entirely the loader's business.
    extra_sources: list[dict[str, Any]] = Field(default_factory=list)
    # Optional domain patch to activate for this dataset (e.g. "lifelong" imports
    # the `lifelong_patch` package). The patch supplies domain prompt addendums,
    # seed assets, and a memory-tag taxonomy through the ouroboros.core.patch seam.
    # Empty => no patch (core runs fully task-agnostic).
    patch: str = ""
    # Optional results location, relative to <data_root>/results/. Unset keeps
    # the legacy layout results/<dataset>/. Set (e.g. "lifelong/v1")
    # the run lands in results/<results_subdir>/<model tag>/<traj_dirname>/, the
    # model tag being derived from the role models actually in effect (see
    # results_model_tag), so several dataset keys that share one data file can
    # share one directory without a run being filed under the wrong model.
    results_subdir: str = ""

    @model_validator(mode="after")
    def _check_results_subdir(self):
        sub = self.results_subdir.strip()
        if sub and (Path(sub).is_absolute() or ".." in Path(sub).parts):
            raise ValueError(f"results_subdir must be a relative path inside results/: {sub!r}")
        self.results_subdir = sub.rstrip("/")
        return self


class RuntimeConfig(BaseModel):
    """Runtime loop configuration."""

    max_steps: int
    # MAXIMUM SERIAL DEPTH of the plan: how many rolling planning rounds run
    # back-to-back (one layer per round), NOT the total subtask count. Parallel
    # width within a layer does not consume this budget.
    max_plan_depth: int
    # Max mutually-independent subtasks allowed to run in parallel within a
    # single topological layer (fan-out cap).
    max_parallel_subtasks: int
    # Max TASKS run concurrently by the eval harness. 1 == fully serial.
    max_parallel_tasks: int
    # Task-level replan budget: how many times the whole task is re-run (with a
    # fresh Worker) after a non-success grade.
    max_task_replans: int
    # Extra executor turns granted to a TERMINAL subtask (a sink node, which is
    # the one that has to emit the deliverable) on top of max_steps. 0 = off, so
    # every dataset keeps the single flat budget unless it opts in.
    terminal_subtask_extra_steps: int = 0
    # Compact only the planner-facing rendering of Task.context. The complete
    # dict remains attached to Task and is forwarded to opt-in tools.
    compact_task_context: bool = True
    # Bound the baton sent to later planner/executor calls. The complete handoff
    # remains in the existing subtask audit record; no extra plaintext file is
    # created. False leaves the baton unbounded.
    protect_handoff: bool = True
    handoff_max_chars: int = 4096


class OuroborosSettings(BaseSettings):
    """Root settings for the Ouroboros framework.

    Loads from configs/*.yaml and allows env var overrides with SEA_ prefix.
    """

    llm: LLMConfig = Field(default_factory=LLMConfig)
    role_llm: dict[str, RoleLLMConfig] = Field(default_factory=dict)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    worker: WorkerConfig = Field(default_factory=WorkerConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    verifier: VerifierConfig = Field(default_factory=VerifierConfig)
    manager: ManagerConfig = Field(default_factory=ManagerConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    base_sop: BaseSOPConfig = Field(default_factory=BaseSOPConfig)
    memory_tags: MemoryTagsConfig = Field(default_factory=MemoryTagsConfig)
    datasets: dict[str, DatasetConfig] = Field(default_factory=dict)
    # Readable names for model ids that are not (e.g. Ark endpoint ids), used
    # only to name results directories. Unlisted ids are used as-is.
    model_labels: dict[str, str] = Field(default_factory=dict)

    model_config = {"env_prefix": "SEA_", "env_nested_delimiter": "__"}

    @classmethod
    def from_yaml(cls) -> "OuroborosSettings":
        """Load settings from YAML config files with env var overrides."""
        # Load .env file if present
        env_path = _CONFIG_DIR.parent / ".env"
        if env_path.exists():
            with open(env_path) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, _, value = line.partition("=")
                        os.environ.setdefault(key.strip(), value.strip())

        default_cfg = _load_yaml("default.yaml")
        models_cfg = _load_yaml("models.yaml")
        datasets_cfg = _load_yaml("datasets.yaml")
        memory_tags_cfg = _load_json("memory_tags.json")

        # Build nested config from YAML
        llm_data = models_cfg.get("llm", {})
        embedding_data = models_cfg.get("embedding", {})
        vector_store_raw = default_cfg.get("vector_store", {})
        runtime_data = default_cfg.get("runtime", {})
        worker_data = default_cfg.get("worker", {})
        judge_data = default_cfg.get("judge", {})
        verifier_data = default_cfg.get("verifier", {})
        manager_data = default_cfg.get("manager", {})
        base_sop_data = default_cfg.get("base_sop", {})

        # The yaml nests these under `collections:`; the model wants them flat
        # under `collection_*`, so the key names differ on purpose.
        collections = vector_store_raw.pop("collections", {})
        vector_store_data = {
            **vector_store_raw,
            "collection_tools": collections.get("tools", "sea_tools"),
            "collection_memories": collections.get("memories", "sea_memories"),
            "collection_experiences": collections.get("experiences", "sea_experiences"),
        }

        # Build the global LLM config first so its resolved api_key/base_url can
        # serve as the role fallback when a role names an env var that is unset.
        # This lets users override only model/provider without duplicating envs.
        llm_config = LLMConfig(**llm_data)

        # Role LLMs inherit the global llm section and override only the leaves
        # declared in models.yaml. Secrets/hosts are resolved by LLMConfig from
        # api_key_env/base_url_env, so YAML can safely name different variables.
        role_llm_data: dict[str, dict[str, Any]] = {}
        for role, role_cfg in (models_cfg.get("role_llm") or {}).items():
            if not isinstance(role_cfg, dict):
                logger.warning(
                    f"Ignoring role_llm.{role}: expected mapping, got {type(role_cfg).__name__}."
                )
                continue
            role_llm_data[role] = {**llm_config.model_dump(), **role_cfg}

        # Build datasets config
        datasets_data: dict[str, DatasetConfig] = {}
        for ds_name, ds_cfg in datasets_cfg.get("datasets", {}).items():
            datasets_data[ds_name] = DatasetConfig(**ds_cfg)

        # Nested sub-trees (worker/manager) and their sub-models are coerced from
        # plain dicts by Pydantic — no manual per-submodel wiring needed.
        settings = cls(
            llm=llm_config,
            role_llm={
                role: RoleLLMConfig(**role_cfg)
                for role, role_cfg in role_llm_data.items()
            },
            embedding=EmbeddingConfig(**embedding_data),
            runtime=RuntimeConfig(**runtime_data),
            worker=WorkerConfig(**worker_data),
            judge=JudgeConfig(**judge_data),
            verifier=VerifierConfig(**verifier_data),
            manager=ManagerConfig(**manager_data),
            vector_store=VectorStoreConfig(**vector_store_data),
            base_sop=BaseSOPConfig(**base_sop_data),
            memory_tags=MemoryTagsConfig(
                **{k: v for k, v in memory_tags_cfg.items() if not k.startswith("_")}
            ),
            datasets=datasets_data,
            model_labels=dict(models_cfg.get("model_labels") or {}),
        )
        return apply_environment_overrides(settings)


# Singleton instance - lazy loaded
_settings: OuroborosSettings | None = None


def get_settings() -> OuroborosSettings:
    """Get the global settings instance (lazy-loaded singleton)."""
    global _settings
    if _settings is None:
        _settings = OuroborosSettings.from_yaml()
    return _settings


def reset_settings() -> OuroborosSettings:
    """Reload baseline settings before constructing an independent runtime."""
    global _settings
    _settings = OuroborosSettings.from_yaml()
    return _settings


def results_model_tag(settings: OuroborosSettings | None = None) -> str:
    """Directory name for the (worker, judge, manager) models in effect.

    One model for all three roles -> that model's label. Worker and manager
    shared, judge different -> ``exec-mgr-<w>_judge-<j>``. Otherwise
    ``exec-<w>_judge-<j>_mgr-<m>``. Roles without a ``role_llm`` entry use
    ``llm``, exactly as LLMClient resolves them.
    """
    settings = settings or get_settings()

    def label(role: str) -> str:
        cfg = settings.role_llm.get(role, settings.llm)
        return settings.model_labels.get(cfg.default_model, cfg.default_model)

    w, j, m = label("worker"), label("judge"), label("manager")
    if w == j == m:
        return w
    if w == m:
        return f"exec-mgr-{w}_judge-{j}"
    return f"exec-{w}_judge-{j}_mgr-{m}"


def get_results_dir(
    dataset_name: str,
    settings: OuroborosSettings | None = None,
    data_root: Path | None = None,
) -> Path:
    """Parent of a run's trajectory dir: legacy ``results/<dataset>``, or
    ``results/<results_subdir>/<model tag>`` when the dataset declares one.

    Call it after the dataset patch and any overlay have been applied: the
    model tag reads the settings in effect at call time.
    """
    settings = settings or get_settings()
    ds = settings.datasets.get(dataset_name)
    root = (data_root or get_data_root()) / "results"
    if ds is None or not ds.results_subdir:
        return root / dataset_name
    return root / ds.results_subdir / results_model_tag(settings)


def configure_dataset_settings(dataset_name: str):
    """Bind fresh settings and the domain patch before any clients are built."""
    from ouroboros.core import patch

    settings = reset_settings()
    ds_config = settings.datasets.get(dataset_name)
    if ds_config is None:
        raise ValueError(f"Dataset {dataset_name!r} is not registered.")
    patch_info = patch.activate_patch(ds_config.patch)
    if patch_info is not None:
        apply_config_overrides(patch_info.config_overrides, settings)
        if patch_info.memory_tags_path:
            tags_path = Path(patch_info.memory_tags_path)
            if not tags_path.is_absolute():
                tags_path = _FRAMEWORK_ROOT / tags_path
            try:
                raw = json.loads(tags_path.read_text(encoding="utf-8"))
                settings.memory_tags = MemoryTagsConfig(
                    **{k: v for k, v in raw.items() if not k.startswith("_")}
                )
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                settings.memory_tags = MemoryTagsConfig()
                logger.warning("Could not load patch memory tags: %s", exc)
    apply_environment_overrides(settings)
    return settings, patch_info


def apply_environment_overrides(settings: OuroborosSettings) -> OuroborosSettings:
    """Apply explicitly supplied SEA_ values after YAML/domain defaults."""
    return apply_config_overrides(EnvSettingsSource(OuroborosSettings)(), settings)


def apply_config_overrides(overrides: dict, settings: OuroborosSettings | None = None) -> OuroborosSettings:
    """Deep-merge dataset-level config ``overrides`` onto ``settings`` IN PLACE.

    ``overrides`` is a nested ``{section: {key: value}}`` dict (e.g.
    ``{"runtime": {"max_task_replans": 3}}``) supplied by an active domain patch
    (see :func:`ouroboros.core.patch.config_overrides`). Only the leaf keys the
    patch declares are overridden; every other default is preserved.

    Because the settings sections are pydantic models (not plain dicts), each
    top-level section is rebuilt with ``model_validate(...)`` so validation
    still runs on the overridden leaves. Sections that are plain dicts (e.g.
    ``datasets``) are shallow-merged. Since ``get_settings()`` returns a mutable
    singleton, mutating it here means every later ``get_settings()`` read — and
    any component that read the singleton AFTER this call — sees the override
    (mirroring how ``run_eval`` already rebinds ``settings.memory_tags`` at
    runtime). Callers must therefore apply overrides BEFORE constructing any
    component that snapshots a config value into an instance attribute.

    Returns the same ``settings`` object for convenience. No-op on empty
    ``overrides``. Unknown sections are ignored with a warning rather than
    raising, so a patch cannot crash the run by naming a stale section.
    """
    if settings is None:
        settings = get_settings()
    if not overrides:
        return settings
    for section, leaves in overrides.items():
        if not hasattr(settings, section):
            logger.warning(
                f"apply_config_overrides: ignoring unknown config section "
                f"'{section}' (not a field of OuroborosSettings)."
            )
            continue
        if not isinstance(leaves, dict):
            logger.warning(
                f"apply_config_overrides: section '{section}' override must be a "
                f"dict of leaf keys, got {type(leaves).__name__}; skipping."
            )
            continue
        current = getattr(settings, section)
        if hasattr(current, "model_copy"):
            # pydantic model section: rebuild with validated leaf updates.
            # Deep-merge so a nested sub-model (e.g. manager.evolution.freeze_assets)
            # is recursed into rather than replaced wholesale by a raw dict.
            setattr(settings, section, _deep_merge_model(current, leaves))
        elif isinstance(current, dict):
            setattr(
                settings, section, _merge_dict_section(settings, section, current, leaves)
            )
        else:
            logger.warning(
                f"apply_config_overrides: section '{section}' is neither a "
                f"pydantic model nor a dict; cannot merge, skipping."
            )
            continue
        logger.info(
            f"apply_config_overrides: overrode {section}.{{{', '.join(leaves.keys())}}}."
        )
    return settings


def _deep_merge_model(model, leaves: dict):
    """Return a copy of a pydantic ``model`` with ``leaves`` deep-merged in.

    A leaf whose value is a dict AND whose current attribute is itself a
    pydantic sub-model is merged recursively (so only the named nested leaves
    change, siblings are preserved). Any other leaf is a scalar override applied
    via ``model_validate(...)``. This lets a patch override a
    deeply nested leaf like ``manager.evolution.freeze_assets.tools`` without
    clobbering ``manager.evolution``'s other fields.
    """
    update: dict = {}
    for key, value in leaves.items():
        current_child = getattr(model, key, None)
        if isinstance(value, dict) and hasattr(current_child, "model_copy"):
            update[key] = _deep_merge_model(current_child, value)
        else:
            update[key] = value
    return type(model).model_validate({**model.model_dump(), **update})


def _dict_section_value_model(section: str) -> type[BaseModel] | None:
    """Return the declared value model of a ``dict[str, Model]`` settings section.

    ``None`` when the section's values are not a pydantic model (e.g. a plain
    ``dict[str, Any]``), in which case a raw shallow merge is the right behavior.
    """
    field = OuroborosSettings.model_fields.get(section)
    if field is None:
        return None
    args = get_args(field.annotation)
    if len(args) != 2:
        return None
    value_type = args[1]
    if isinstance(value_type, type) and issubclass(value_type, BaseModel):
        return value_type
    return None


def _merge_dict_section(settings, section: str, current: dict, leaves: dict) -> dict:
    """Merge ``leaves`` into a ``dict``-valued settings section.

    A section typed ``dict[str, SomeModel]`` (``role_llm``, ``datasets``) must
    keep MODEL values after a merge: an overlay hands raw dicts, and storing them
    verbatim leaves readers holding a plain dict where they expect an object
    (``settings.role_llm["judge"].default_model`` -> AttributeError). So each
    overridden entry is deep-merged onto the existing model when there is one,
    and otherwise validated into the declared model. ``role_llm`` additionally
    inherits every leaf it does not name from ``settings.llm``, mirroring how
    ``from_yaml`` builds role configs, so an overlay can name just the model.
    Sections whose values are not models keep the plain shallow merge.
    """
    value_model = _dict_section_value_model(section)
    if value_model is None:
        return {**current, **leaves}
    merged = dict(current)
    base = settings.llm.model_dump() if section == "role_llm" else None
    for key, value in leaves.items():
        existing = merged.get(key)
        if isinstance(value, dict) and isinstance(existing, BaseModel):
            merged[key] = _deep_merge_model(existing, value)
        elif isinstance(value, dict):
            merged[key] = value_model(**({**base, **value} if base else value))
        else:
            merged[key] = value
    return merged

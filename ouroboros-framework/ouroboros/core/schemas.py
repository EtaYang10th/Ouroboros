"""Core data models for the Ouroboros framework.

Defines the fundamental schemas used across all layers:
- Tool: synthesized Python primitives
- Memory: stratified memory entries (strategic/procedural/tool)
- Experience: full execution trajectories with distilled principles
- Task: input task representation
- Supporting types: ToolResult, AgentStep, LLMResponse
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Literal, Optional

from ouroboros.core.clock import now

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class MemoryType(str, Enum):
    """Types of memory in the three-tier memory vault."""

    STRATEGIC = "strategic"      # High-level dilemma -> strategy mappings
    PROCEDURAL = "procedural"    # Concrete SOPs / step-by-step procedures
    TOOL = "tool"                # Tool usage experience and patterns


class Provenance(str, Enum):
    """Where an evolving asset (tool / skill / memory) came from.

    The self-evolve loop produces ``EVOLVED`` assets at runtime. ``BASE`` assets
    are human-provided seed knowledge pre-registered into base_SOP/ before any
    task runs (cold-start priors). They coexist with evolved assets and are
    subject to the same Judge-driven lifecycle (a base asset can still be
    retired if it actively misleads), but they are visually tagged everywhere so
    one can always tell seed knowledge apart from self-grown knowledge.
    """

    BASE = "base"          # human-provided seed (pre-registered from base_SOP/)
    EVOLVED = "evolved"    # produced by the self-evolve loop at runtime


class TaskOutcome(str, Enum):
    """Possible outcomes of a task execution."""

    SUCCESS = "success"
    FAILURE = "failure"
    PARTIAL = "partial"


class ContentSource(str, Enum):
    """Origin of an AgentStep's textual content (for observability).

    Lets us tell apart raw machine echo from the model's own reasoning when
    replaying a trajectory, instead of lumping both under OBSERVATION text.
    """

    TOOL_OUTPUT = "tool_output"   # verbatim tool / sandbox output
    MODEL_TEXT = "model_text"     # LLM-produced text (thought / summary / answer)


class StepType(str, Enum):
    """Types of agent execution steps."""

    THOUGHT = "thought"
    ACTION = "action"
    OBSERVATION = "observation"
    REFLECTION = "reflection"


class MemoryUsageMode(str, Enum):
    """How a memory entry is consumed at runtime.

    Inspired by MUSE's D_static / I_dynamic distinction.
    """

    STATIC = "static"          # Loaded into system prompt at session start
    DYNAMIC = "dynamic"        # Injected after tool execution as next-step guidance
    ON_DEMAND = "on_demand"    # Retrieved on demand via semantic search (default)


# ---------------------------------------------------------------------------
# Supporting Structures
# ---------------------------------------------------------------------------


class DistilledLesson(BaseModel):
    """A reusable lesson distilled by the Manager from a subtask trajectory.

    Produced by Manager._distill_subtask_lessons() in parallel with the Judge's
    asset inspection. Each lesson maps directly to a MemoryType and is written
    into the MemoryVault via store_deduped.
    """

    type: MemoryType                      # strategic / procedural / tool
    content: str                          # the lesson text (1-3 sentences, boundary-carrying)


class AssetKind(str, Enum):
    """Which evolving asset layer an AssetVerdict refers to."""

    MEMORY = "memory"
    SKILL = "skill"
    TOOL = "tool"


class AssetAction(str, Enum):
    """The Judge's recommended action on an in-play asset."""

    KEEP = "keep"
    RETIRE = "retire"
    AMEND = "amend"


class AssetVerdict(BaseModel):
    """The Judge's per-asset ruling on an asset that was IN PLAY this subtask
    (an injected memory/skill, or a tool that was called).

    The Judge reads the whole trajectory and rules per-asset; the Manager
    executes the ruling. Only assets used this run are eligible (the Judge
    never scans the full library).

    `ref` is the asset's stable identifier: Memory.id, skill name, or tool name.

    Two ORTHOGONAL axes (the Judge no longer emits a keep/retire/amend verb):
      - `amendments`: surgical edits for a VALUABLE but FLAWED asset. Presence
        of usable amendments is what makes this an AMEND (`action` is DERIVED in
        the parser, not declared); an empty list means "no edit needed" (KEEP).
        Ops applied to the original text (the rest stays intact, like a diff):
          - replace: find `target` and swap for `content`
          - append:  add `content` at the end
          - remove:  delete `target`
        Fail-safe: empty/invalid `amendments` with a present `amended_content`
        uses the full-replacement path; both empty => KEEP (inert).
      - `contribution` (MEMORY, SKILL and TOOL): how decisive the asset was this
        subtask. Independent of amendments — an asset can be "harmful" with
        amendments (repair it now) or "harmful" without (can't fix surgically;
        the accumulated harmful_count lets periodic governance act later).

    Subtask-level RETIRE is disabled by design (too narrow a view to delete a
    shared asset); removal happens only in periodic governance on cross-task
    evidence. The KEEP/RETIRE enum values remain for the Manager's internal
    downgrade trace and governance, not as a Judge output.
    """

    kind: AssetKind
    ref: str                              # Memory.id / skill name / tool name
    action: AssetAction = AssetAction.KEEP  # DERIVED from amendments presence (not a Judge field)
    evidence: str = ""                    # trajectory-grounded justification
    amendments: list[dict] = []           # structured diff ops: [{op, target, content}]
    amended_content: str = ""             # legacy fallback: full replacement text
    # Tool edits must distinguish usage guidance from executable Python.
    # None preserves compatibility with verdicts recorded before this field.
    amendment_target: Optional[Literal["description", "code"]] = None
    # CONTRIBUTION attribution (orthogonal to amendments), for every kind.
    # The Judge marks whether the in-play asset was decisive for this subtask:
    #   "useful"  -> the subtask reached the RIGHT conclusion MAINLY because of it
    #   "harmful" -> the subtask went WRONG MAINLY because of it
    #   "neutral" -> present but not decisive
    # Accumulated across tasks (Memory / SkillEntry / ToolEntry .useful_count /
    # .harmful_count) it drives periodic governance (promote-to-skill /
    # scope-amend / retire) on cross-task evidence rather than a single
    # trajectory. For a TOOL this is the ONLY usefulness signal: success_count
    # merely says the call did not raise, so a tool that reliably returns
    # well-formed but task-irrelevant output is invisible to success/failure and
    # visible only here. A SKILL's usage_count is blind the same way — it counts
    # injections, not whether the playbook helped.
    contribution: str = "neutral"         # "useful" | "harmful" | "neutral"
    # WHICH answer the asset pushed this subtask toward, in the dataset's own
    # answer vocabulary (a label for a fixed-label task, "" for everything else).
    # Domain-opaque here: the core never learns the vocabulary, it only carries
    # the string so the Manager can pair it with the case's correct answer and
    # weight the score drift by HOW WRONG the push was. A dataset whose answer is
    # not a label leaves this empty and the drift stays label-blind.
    contribution_target: str = ""
    expected_content_fingerprint: str = Field(default="", exclude=True)


class SubtaskVerdict(BaseModel):
    """The Judge's per-subtask inspection result (asset-cleanup oriented).

    Decoupled from task-level grading: produced at the END OF EACH SUBTASK.
    The Judge decides asset keep/retire/amend based on causal evidence from
    the trajectory. Experience distillation (lessons) is handled separately by
    the Manager in parallel. `subtask_outcome` is a binary correctness signal
    (did the agent get THIS subtask right, judged against the in-play assets)
    used for skill packing + in-task replan, NOT the task's overall success.
    """

    subtask_outcome: TaskOutcome = TaskOutcome.SUCCESS
    diagnosis: str = ""
    asset_verdicts: list[AssetVerdict] = Field(default_factory=list)
    # Lessons distilled by Manager (populated externally, not by Judge).
    # Stored here for observability/snapshot purposes after commit_subtask.
    distilled_lessons: list[DistilledLesson] = Field(default_factory=list)
    # Model-curated substantive output for the NEXT subtask (extracted
    # facts/claims, paths to generated artifacts, confirmed environment facts).
    # Distinct from `diagnosis`. Empty => worker falls back to the last observation.
    handoff: str = ""


class TaskVerdict(BaseModel):
    """The Judge's task-level grade (success/failure only, no asset rulings).

    Produced ONCE at task end. Uses ground_truth (semantic grading) when
    available, else independent judgment. Pure metric/record + replan trigger;
    it never touches assets (asset lifecycle is fully handled at subtask level).
    On a non-success grade, `memory` carries a short reusable tip distilled from
    the failure (the Manager writes it into the vault; the immediate replan
    receives it as planning context). Replan is triggered purely by a
    non-success `outcome` — there is no separate should_replan flag.
    """

    outcome: TaskOutcome = TaskOutcome.FAILURE
    diagnosis: str = ""
    memory: str = ""


# ---------------------------------------------------------------------------
# Core Models
# ---------------------------------------------------------------------------


# Per-event score drift by the Judge's CONTRIBUTION attribution, used by
# Memory.record_access. Asymmetric on purpose: a decisive-wrong recall costs
# ~3x what a decisive-right one earns, so an entry that helps often but
# occasionally decides a case wrongly still drifts down instead of accumulating
# score. `neutral` leaves the retrieval prior alone — the memory was in play but
# was not what settled the subtask, so it is evidence of cost, not of quality.
# An attribution the core does not recognize falls back to the outcome-only
# drift in record_access, which is the pre-attribution behavior.
_SCORE_DRIFT: dict[str, float] = {
    "useful": 0.05,
    "harmful": -0.15,
    "neutral": 0.0,
}


def contribution_drift(
    contribution: str, was_useful: bool, severity: float = 1.0
) -> float:
    """Score drift for one injected-memory event.

    ``severity`` scales the HARMFUL case only, so a domain can say "this push was
    badly wrong" vs "it was off by one tier" without the core learning what a
    tier is. It never flips the sign and never rewards harm: the result is
    clamped at the plain-harmful drift on the mild end, so a domain's weighting
    can sharpen the penalty but not soften it away.
    """
    key = (contribution or "").strip().lower()
    if key == "harmful":
        return _SCORE_DRIFT["harmful"] * max(1.0, float(severity))
    return _SCORE_DRIFT.get(key, 0.05 if was_useful else -0.02)


class Memory(BaseModel):
    """A memory entry in the stratified memory vault.

    Memories are distilled from experiences and scored dynamically.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    type: MemoryType
    content: str                        # Natural language description
    embedding: Optional[list[float]] = None
    usage_mode: MemoryUsageMode = MemoryUsageMode.ON_DEMAND
    provenance: Provenance = Provenance.EVOLVED  # base (seed) vs evolved (runtime)
    score: float = 0.5                  # Dynamic relevance score (soft retrieval prior)
    source_task_id: Optional[str] = None
    created_at: datetime = Field(default_factory=now)
    last_accessed: datetime = Field(default_factory=now)
    # 推送数：被 curation 选中、真正进了 subtask 提示词的次数（不是检索数）。
    # 候选远多于推送，所以大部分被检索到的记忆一次 access 都不记。
    access_count: int = 0
    # 检索数：进入过候选池的次数（无论 curation 是否选中它）。与 access_count 分开
    # 记，因为一条被反复召回却从不被选中的记忆是有成本的（占候选名额、进 curation
    # 提示词），而只看 access_count 会把它和"从未被召回"混为一谈。
    retrieved_count: int = 0            # times it entered a candidate pool
    # Cross-task accumulated evidence (mirrors Tool's usage/success counters).
    # success/failure_count track the in-play subtask's outcome; useful/harmful_count
    # track the Judge's CONTRIBUTION attribution (decisive-positive / decisive-
    # negative). These drive periodic governance (promote / amend / retire) on
    # accumulated evidence, NOT raw score — a rare-but-critical memory earns
    # promotion via a high useful ratio even when its score stays modest.
    success_count: int = 0              # times in-play when the subtask succeeded
    failure_count: int = 0              # times in-play when the subtask failed
    useful_count: int = 0               # times Judge marked it decisive-positive
    harmful_count: int = 0              # times Judge marked it decisive-negative
    # Frozen-run subset of the two counters above. A frozen (read-only) eval
    # still records markers, and these say how much of the accumulated
    # attribution came from runs whose asset pool was otherwise not evolving.
    frozen_useful_count: int = 0        # subset of useful_count earned under frozen
    frozen_harmful_count: int = 0       # subset of harmful_count earned under frozen
    # Times this entry's body was rewritten in place by an AMEND ruling. A high
    # count is a signal that a semantically broad, easily-recalled memory is
    # being repeatedly re-specialized by different tasks (each editing it toward
    # its own case). Surfaced to the Judge as a discipline hint before it amends
    # again; it never gates anything (no freeze / no arbitration).
    amend_count: int = 0                # times this memory's body was amended in place
    promoted_to_skill: bool = False     # idempotent: once promoted, never re-promote
    promoted_into: str = ""             # skill the lesson was folded into ("" if none)
    # Registry tool names the content mentions, extracted at write time. A memory
    # naming a tool that is no longer registered is not delivered.
    tool_refs: list[str] = Field(default_factory=list)
    # Optional write-time classification tags (see configs/memory_tags.json).
    # Empty = untagged. Tags ONLY shape distillation discipline + the dedup
    # near-neighbor search (via tagged_text); they NEVER gate retrieval, so a
    # mis-tag can at worst leave a duplicate uncollapsed, never hide a memory.
    tags: dict[str, list[str]] = Field(default_factory=dict)
    # Extra words for keyword recall only (see ouroboros/core/keyword_pack.py):
    # rare planner-keyword words of the tasks that wrote this memory, plus rare
    # words a merge dropped from the text. Never embedded, never rendered.
    keyword_pack: list[str] = Field(default_factory=list)
    # Short ring buffer (last few) of the Judge's harm evidence, so a periodic
    # scope-amend can narrow the memory's applicability to exactly the cases
    # where it misfired ("give it a chance" instead of retiring). Capped.
    recent_harm_notes: list[str] = Field(default_factory=list)

    def record_retrieval(self, times: int = 1) -> None:
        """Count entering a candidate pool. Does NOT touch score or last_accessed.

        Deliberately separate from record_access: being RECALLED is not evidence
        about quality (it only says the query was similar), so it must not move
        the retrieval prior. It is evidence about COST — the entry occupied a
        candidate slot and the curator's prompt — which is what dead-weight
        judgement needs.
        """
        if times > 0:
            self.retrieved_count += times

    def record_access(
        self, was_useful: bool, contribution: str = "", severity: float = 1.0
    ) -> None:
        """Update score + success/failure counters after the memory is INJECTED.

        ``score`` stays a soft retrieval-ordering prior (Laplace-smoothed drift).
        success_count/failure_count accumulate the in-play subtask's outcome so
        periodic governance has a count-based signal (not just the scalar score).

        ``was_useful`` is the in-play SUBTASK's outcome, which says nothing about
        whether THIS memory helped or misled: a memory that steered the verdict
        wrong still rides a successful subtask up. So when the Judge attributed a
        ``contribution`` for this memory, that attribution decides the drift and
        the outcome only breaks the tie on ``neutral``. Without it, a memory whose
        ``recent_harm_notes`` already record the harm keeps gaining score and
        stays retrievable.

        Harm outweighs help per event (see ``_SCORE_DRIFT``): one wrong recall
        costs more than one right recall earns, so a memory that is usually fine
        but occasionally decisive-wrong still drifts down.

        NOTE this fires only for memories that survived curation and reached the
        subtask. Candidate-pool appearances are counted by record_retrieval.
        """
        self.access_count += 1
        self.last_accessed = now()
        if was_useful:
            self.success_count += 1
        else:
            self.failure_count += 1
        drift = contribution_drift(contribution, was_useful, severity)
        self.score = max(0.0, min(1.0, self.score + drift))

    def record_contribution(
        self, contribution: str, note: str = "", frozen: bool = False
    ) -> None:
        """Accumulate the Judge's per-subtask CONTRIBUTION attribution.

        Orthogonal to record_access (which tracks subtask outcome): a memory may
        be in play on a successful subtask yet not be the decisive factor. Only
        "useful"/"harmful" move the counters; "neutral"/unknown is a no-op.
        When marked "harmful", a short evidence ``note`` is retained (capped at
        the last 3) so a later scope-amend knows WHERE it misfired.

        ``frozen`` additionally bumps the frozen_* mirror, so a frozen run's
        contribution stays identifiable as a subset of the normal counters.
        """
        if contribution == "useful":
            self.useful_count += 1
            if frozen:
                self.frozen_useful_count += 1
        elif contribution == "harmful":
            self.harmful_count += 1
            if frozen:
                self.frozen_harmful_count += 1
            note = (note or "").strip()
            if note:
                self.recent_harm_notes.append(note)
                # Keep only the most recent few — this is a hint for scope-amend,
                # not an audit log.
                if len(self.recent_harm_notes) > 3:
                    self.recent_harm_notes = self.recent_harm_notes[-3:]


def tagged_text(memory: "Memory") -> str:
    """Derived text = tag prefix + content, used ONLY for embedding / keyword
    recall, NEVER written back into Memory.content.

    Prefixing the controlled tag values lifts the cosine similarity of same-cell
    lessons (and lowers it across cells), so the write-time dedup near-neighbor
    search collapses true duplicates more readily without polluting the stored
    content or the keyword full-text body. When the memory carries no tags this
    is exactly `memory.content` (so callers can use it unconditionally).
    """
    tags = getattr(memory, "tags", None) or {}
    if not tags:
        return memory.content
    parts: list[str] = []
    for axis, values in tags.items():
        vals = [v for v in (values or []) if v]
        if vals:
            parts.append(f"{axis}: {', '.join(vals)}")
    if not parts:
        return memory.content
    return f"[{' | '.join(parts)}]\n{memory.content}"


class Experience(BaseModel):
    """A complete execution trajectory with distilled insights.

    Experiences are the raw material from which memories are distilled.
    """

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    task_id: str
    trajectory: list[dict[str, Any]]    # Full execution trace (list of AgentStep dicts)
    outcome: TaskOutcome
    distilled_principles: list[str] = Field(default_factory=list)
    embedding: Optional[list[float]] = None  # For semantic deduplication
    is_active: bool = True              # Soft-delete / retirement support
    metric_score: Optional[float] = None
    token_usage: int = 0                # Total tokens consumed
    # Explicit cost views. ``token_usage`` remains the legacy, final-attempt-only
    # provider total for report compatibility.  The fields below include
    # reasoning separately and can span every task-level replan attempt.
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    accounted_tokens: int = 0           # prompt + completion + reasoning
    all_attempt_prompt_tokens: int = 0
    all_attempt_completion_tokens: int = 0
    all_attempt_reasoning_tokens: int = 0
    all_attempt_accounted_tokens: int = 0
    attempt_costs: list[dict[str, Any]] = Field(default_factory=list)
    duration_seconds: float = 0.0
    created_at: datetime = Field(default_factory=now)

    # --- Observability records (filled by Worker, persisted to trajectory) ---
    # The aggregated final answer the Judge graded.
    final_answer: Optional[str] = None
    # The task-level grade diagnosis (from grade_task; success/failure reasoning).
    diagnosis: str = ""
    # Deterministic delivery-contract findings on ``final_answer`` (see
    # ouroboros/core/delivery.py): missing/malformed required artifact, and paths
    # the task requires that no sandbox tool was seen touching. Persisted so a
    # case study can separate "wrong answer" from "right work, wrong delivery"
    # WITHOUT re-running the offline verifier. None when the dataset declares no
    # contract.
    delivery_check: Optional[dict[str, Any]] = None
    # The plan-stage "scene" the Manager synthesized (one sentence on what the
    # task must accomplish or decide); persisted for case-study.
    scene: str = ""
    # Hybrid-recall keywords the Manager enumerated at plan stage; persisted for
    # case-study.
    keywords: list[str] = Field(default_factory=list)
    # Task-level classification tags the Planner emitted (subset of the
    # memory_tags taxonomy at axis level="task"); empty when tagging disabled.
    # Persisted for case-study / offline analysis of tag-biased recall.
    task_tags: dict[str, list[str]] = Field(default_factory=dict)
    # The task-level reusable failure tip the Judge produced on a non-success
    # grade (verdict.memory).
    grade_memory: str = ""
    # Per-subtask records: what was injected, curation reasoning, toolforge
    # events, the result, and the per-subtask Judge inspection.
    subtask_records: list[dict[str, Any]] = Field(default_factory=list)
    # Raw planning replies and parse/recovery results, grouped by rolling round.
    planner_records: list[dict[str, Any]] = Field(default_factory=list)
    planning_assets: dict[str, Any] = Field(default_factory=dict)
    # Aggregated across all subtasks: what the Manager ACTUALLY retired this run
    # (each entry: kind/ref/action/evidence/subtask_index).
    executed_retirements: list[dict[str, Any]] = Field(default_factory=list)
    # Periodic cross-task evolution events that fired during/after this task
    # (pairwise merge / governance sweeps); persisted so they show up in a replay.
    governance_events: list[dict[str, Any]] = Field(default_factory=list)
    # Skills and tools created from this task after it passed (see
    # ouroboros.runtime.task_assets).
    asset_production: dict[str, Any] = Field(default_factory=dict)
    asset_review: dict[str, Any] = Field(default_factory=dict)
    asset_drafts: list[Any] = Field(default_factory=list, exclude=True)
    # Subtask index -> its AgentSteps, for task-level asset creation. Not saved.
    subtask_steps: dict[int, list[Any]] = Field(default_factory=dict, exclude=True)
    # The OBJECTIVE score for this episode as a flat record (see
    # ouroboros.core.verifier.VerifierScore.as_record). Carries the status too, so
    # a reader can tell "scored 0" from "no verifier for this item" from "the
    # scorer broke" — the distinction the whole design rests on. None means the
    # reward was not in the loop at all for this run (the ablation).
    verifier_score: Optional[dict[str, Any]] = None
    # Initial score used for learning; verifier_score remains the final result.
    feedback_score: Optional[dict[str, Any]] = None

    # --- Attempt accounting: pass@1 kept SEPARATE from the final outcome -------
    # Upstream SkillsBench states "No retries for main conditions" while this
    # framework allows task-level replans, so a number reported off the FINAL
    # outcome is not comparable to upstream's. These fields let both be reported
    # from the same run: `first_attempt_outcome` is the grade of attempt 1 and
    # never changes, while `outcome` may improve through replans.
    #
    # This matters more than a bookkeeping nicety here: replans are triggered by
    # the Judge's own non-success verdict, and that verdict has a measured ~65%
    # false-positive rate, so the retry population is itself selected by a noisy
    # signal.
    first_attempt_outcome: Optional[str] = None
    # 1 for a task solved (or given up on) without a replan; N after N-1 replans.
    attempts: int = 1

    # --- LLM latency profiling (filled by Worker from LLMClient.call_log) ---
    # Per-phase aggregate of LLM call latency for THIS task. Each value:
    # {count, total_s, avg_s, max_s, total_tokens}. Pure observability.
    llm_phase_stats: dict[str, Any] = Field(default_factory=dict)
    # Raw per-call log for this task (phase / elapsed_s / tokens / model / ok).
    llm_calls: list[dict[str, Any]] = Field(default_factory=list)


class Task(BaseModel):
    """An input task to be solved by the agent."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    query: str                          # The main question or instruction
    context: dict[str, Any] = Field(default_factory=dict)
    constraints: list[str] = Field(default_factory=list)
    ground_truth: Optional[str] = None  # For evaluation
    # Frozen runs with --frozen-asset-gt only: the answer for the Judge's asset
    # pass (5.2). Never serialized; the answer-grading path never reads it.
    asset_ground_truth: Optional[str] = Field(default=None, exclude=True, repr=False)
    created_at: datetime = Field(default_factory=now)


# ---------------------------------------------------------------------------
# Supporting Types
# ---------------------------------------------------------------------------


class ToolResult(BaseModel):
    """Result of executing a tool in the sandbox."""

    tool_name: str = ""
    success: bool
    output: str = ""
    error: str = ""
    exit_code: int = 0
    execution_time: float = 0.0         # Seconds
    # Optional base64 data URLs (e.g. "data:image/jpeg;base64,...") that the
    # Executor should surface to the MODEL as a multimodal image_url block on the
    # next turn. This is how a tool gives the model actual EYES (vs. handing it a
    # file path it cannot open). Empty for ordinary text-only tools.
    image_data_urls: list[str] = Field(default_factory=list)


class AgentStep(BaseModel):
    """A single step in the agent's execution trajectory."""

    step_type: StepType
    content: str                        # The thought, action, or observation content
    content_source: Optional[ContentSource] = None  # tool_output vs model_text (observability)
    tool_name: Optional[str] = None     # If step_type == ACTION
    tool_input: Optional[dict[str, Any]] = None
    tool_result: Optional[ToolResult] = None
    timestamp: datetime = Field(default_factory=now)
    token_usage: int = 0


# ---------------------------------------------------------------------------
# LLM Response Types
# ---------------------------------------------------------------------------


class LLMResponse(BaseModel):
    """Structured response from an LLM call."""

    content: str
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    # Reasoning ("thinking") tokens the model burned but did NOT surface as
    # visible content. Reported by the backend under
    # usage.completion_tokens_details.reasoning_tokens; NOT included in
    # total_tokens. Pure observability so per-phase thinking cost is measurable.
    reasoning_tokens: int = 0
    # Provider-reported prompt-cache hits, when available. Pure observation.
    cached_prompt_tokens: int = 0
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    finish_reason: str = ""


class ToolCallRequest(BaseModel):
    """A tool call request extracted from LLM response."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)

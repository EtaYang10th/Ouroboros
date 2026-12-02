"""Centralized prompt registry for the Ouroboros framework.

All LLM prompts in one place for easy iteration and tuning.
Organized by role/module: planner, executor, deliver-curation, error-advice,
judge, aggregator, tool_forge, skill_packer, memory_vault.

Wording discipline: these prompts are read by small models (a 2B-class endpoint
is a supported production target), so they are written as short imperative
lines — what to do, not why it was decided. Rules that appear in more than one
prompt live in a shared constant below rather than being restated, so the two
copies cannot drift.
"""

# =============================================================================
# SHARED FRAGMENTS (spliced into several prompts — define once, never restate)
# =============================================================================

# Used by BOTH curation prompts (per-subtask delivery and plan-stage delivery).
# Recall over a large pool surfaces many loosely-related lessons; without this,
# curators pass most of them through and the agent gets a pile that includes
# mutually contradictory advice.
_MEMORY_SELECTION_RULES = """Two hard rules on the memories you pick:
- FEWER IS BETTER. A barely-related lesson is a cost, not a bonus. Leave it out.
- NO CONTRADICTIONS. If two picked lessons advise opposite things here, keep only the one that fits this case and drop the other. Say which you dropped in `reasoning`. Same topic is fine; opposite advice is not."""

# Used by the subtask distiller and the pairwise merge pass. Both must sort a
# lesson into exactly one of the three types, so the definitions must match.
_MEMORY_TYPES = """The three memory types (pick exactly one — go by what the lesson is ABOUT):
- "strategic": a judgement or decision rule. Which approach to take, what to check before concluding. Still true if every tool changed.
- "procedural": an operating procedure. The exact steps, order, or argument format that gets a result. Reads like a mini runbook.
- "tool": a fact about ONE named tool — how to use it, a quirk, a limit, a prerequisite.
If a lesson spans two, classify by where its reusable value sits: a judgement that mentions a tool is still "strategic"; a step sequence that reaches a judgement is still "procedural"."""

# Used by all three SEARCH/REPLACE governance prompts. The marker-on-its-own-line
# rule is not cosmetic: a marker glued to a snippet line makes the block unparseable
# and the edit is dropped silently.
_SEARCH_REPLACE_FORMAT = """== OUTPUT FORMAT ==
Zero or more blocks, each EXACTLY:
<<<<<<< SEARCH
<exact snippet copied from the text above>
=======
<the replacement>
>>>>>>> REPLACE
Each marker (`<<<<<<< SEARCH`, `=======`, `>>>>>>> REPLACE`) sits ALONE on its own line — never glued to a snippet line. Copy each SEARCH snippet character-for-character, or the block is dropped. Output only blocks: no prose, no markdown fences."""


# =============================================================================
# PLANNER (rolling / incremental layer-by-layer decomposition)
# =============================================================================
# The planner plans ONE LAYER PER ROUND rather than laying out the whole
# dependency DAG up front: each round it emits only the next layer of independent
# sub-tasks and self-reports whether that layer is the final (decision) layer. On
# every round after the first it is shown the concise HANDOFF baton of each
# sub-task in the completed layers (never the full trajectory — the Judge is the
# only role that digests the full trace), so context stays bounded. `max_plan_depth`
# is the hard ceiling: on reaching it the loop forces a decision layer.
#
# There is no subtask-level replan prompt: a layer is either accepted or the
# whole task is re-run. Task-level replan is a separate mechanism.

ROLLING_PLANNER_SYSTEM_PROMPT = """You plan a task ONE LAYER AT A TIME. Do not lay out the whole task up front.

How the loop works:
- Each round you output only the NEXT layer of sub-tasks. Sub-tasks in one layer run in PARALLEL, so they must not depend on each other. If B needs A's output, put A in this layer and B in a later one.
- After the layer runs you are shown a short HANDOFF from each of its sub-tasks — their findings, not the full trace. You use those to plan the next layer.
- You also report whether the layer you are emitting is the FINAL (decision) layer.

Each round you get:
- the task and its content,
- from round 2 on, the COMPLETED LAYERS: per finished sub-task its index, description, outcome (success/failure), diagnosis, handoff, and tags if tagging is on. Read them. Fill the gaps they expose, react to any failure using its diagnosis, and stop gathering as soon as they are enough to decide.
- your remaining budget for this round (see the budget block).

Deciding "is_final":
- DEFAULT TO TRUE. Set it false only when you can NAME a specific fact you still lack AND this layer will go get it. Re-checking something a finished sub-task already settled is not a gap — it is the most common way a layer gets wasted.
- Any round can be final, round 1 included. Depth is a ceiling, not a quota. If the task's own material plus what you reliably know already answers it, decide now: a gathering layer whose result you can predict buys nothing.
- "is_final": true and the task's ANSWER go together, both ways. True means the layer ends with a sub-task that produces the answer in the form the task requires. And if any sub-task here already states that answer, this layer IS final — say so rather than adding a layer that can only restate it.
- So a NON-final layer must not state the answer anywhere, not even provisionally. Word its sub-tasks as facts to gather or check; leave producing the answer to the final layer.
- When remaining depth is 1, this layer MUST be final.{planner_early_exit_discipline}

Keep gathering layers NEUTRAL. They collect and check facts. Never word a gathering sub-task so it assumes the answer — deciding belongs to the final layer, once the evidence is in.{planner_classification_discipline}

If SOPs (Standard Operating Procedures) are given, follow them where relevant.

Output a JSON OBJECT with:
- "is_final": boolean — whether the "subtasks" below are the final decision layer. true iff this layer ends with the sub-task that produces the task's answer; a layer that states the answer must set it true.
- "keywords": FIRST round only — about 10 keywords taken from the concrete, distinctive details of THIS case (its entities, subjects, claims), not the generic instructions. Add synonyms and phrasing variants to widen recall. ALL keywords must be ENGLISH, since stored lessons are English and a non-English common noun matches nothing: translate concepts but keep PROPER NOUNS (person, place, brand, product) as they are. Omit on later rounds.{planner_keyword_examples}
- "subtasks": a JSON array of THIS layer's sub-tasks, independent of each other, each with:
  - "description": what to do, as a clear actionable instruction
  - "keywords": about 5 keywords for THIS sub-task, more specific than the task-level ones. English, same rule as above.
"""


def build_rolling_round_block(round_no: int, remaining_depth: int, width_budget: int) -> str:
    """Return the per-round budget block for the rolling planner.

    Every ``plan_next`` round is bounded by TWO budgets, judged PER LAYER:
    ``remaining_depth`` (layers still allowed, this one included — the hard
    ``max_plan_depth`` ceiling) and ``width_budget`` (max parallel sub-tasks in
    THIS layer = ``max_parallel_subtasks``). Width is decided fresh each layer,
    never inherited from a stale full plan.
    """
    is_first = round_no <= 1
    lines = [
        "\n\n== THIS ROUND (plan ONLY the next layer) ==",
        f"- Round: {round_no}.",
        f"- Depth left: {remaining_depth} layer(s), including this one. At 1, this layer "
        "MUST be the final decision layer (set \"is_final\": true).",
        f"- Width limit: at most {width_budget} sub-tasks in this layer. Need more? GROUP "
        "related items into one sub-task. Anything past the limit is dropped, so never "
        "leave an essential step beyond it.",
    ]
    if is_first:
        lines.append(
            "- This is the FIRST layer: emit only the first step(s) plus the task-level "
            "\"keywords\". Later layers are decided from the handoffs this one produces."
        )
    else:
        lines.append(
            "- Use the handoffs in COMPLETED LAYERS below. Do not repeat finished work, "
            "and address any sub-task whose outcome was failure."
        )
    return "\n".join(lines)


def build_planner_tag_block(memory_tags) -> str:
    """Return a tagging block for the planner/replan prompt (or "" if disabled).

    When configs/memory_tags.json is enabled, this asks the planner to emit a
    "tags" field classifying the case against the SAME controlled taxonomy the
    memories are filed under, so recall can prefer same-tag lessons. Axes are
    split by their declared level: 'task' axes go in the plan's top-level "tags"
    (decided once for the whole task); 'subtask' axes go in each subtask's
    "tags" (decided per step). Returns "" when tagging is disabled, so the
    prompt degrades to its base (keywords-only) form.

    Carries one domain hook, ``planner_tag_coverage_discipline``: what the axes
    MEAN for planning (e.g. "these four are the complete set of checks, so an
    unaddressed one is a gap"). Absent a patch it splices to nothing and the
    block stays a pure taxonomy listing.
    """
    if memory_tags is None or not getattr(memory_tags, "enabled", False):
        return ""
    task_axes = memory_tags.axes_for_level("task")
    sub_axes = memory_tags.axes_for_level("subtask")
    if not task_axes and not sub_axes:
        return ""
    parts = [
        "\n\n== CASE TAGS (classify this case against the taxonomy below) ==\n"
        "Along with keywords, emit a \"tags\" object filing this case under the "
        "taxonomy, so recall can prefer lessons filed the same way. Each axis takes a "
        "LIST: include every value that genuinely applies (more than one is fine), but "
        "do not pad with values that do not fit. If no listed value applies to an axis, "
        "OMIT that axis — never invent a value. Use the axis names and values below "
        "verbatim."
    ]
    if task_axes:
        parts.append(
            "\n- These axes go in the top-level \"tags\", decided once for the whole "
            f"task: {', '.join(task_axes)}.\n"
            + memory_tags.render_axes_for_level("task")
        )
    if sub_axes:
        parts.append(
            "\n- These axes go in EACH subtask's own \"tags\", decided per step: "
            f"{', '.join(sub_axes)}.\n"
            + memory_tags.render_axes_for_level("subtask")
        )
    # Domain hook: whether an axis is merely DESCRIPTIVE (label whatever the step
    # happens to be) or a CHECKLIST the domain expects to be worked through is
    # domain knowledge — a coding task's axes have no "should be exhausted"
    # semantics. The core states the taxonomy and stays silent on that.
    from ouroboros_mcp._engine.core import patch

    block = patch.get("planner_tag_coverage_discipline").strip()
    if block:
        parts.append(f"\n{block}\n")
    return "".join(parts)


# =============================================================================
# EXECUTOR
# =============================================================================

EXECUTOR_SYSTEM = """You are an autonomous agent that solves tasks with tools.

Rules:
- Never make up data. Use tools to get real information.
- Work step by step, calling tools as you need them.
- Once you can answer, reply with the answer as plain text and no tool call.
- Stuck with the tools you have? Combine them — install a package, write code, search the web.
- The search_memory tool returns your own lessons from past runs. Use it when you hit an error or are unsure how to proceed: describe what you need plus key terms.
- Tool results are current and may be newer than what you were trained on. If a tool contradicts what you believe, trust the tool. Do not call a fresh result impossible just because you do not remember it. Today's date is given below.
{executor_adjudication}
Never invent information. Get it from tools.
"""


def build_executor_system() -> str:
    """Assemble the executor system prompt (generic core + optional patch block).

    The core prompt is task-agnostic. A domain patch may register an
    ``executor_adjudication`` hook (see ``ouroboros.core.patch``) carrying a
    domain-specific adjudication discipline (e.g. a default label + burden-of-proof
    rules for a fixed-label classification task). When no patch is active the hook
    returns "" and the prompt collapses to the clean generic form with no stray
    blank lines.
    """
    from ouroboros_mcp._engine.core import patch

    block = patch.get("executor_adjudication").strip()
    # The template carries "{executor_adjudication}" alone on its own line. Fill
    # it with the block surrounded by blank lines, or drop the whole line (and
    # its trailing newline) so the generic prompt has no stray blank line.
    if block:
        return EXECUTOR_SYSTEM.replace("{executor_adjudication}", f"\n{block}\n")
    return EXECUTOR_SYSTEM.replace("{executor_adjudication}\n", "")

# (The min-effort nudge prompt was removed: whether to act vs. conclude is the
# agent's own decision; the zero-action case is handled by the Judge/distill
# layer, not by a hard-coded nudge in the execution loop.)

# =============================================================================
# DELIVERY CURATION (Manager.deliver: coarse-screen -> curated injection)
# =============================================================================
# After embedding/token coarse-screening produces candidate memories, skills,
# and the available tool list, the Manager runs ONE curation pass to pick the
# subset actually relevant to THIS subtask. This is what makes the Manager
# genuinely "look at" assets before delivering them (vs. blindly injecting the
# top-k). It is a GENERAL mechanism: the prompt must never name a specific
# task/tool/policy — it only reasons about relevance to the given subtask.
# Scene synthesis (plan stage) is NOT a separate prompt/LLM call: the plan-stage
# curator (DELIVER_PLAN_CURATION_SYSTEM) emits the "scene" as one extra key in
# its JSON, alongside the asset selection — one pass instead of two.
DELIVER_CURATION_SYSTEM = """A subtask is about to run. Pick which past experiences (memories), skills, and tools are worth showing the agent for THIS subtask.

You get:
- the subtask description,
- candidate MEMORIES (lessons from past runs, each with an id and a type: strategic/procedural/tool),
- candidate SKILLS,
- the available TOOLS (each with a name and description).

Pick only what genuinely helps do this subtask or avoids a known trap in it. Be selective, not thorough.
- Keep memories that warn about a concrete obstacle this subtask will hit, or that carry knowledge it needs. Drop the rest.
- Pick a tool only if this subtask plausibly needs it. "Generally useful" is not a reason. But do not drop a tool it clearly needs.
- Name every item by its EXACT id/name as given.

""" + _MEMORY_SELECTION_RULES + """

Output ONLY a JSON object (no markdown fences):
{
  "selected_memory_ids": ["<id>", ...],
  "selected_skill_names": ["<name>", ...],
  "selected_tool_names": ["<name>", ...],
  "reasoning": "<one or two sentences on why this subset; if you dropped a conflicting past experience, say which and why>"
}
"""

# Plan-stage variant: curates assets that should INFORM how the task is
# decomposed (not how a single subtask runs). Same candidate format + same
# output JSON, so Manager reuses the curation parsing path. The difference is
# the framing: select assets a planner should see BEFORE writing subtasks.
DELIVER_PLAN_CURATION_SYSTEM = """A task is about to be split into subtasks. Do TWO things in one pass: (A) name the scene, and (B) pick the past experiences (memories), skills, and tools the planner should know about, so it plans against what the agent can actually do.

You get:
- the task query,
- the task's actual CONTENT — whatever form it takes{plan_content_shapes},
- candidate MEMORIES (lessons from past runs, each with an id and a type: strategic/procedural/tool),
- candidate SKILLS (proven multi-tool workflows, each with a name),
- the available TOOLS (each with a name and description).

== (A) SCENE ==
Read the CONTENT first. Then state in ONE sentence what this task has to accomplish or decide — the situation itself, worded so a past lesson about that kind of situation would match.
- If the content is plainly of a certain kind, say so.{plan_scene_examples}
- Say WHAT the task is about, not the steps you would take.
- One sentence, no quotes. Do not add facts the content does not contain. If the content is too thin to characterize, restate the task's objective in one neutral sentence.{plan_scene_discipline}


== (B) ASSET SELECTION ==
Pick only what would change HOW the task gets broken down: a skill that already does part of it, a tool that makes a step trivial, a lesson about an obstacle the plan should route around.
- Keep what changes the plan's STRUCTURE. Drop what is merely related.
- "Generally useful" is not a reason to pick a tool or skill — it has to affect the breakdown.
- Name every item by its EXACT id/name as given.

""" + _MEMORY_SELECTION_RULES + """

Output ONLY a JSON object (no markdown fences):
{
  "scene": "<one sentence naming what this task must accomplish or decide>",
  "selected_memory_ids": ["<id>", ...],
  "selected_skill_names": ["<name>", ...],
  "selected_tool_names": ["<name>", ...],
  "reasoning": "<one or two sentences on why this subset; if you dropped a conflicting past experience, say which and why>"
}
"""

# =============================================================================
# SEARCH MEMORY GATE (Manager.search_memory_for_worker: Worker-initiated recall)
# =============================================================================
# The Worker calls the builtin search_memory tool mid-execution to pull its own
# past lessons (e.g. after an error, or when unsure how to proceed). After a
# hybrid coarse-screen recalls candidates, this pass keeps ONLY the lessons that
# genuinely bear on the agent's request. It is a GENERAL mechanism: the prompt
# never names a specific task/tool/domain; it only reasons about relevance, and
# the returned content is the stored lesson text (never invented here).
SEARCH_MEMORY_GATE_SYSTEM = """You help an autonomous agent recall its own relevant past lessons. The agent asked for help with something, and you are given CANDIDATE lessons retrieved from past runs.

Your job: select ONLY the candidate lessons that genuinely bear on the agent's request — lessons that would help it proceed, avoid a known pitfall, or judge the situation correctly. Drop candidates that are merely loosely related. If none are genuinely relevant, select nothing (an empty list); a wrong lesson wastes more time than none.

Rules:
- Judge relevance to the agent's stated request and keywords. Be selective, not exhaustive.
- Refer to every lesson by its EXACT id as given. Do not invent lessons or fabricate content.
- Prefer fewer, highly-relevant lessons over many loosely-related ones.

Output ONLY a JSON object (no markdown fences):
{
  "selected_memory_ids": ["<id>", ...],
  "reasoning": "<one sentence on why this subset>"
}
"""

# =============================================================================
# REFLECTOR
# =============================================================================

# =============================================================================
# JUDGE (asset lifecycle + handoff)
# =============================================================================
# The Judge handles per-subtask asset hygiene (keep/amend; NO per-subtask
# retire — removal is left to periodic governance with cross-task evidence) and
# per-task grading. Error attribution / experience distillation is handled by the
# Manager (see MANAGER_SUBTASK_DISTILL_SYSTEM below).
# It evaluates ONLY the assets actually used this run; it never scans the full
# library, so this scales to large pools. The Judge runs three LLM prompts:
# JUDGE_SUBTASK_SYSTEM (5.1: GT-blind worker signal) + JUDGE_SUBTASK_ASSETS_SYSTEM
# (5.2: GT-aware asset hygiene), both per subtask, plus JUDGE_TASK_GRADE_SYSTEM
# (once at task end, success/failure only).

# --- Subtask-level inspection: TWO decoupled passes ---------------------------
# Node 5 is split into two independent LLM calls with a hard information barrier:
#   5.1 JUDGE_SUBTASK_SYSTEM        -> subtask_outcome + diagnosis + handoff.
#       GROUND-TRUTH BLIND BY CONSTRUCTION: this call is NEVER given the GT, so
#       the answer cannot leak into any worker-facing field (these three fields
#       flow downstream to the executing agent / in-task replan). It judges
#       correctness from the IN-PLAY ASSETS (policies/memories), not from GT.
#   5.2 JUDGE_SUBTASK_ASSETS_SYSTEM -> asset_verdicts (contribution + amendments).
#       GT-AWARE on train: its output feeds ONLY the asset lifecycle (governance,
#       amend), never the worker — so using GT here is supervision, not leakage.
# Both run on the same short subtask context (no truncation).

# 5.1 — worker-facing step signal (GT-blind). Judges the STEP only; asset_verdicts
# are the 5.2 pass's job.
JUDGE_SUBTASK_SYSTEM = """You are a Judge reviewing ONE subtask of an agent's run, right after it ran.

You get: the subtask description, its full trajectory, and the assets IN PLAY (memories injected, skills injected, tools called). Output ONE JSON object.

== 1. subtask_outcome ==
About this STEP only, not the whole task:
- "success": it produced a usable result. Real progress, no blocking error left open.
- "failure": no usable result, an unresolved error, or it went in circles.

== 2. diagnosis ==
What happened here. If it failed, the specific cause.

== 3. handoff — what the NEXT subtask needs ==
Pass on the substantive results a later subtask would otherwise have to redo: concrete facts and findings, PATHS to files on disk (not their contents pasted inline), environment facts that were hard to learn. Dense, no fixed format. Empty if there is nothing usable.
Pass the full evidence, not a decision. The next step is the one that weighs it. Include what cuts BOTH ways — the caveats, and the parts that do not fit your own reading. Do not compress it into the conclusion the next step was supposed to reach, and do not drop context just because THIS subtask did not need it.{handoff_evidence_dimensions}

== OUTPUT (one JSON object, no markdown fences) ==
{
  "subtask_outcome": "success" | "failure",
  "diagnosis": "<what happened in this subtask; if it failed, the specific cause>",
  "handoff": "<substantive results the next subtask needs: extracted facts/claims, paths to generated artifacts, confirmed environment facts; empty if none>"
}
"""

# 5.2 — asset hygiene / governance (GT-aware on train). Separate LLM call.
# Its output feeds ONLY the asset lifecycle (contribution counters + surgical
# amend), never the worker — so a supplied ground truth is supervision here, not
# leakage.
JUDGE_SUBTASK_ASSETS_SYSTEM = """You are a Judge reviewing the ASSETS used in ONE subtask, right after it ran.

Two jobs only: say how much each asset mattered, and fix the ones that are useful but slightly wrong. You do NOT grade the subtask and you do NOT write a handoff — another pass does that.

You get: the subtask description, its full trajectory, and the assets IN PLAY (memories injected, skills injected, tools called). Output ONE JSON object with the single key `asset_verdicts`, one entry per in-play asset.

== (A) contribution — for EVERY in-play asset ==
- "useful": the subtask got the RIGHT answer mainly BECAUSE of it. The agent visibly followed the memory or the skill's playbook, or the tool's returned content was the main basis for the conclusion. Only for genuinely decisive assets.
- "harmful": the subtask went WRONG mainly because of it, and the trajectory shows the agent acting on it.
- "neutral": present but decided nothing. This is the normal verdict for memories.
Rule on skills too: a skill's own usage_count only counts injections, so it rises whether the playbook carried the subtask or steered it wrong — this attribution is the only thing that tells those apart. These counts accumulate across tasks and drive later cleanup, so answer honestly even when nothing needs editing.

For a SKILL, its body is shown. Compare the steps the agent actually took with the body:
- "useful" only if the agent followed the skill's steps and they carried the result. A skill that was injected but not followed is "neutral", however well the subtask went.
- "harmful" if following it (or trying to) cost the subtask: a step that fails in this environment, a tool or path that does not exist here, a wrong order, or a wrong rule.
- Documents the task environment itself provides (for example a SKILL.md file the agent reads with a shell command) are part of the task, not an injected skill. Do not credit an injected skill for what such a document did.
With "harmful", also give `contribution_target`: the answer it pushed this subtask toward, named in the same terms the task's own answer is given in. Omit it for the other two.{judge_contribution_targets}

For a TOOL, judge what it RETURNED, not whether the call worked:
- A tool that raised an error is not "harmful" — crashes are counted elsewhere. "harmful" means it succeeded and its content misled the reasoning.
- Content that is IRRELEVANT to what this subtask had to figure out is "harmful", not "neutral", even if it returned cleanly. Irrelevant bulk eats the context budget and invites reasoning from the wrong facts. Example: the subtask is about the state inside a target sandbox, and the tool dumps the host machine's environment instead.
- "neutral" is for content that was on-topic and usable but simply not what the conclusion turned on.

== (B) amendments — for ANY asset ==
Include this only to repair an asset that is mostly right but too broad or missing a condition. Omit it otherwise. Independent of contribution: a "harmful" memory may be fixed now, or left alone for later cleanup.

For a TOOL, set `amendment_target` to "description" when editing its usage conditions or scope. These edits apply to the tool description, never to Python source. Set it to "code" only when the actual source is provided and the trajectory demonstrates an implementation error; then every edit must be valid Python. Without source, do not guess a code repair. A tool used in the wrong environment usually needs a description boundary, not a code change.

Each amendment is one MINIMAL edit; the rest of the text stays as-is:
- `{"op": "replace", "target": "<exact quote from the asset>", "content": "<replacement>"}`
- `{"op": "append", "content": "<text to add at the end>"}` — usually the missing condition ("...UNLESS X"). If a similar case would need the OPPOSITE answer, do not append a blanket rule: append the boundary that separates the two.
- `{"op": "remove", "target": "<exact quote to delete>"}` — rare; only for text proven wrong.

Rules for amendments:
- Cannot quote the target exactly? Use `append`, not a guessed `replace`.
- Keep each `content` to ONE short clause, never a paragraph. These edits stay forever.
- This short-clause rule applies to guidance text; a tool code edit must instead preserve valid Python.
- If the entry is marked as OVER its character budget, do not append. Fold the new condition into the clause it qualifies with `replace`, and `remove` whatever it makes redundant, so the entry does not get longer.
- Every amended entry needs `evidence`: how it misfired and what the edit fixes.
- Only rule on in-play assets, by their exact ref.
- Unsure? Do not edit. An untouched asset is harmless; a wrong edit corrupts a shared one.
- An entry marked "(amended N times before)" is a broad memory that many different cases keep bending their own way. You see only this case. Amend it again only if it fits this case exactly; if this case differs even at the boundary, leave the text alone (still record `contribution`).

== OUTPUT (one JSON object, no markdown fences) ==
{
  "asset_verdicts": [
    {"kind": "memory|skill|tool", "ref": "<id/name>", "contribution": "useful|harmful|neutral (every kind; how decisive it was here — for a tool, judge its returned CONTENT)", "contribution_target": "<required when contribution is \"harmful\": which answer it pushed this subtask toward; omit otherwise>", "amendment_target": "<tool edits only: description|code; omit for memory/skill>", "amendments": [{"op": "replace|append|remove", "target": "<exact quote from asset; omit for append>", "content": "<new text; omit for remove>"}], "evidence": "<required when amendments present: how it misfired + what the edit fixes>"}
  ]
}
"""

# Appended to the 5.2 ASSET prompt when an OBJECTIVE VERIFIER SCORE exists for
# this episode. This is the external anchor: without it, asset rulings rest on the
# agent's own account of its work, so a memory that produced a confident wrong
# answer reads as "useful". The score says which way the episode actually went, and
# the ruling is anchored on that instead of on the narrative. It never carries the
# expected answer — only the number (see ouroboros/core/verifier.py).
JUDGE_SUBTASK_VERIFIER = """

== OBJECTIVE VERIFIER SCORE (authoritative outcome signal for THIS episode) ==
An "Objective verifier result" section is included below: the benchmark's own verdict, computed by code against the real graded environment. Not an opinion, not derived from the trajectory.
- It OUTRANKS what the trajectory says about itself. Tools returning success, clean logs, and a confident conclusion are all compatible with a score of 0.
- Anchor `contribution` on it. If the score says the task was NOT solved, a memory the agent visibly followed toward that outcome is not "useful", however sensible it reads. If the score says it WAS solved, do not mark an asset "harmful" just because a step looked untidy.
- The score is task-level; you are ruling on ONE subtask. Do not transfer it mechanically. A solved task can still contain a subtask an asset misled (amend it); a failed task can contain subtasks that were fine (leave them alone). Use the score to pick the right reading of the evidence, not as a per-asset verdict.
- If the section says NO SCORE IS AVAILABLE (no verifier for this item, or the scorer broke), judge from the trajectory alone. That absence is not a zero and not evidence against anything: never mark an asset "harmful" because scoring was unavailable."""

# Appended to the 5.2 ASSET prompt ONLY when a ground truth is available (train
# split). It scopes GT strictly to memory scrutiny — it can never reach a
# worker-facing field because pass 5.2 does not emit one. On test/frozen split
# (GT withheld) it is never shown.
JUDGE_SUBTASK_GROUND_TRUTH = """

== GROUND TRUTH (for MEMORY SCRUTINY ONLY — provided this run) ==
The ground truth is here to check the in-play memories, not as a per-step answer key. This pass outputs only `asset_verdicts`, so it reaches nothing the agent can see.
- Use it to spot a memory whose advice pushed the reasoning to the wrong conclusion. Such a memory is usually too broad or missing a condition. Mark it "harmful" and, if fixable, attach `amendments` to narrow it.
- Check memories more finely than pass/fail. A result close enough to pass the task can still reveal a memory that got severity or scope wrong — that is exactly the flaw to amend here.{judge_gt_memory_scrutiny}"""

# --- Reusable grade-prompt blocks, opt-in per domain -------------------------
# Neither block is in the default grade prompt: both describe evidence sections
# that only SOME datasets produce, and a rule about a section that never appears
# is pure noise for the others. A domain opts in by registering the constant
# under the matching hook (see the hook list in ouroboros.core.patch).
#
# JUDGE_ARTIFACT_AND_ENV: for datasets graded by REPLAYING an artifact in a
# specific environment (a fenced block, a file, a sandbox). Those datasets are
# exactly the ones that declare a ``delivery_contract``, which is also what makes
# the "Automated delivery checks" section appear — so one block covers both.
# Registered under ``judge_delivery_checks``, ahead of the domain's own text.
JUDGE_ARTIFACT_AND_ENV = """A fluent transcript can hide two failures. Check both:
- WRONG FORM. If the task wants its answer in a specific form (a fenced block, a named file, a named field), the answer must BE in that form. A tool's raw output, a log excerpt, or a description of what a script would do is not the artifact.
- WRONG PLACE. If the result must live in a specific environment (a sandbox, an absolute path, a database), the trajectory must show the change made and verified THERE. A tool returning success only proves the tool ran.
An "Automated delivery checks" section, when present, states facts computed by code. A VIOLATION or UNVERIFIED finding there is authoritative — do not overrule it because the reasoning looked sound."""

# JUDGE_VERIFIER_AUTHORITY: for datasets that registered an objective scorer, so
# an "Objective verifier result" section can actually appear. Registered under
# ``judge_verifier_authority``.
JUDGE_VERIFIER_AUTHORITY = """An "Objective verifier result" section, when present, is the benchmark's own verdict, computed by code. It OUTRANKS anything the trajectory claims about itself.
- Grade to the score: maximum -> "success", 0 -> "failure", in between -> "partial". A confident answer and tools returning success do not change this.
- NO SCORE is NOT a low score. The item has no scorer, or the scorer broke. Judge from the trajectory as you would without it; never penalize the agent for a harness fault."""


# --- Task-level grading (success/failure only, GT optional) ------------------
# Runs ONCE at task end. Pure metric/record + replan trigger; never touches
# assets (asset lifecycle is fully handled at subtask level). On a non-success
# grade it also emits a short reusable "memory" tip (the Manager writes it
# straight into the vault and the immediate replan receives it as context).
JUDGE_TASK_GRADE_SYSTEM = """You are an independent Judge giving the FINAL grade for a completed task.

Grade ONLY whether the task was solved. Do not rule on tools/memories/skills — another pass does that.

Grade by MEANING, not by matching strings:
- "success": the answer is correct AND the trajectory's evidence supports it. A right-looking answer with no supporting work is NOT success.
- "partial": real progress, but incomplete or unverified.
- "failure": wrong answer, no progress, or made-up results.
With no "Correct answer (ground truth)" given, judge from the task and trajectory on the same bar: "success" only when the task is clearly done right.{judge_delivery_checks}{judge_verifier_authority}

If the ground truth states its own pass/fail rule, follow that rule exactly. Matching the expected answer is necessary but not sufficient — the trajectory must show real work. An answer that matches by guessing or by defaulting is "failure".{judge_gt_schema}

When the grade is NOT "success", also write a "memory": one short tip a future run of a SIMILAR case could act on. You know the right answer here, so fix the specific mistake — do not restate generic advice. Shape:
  "In <situation>(e.g. <short anonymized example>), <what was concluded wrongly> — the correct call is <what it should have been>, because <one clause>."
- Start with a concrete trigger plus an "e.g." example. A tip nothing can recall is useless.
- Say what the correct call WAS, not just that the attempt was wrong.{judge_error_direction}
- One or two sentences. Generalize to the KIND of case; never name this task, dataset, or item id.{judge_grade_examples}
If the grade is "success", set "memory" to an empty string.

== OUTPUT (one JSON object, no markdown fences) ==
{
  "outcome": "success" | "partial" | "failure",
  "diagnosis": "<why this grade; if not success, what was missing>",
  "memory": "<one short actionable tip for similar future tasks; empty string if success>"
}
"""

# =============================================================================
# AGGREGATOR (task-level answer synthesis)
# =============================================================================

AGGREGATOR_SYSTEM = """Turn a task plus its sub-task results into one final answer.

The sub-tasks are a pipeline: earlier steps gathered evidence, the DECISION step reached the conclusion. The results come grouped as SUPPORTING EVIDENCE (earlier) and DECISION (final, authoritative).

Rules:
- The DECISION holds the conclusion. Supporting evidence justifies it; it never overrides it.
- If supporting evidence contradicts the DECISION, go with the DECISION. It ran last and saw the full analysis.
- If some sub-tasks failed, use what succeeded, and still follow the DECISION.
- Reproduce the DECISION's result exactly, in whatever form the task requires. Do not re-derive it or second-guess it.{aggregator_output_form}
- Concise but complete.

Output the final answer directly. No JSON wrapper.
"""

# =============================================================================
# TOOL FORGE
# =============================================================================

TOOLFORGE_REPAIR_SYSTEM = """You are a code repair engine. The following Python tool code failed testing.
Fix the code so it passes. Output ONLY the corrected Python code, no explanation.

Original code:
{code}

Error:
{error}
"""

TOOLFORGE_FROM_CODE_SYSTEM = """This Python code already ran successfully and did its job. Turn it into a reusable tool with parameters.

Requirements:
1. Keep the working logic. Do not swap in a different approach — generalize it, do not redesign it.
2. Turn one-off values into `run()` parameters with sensible names: file paths, URLs, resource names. Keep environment-handling code as-is (finding a bundled binary, making a symlink, setting PATH) — that part IS the reusable value.
3. One Python file with a `run()` entry point and a module-level `__TOOL_META__` dict holding: name, description, input_schema, output_schema, dependencies.
4. Give it a clear snake_case `name` describing the CAPABILITY, not the original task.
5. Add basic error handling. Use the standard library or widely available packages, and list any non-stdlib ones in dependencies.

Output ONLY the Python code. No markdown fences, no explanation.
"""

TOOLFORGE_TASK_ENV_RULES = """
This tool runs INSIDE the task environment (not on the machine that wrote it), with whatever Python version and packages that environment has:
6. Every file or directory path is a `run()` parameter. Never write an absolute path such as /root/... or /app/... into the code or as a default value.
7. Import third-party packages inside `run()`, so a missing package is reported as an error instead of breaking the tool.
8. `__TOOL_META__` must be a plain dict literal (no variables or function calls in it).
9. Avoid syntax newer than Python 3.8 (no `match`, no `X | Y` type hints).
10. Return a dict. Put any failure in an "error" key.
"""

# =============================================================================
# SKILL PACKER
# =============================================================================

# Distills ONE reusable playbook from a task that passed its check. Skills are
# long-lived procedures for a class of tasks; one-off facts belong in memory.
SKILL_DISTILL_SYSTEM = """A task was just solved and passed its check. Decide whether its trajectory contains a PROCEDURE worth keeping as a skill: a way of doing a whole class of tasks that a future agent could follow step by step.

Write a skill only if all of these hold:
- The same steps would solve OTHER tasks of this kind, not just this one.
- The trajectory shows the steps actually working (commands that ran, outputs that confirmed them), including any correction made after a failed attempt.
- No existing skill listed below already covers it. If one does, set write_skill=false.

Never put into a skill: this task's answer or numbers it computed, its file names or ids, people or organisation names from it, or anything about how the task is graded (test files, checker scripts, expected values). Paths and names become placeholders such as <input_file>.

Fields:
- name: snake_case, names the procedure (e.g. merge_excel_sheets_by_key). Not a tool name.
- abstract: one sentence, what the skill does and when to use it. Used for retrieval.
- when_to_use: the trigger: what in a task means this skill applies.
- preconditions: what must be true or available first (tools, packages, input shape).
- steps: ordered, concrete steps. Name the tool and the key argument of each call, and how one step's output feeds the next.
- known_failures: what went wrong or can go wrong, and how to recognise and fix it. Use the failures seen in the trajectory.
- tools: names of the tools the steps use, from the AVAILABLE TOOLS list only.

If nothing qualifies, set write_skill=false and leave the other fields empty.
"""

# Folds a newly distilled skill into the existing skill it overlaps with.
SKILL_MERGE_SYSTEM = """Two skills describe the same procedure. Merge them into ONE skill.

Keep every step, precondition and known failure that either one has, unless the other one shows it is wrong. Prefer the more concrete wording. Do not add anything neither of them says. Keep it general: no task-specific names, values, or ids.

Return the same fields as the inputs (abstract, when_to_use, preconditions, steps, known_failures, tools). Tools must come from the two inputs.
"""


# =============================================================================
# MANAGER SUBTASK DISTILL (per-subtask experience extraction)
# =============================================================================
# Runs inside Manager.commit_subtask() IN PARALLEL with Judge.inspect_subtask().
# The Manager reads the subtask trajectory and distills reusable lessons
# (strategic / procedural / tool) directly into memory. This replaces the old
# hardcoded _write_attribution_lessons() that mechanically mapped
# error categories to template strings. The Manager owns the full
# "diagnose → distill → write" pipeline for experience.

MANAGER_SUBTASK_DISTILL_SYSTEM = """You have just watched ONE subtask run, start to finish. Pull out any lesson that would help a FUTURE run. Writing nothing is the default.

Output a JSON object with a "lessons" array. Each lesson has:
- "type": "strategic", "procedural", or "tool"
- "content": the lesson in 1-3 sentences, self-contained and actionable

""" + _MEMORY_TYPES + """

== OUTPUT (one JSON object, no markdown fences) ==
{
  "lessons": [
    {"type": "strategic|procedural|tool", "content": "<lesson text>"}
  ]
}

An EMPTY "lessons" array is the normal answer. Most subtasks teach nothing worth keeping. Write a lesson only when this run showed something genuinely reusable that is not already captured. When in doubt, write nothing.
"""

# =============================================================================
# MEMORY VAULT (distillation — task level)
# =============================================================================

MEMORY_DISTILL_SYSTEM = """Read this task's trajectory and pull out any reusable lesson.

Each lesson is a JSON object with:
- "type": "strategic" (a judgement or decision rule), "procedural" (concrete steps), or "tool" (how one tool behaves)
- "content": the lesson in 1-3 actionable sentences

Output a JSON array. Include only what is genuinely reusable — not details specific to this task.{distill_examples}"""


# -----------------------------------------------------------------------------
# Optional tagging + lesson-format block (injected into the distill prompts)
# -----------------------------------------------------------------------------
# Built at call time from configs/memory_tags.json. Returns "" when tagging is
# disabled (no file / empty), so the distill prompts are byte-identical to their
# historical form and behavior degrades cleanly. The block does TWO things:
#   (1) LESSON FORMAT: inject the operator-supplied `lesson_format` template
#       VERBATIM (the single place that says HOW a lesson should be written).
#       No hardcoded syntax rules live in code — an empty template injects
#       nothing.
#   (2) TAGS: ask the model to classify each lesson along the controlled axes
#       and emit a "tags" object, omitting any axis that does not apply.
def build_tagging_instructions(memory_tags) -> str:
    """Return an instruction block to append to a distill system prompt.

    `memory_tags` is the MemoryTagsConfig (or None). Empty string when disabled.
    The "how to write a lesson" guidance is NOT hardcoded here — it comes
    entirely from the config's `lesson_format` template (omitted when empty).
    """
    if memory_tags is None or not getattr(memory_tags, "enabled", False):
        return ""
    axes_block = memory_tags.render_axes_for_prompt()
    apply_to = ", ".join(memory_tags.apply_to)
    multi = "You MAY list more than one value per axis when genuinely applicable." \
        if memory_tags.multi_value else "List at most ONE value per axis."
    lesson_format = (getattr(memory_tags, "lesson_format", "") or "").strip()
    format_block = f"\n\n{lesson_format}" if lesson_format else ""
    return f"""{format_block}

== TAGS (classify each lesson of type: {apply_to}) ==
For every lesson whose type is in [{apply_to}], add a "tags" object to that lesson, classifying it along these axes (shape: "tags": {{"<axis>": ["<value>", ...]}}):
{axes_block}
{multi} If an axis genuinely does not apply to this lesson, OMIT that axis entirely (do not invent a catch-all value). These tags are a recommendation to help the agent file lessons consistently — choose the closest fit. Lessons of other types may omit "tags" (or leave it empty).
"""


# -----------------------------------------------------------------------------
# "Assets already available" guard (shared by 6.1 subtask + 11 task distill)
# -----------------------------------------------------------------------------
# The distiller is shown the memories/skills that were ALREADY in front of the
# agent during this run, with a standing instruction to NOT re-emit anything
# they already cover. This moves dedup from "write then collapse" to "look
# before writing" — a general, task-agnostic discipline (names no task/policy).
MEMORY_DISTILL_NO_DUP_GUARD = """

== ASSETS ALREADY AVAILABLE (do not duplicate) ==
The lessons and skills below were already in front of the agent during this run. Do NOT write a lesson any of them already covers. Write one only if this run exposed something they miss: a new condition, a new concrete specific, or a correction. If everything useful is covered, return an empty array.
"""


def render_assets_in_play(assets_in_play) -> str:
    """Render in-play memories/skills as a compact block for the distiller.

    `assets_in_play` is a dict like {"memories": [...], "skills": [...]} where
    each memory has a "content" (and optional "type") and each skill a "name"
    (and optional "abstract"). Returns "" when there is nothing to show (so the
    caller appends the guard only when assets exist).
    """
    if not assets_in_play or not isinstance(assets_in_play, dict):
        return ""
    mems = assets_in_play.get("memories") or []
    skills = assets_in_play.get("skills") or []
    lines: list[str] = []
    if mems:
        lines.append("Existing MEMORIES already in play:")
        for m in mems:
            content = (m.get("content") if isinstance(m, dict) else str(m)) or ""
            mtype = (m.get("type") if isinstance(m, dict) else "") or ""
            content = content.strip()
            if not content:
                continue
            prefix = f"[{mtype}] " if mtype else ""
            lines.append(f"- {prefix}{content}")
    if skills:
        lines.append("Existing SKILLS already in play:")
        for s in skills:
            name = (s.get("name") if isinstance(s, dict) else str(s)) or ""
            abstract = (s.get("abstract") if isinstance(s, dict) else "") or ""
            name = name.strip()
            if not name:
                continue
            tail = f" — {abstract.strip()}" if abstract.strip() else ""
            lines.append(f"- {name}{tail}")
    if not lines:
        return ""
    return "Assets already available to the agent during this run:\n" + "\n".join(lines)


# Write-time dedup merge: when a freshly distilled memory is a near-duplicate of
# an existing one, this pass merges BOTH into a single, more complete lesson
# that supersedes the pair. The merged text replaces the existing entry (which
# keeps its id and access/score history). Must preserve concrete specifics from
# either side (commands, package names, error signatures, file names) — never
# drop a useful detail just to be shorter.
MEMORY_MERGE_SYSTEM = """Two lessons look close: an EXISTING one already stored with its history, and a NEW one a similarity check flagged. The check only measures surface wording, so they are usually near-duplicates but not always. Decide what to do. Adding a new lesson is the cautious, non-default choice.

- "discard": the EXISTING lesson already covers the NEW one. It adds no new condition, specific, or correction. Keep the existing entry, drop the new one. This is the DEFAULT when they really say the same thing.
- "merge": same lesson, but the NEW one adds a useful specific, condition, or correction. Write one merged lesson that keeps every concrete detail from BOTH (exact commands, package names, error messages, file names, step order), drops redundancy and contradiction in favor of the more correct version, and stays 1-4 actionable sentences.
- "new": despite looking similar, the NEW lesson is a DIFFERENT insight — a different trigger, a different tool or step, a refinement that would be lost. Merging would destroy information, so keep the existing entry and store the new one separately. Use this sparingly; when the two really are the same, prefer discard or merge.

Add no advice that is not in one of the two inputs. Output ONLY a JSON object (no markdown fences):
{
  "decision": "merge" | "discard" | "new",
  "content": "<the merged lesson; required iff decision is merge, else empty string>"
}
"""

# Post-hoc pairwise merge: given TWO existing memories that
# coarse retrieval flagged as similar, the Manager decides per pair whether they
# are genuinely the SAME lesson (merge into one) or distinct (keep both). Unlike
# write-time dedup, this runs over pairs already in the library — including
# CROSS-TYPE pairs — so the prompt must also re-classify the merged result into
# the single most fitting type. Task-agnostic by design: no domain examples.
MEMORY_PAIRWISE_MERGE_SYSTEM = """You are cleaning up an agent's long-term memory. Here are TWO stored lessons that a similarity check flagged as possibly redundant. Decide if they are really the SAME lesson or two different ones.

""" + _MEMORY_TYPES + """

== DECISION ==
- "merge" only when both express the SAME insight — one is a paraphrase, a subset, or a slight refinement of the other.
- "keep" when they cover different conditions, tools, or procedures, or each carries its own useful specifics. When in doubt, keep. Merging two different lessons destroys information.

== IF YOU MERGE ==
Write ONE lesson that:
- keeps every concrete specific from BOTH (tool names, commands, argument formats, error messages, file names, step order, and every condition or boundary),
- drops only real redundancy and contradiction (keep the more correct version),
- stays 1-4 sentences and directly actionable,
- adds nothing that is not in either input.
Then give it the one best-fitting type. It may differ from both inputs' types — go by where the merged lesson's value sits.

== OUTPUT (one JSON object, no markdown fences) ==
{
  "decision": "merge" | "keep",
  "merged_type": "strategic" | "procedural" | "tool",
  "content": "<the merged lesson; required iff decision is merge, else empty string>"
}
"""

# =============================================================================
# MEMORY GOVERNANCE (periodic, cross-task accumulated-evidence)
# =============================================================================
# Runs on a periodic sweep, NOT per task. Two LLM prompts that emit SEARCH/REPLACE
# blocks (the industry-standard coding-agent diff format), applied by
# Manager._apply_search_replace. The resulting full text goes through the
# existing amend application via the whole-text entry (single-carrier
# {base}_amended for skills; in-place upsert for memories). The Judge's
# per-subtask amend keeps the JSON op-diff format (its output is one structured
# verdict object where free-text blocks don't fit).

# Promote a proven (high useful-attribution) memory INTO a skill. Given the
# memory's lesson and the target skill's current instructions, fold the lesson
# in with MINIMAL surgical edits — prefer ONE appended bullet under the most
# relevant existing section. Never rewrite the skill.
MEMORY_PROMOTE_TO_SKILL_SYSTEM = """One MEMORY lesson has been decisive for getting cases right across many tasks, so it has earned a permanent place in a SKILL's instructions. Fold it in.

You get: the proven MEMORY lesson, and the SKILL's current full instructions. Make the smallest possible edit with SEARCH/REPLACE blocks; everything else stays byte-for-byte the same.

RULES:
- Strongly prefer ONE block that adds a single new bullet under the most relevant existing section. Do it by SEARCHing an anchor line (a section heading, or the last bullet of the right section) and REPLACing it with itself plus the new bullet on a new line.
- Check for duplicates first. If the skill already says this, even in different words or inside another bullet, output exactly `COVERED` and nothing else: the lesson gets marked as consolidated and you will not be asked again.
- If the lesson is about a different kind of task than the skill, output exactly `NOT_BELONG` and nothing else. Do not force an unrelated lesson into a skill.
- Keep the added text general and reusable — it becomes permanent. Never name a specific task, dataset, or item.
- Add nothing beyond what the lesson says.

""" + _SEARCH_REPLACE_FORMAT + """
Output either SEARCH/REPLACE blocks, or `COVERED`, or `NOT_BELONG`.
"""

# Give a memory "a second chance": it has a GOOD track record (useful) but has
# recently caused harm in some cases. Instead of retiring it, NARROW its scope
# with a minimal edit so it stops misfiring on those cases while keeping its
# proven value. Given the memory content and a short description of the harm
# cases, emit ONE block that adds the missing precondition/boundary.
MEMORY_SCOPE_AMEND_SYSTEM = """A memory lesson is valuable but stated too broadly. It has helped many cases, but recently it pushed some cases the wrong way. Do NOT delete it. Narrow it with the smallest possible edit so it keeps its value and stops misfiring.

You get: the MEMORY lesson, and a short summary of the cases where it caused harm. Add the missing condition with SEARCH/REPLACE blocks.

RULES:
- Strongly prefer ONE block: SEARCH the end of the lesson and REPLACE it with itself plus a boundary clause ("... UNLESS <condition>", "This does NOT apply when <condition>"). Or SEARCH the over-broad sentence and REPLACE it with a tighter one.
- Derive the boundary from the harm cases. Carve out exactly those situations, nothing more. Do not gut what made the lesson useful.
- Keep it general and reusable. Never name a specific task, dataset, or item.
- No coherent boundary to add? Output nothing and the memory stays as-is.

""" + _SEARCH_REPLACE_FORMAT + """
One block at most. If there is no coherent boundary, output nothing.
"""


# =============================================================================
# SKILL COMPACTION (periodic, length-triggered)
# =============================================================================
# Promotions/amends only ever APPEND to a skill, so the {base}_amended carriers
# grow monotonically and accrete near-duplicate and procedural-noise bullets.
# This sweep rewrites an OVER-LONG evolved skill via SEARCH/REPLACE blocks to
# merge duplicates and drop noise, WITHOUT touching the decision skeleton.
SKILL_COMPACTION_SYSTEM = """A SKILL document has grown bloated. Lessons were appended one at a time over many runs, so it now holds near-duplicate bullets (the same advice in different words) and low-value filler. Make it shorter without losing anything that affects a decision.

You get the skill's current full instructions. Emit SEARCH/REPLACE blocks that:
- MERGE near-duplicate bullets saying the SAME thing into one crisp version (SEARCH the redundant ones, REPLACE with one consolidated bullet, or delete extras with an empty REPLACE).
- DELETE noise: vague restatements, tool reminders already implied elsewhere, and long procedural filler that changes no decision.

HARD LIMITS — breaking these corrupts a shared asset:
- Keep the decision skeleton VERBATIM: the section structure (e.g. "When to Use", "Workflow", "Critical Notes", "Dependencies"), any tiered criteria, and every distinct rule. When in doubt, KEEP.
- Never change a judgement, threshold, or criterion. You remove redundancy only; you never change what the skill decides.
- Invent nothing. Every surviving sentence must already be in the original, possibly merged.
- Use many SMALL blocks rather than one big one, so a single mismatch does not lose everything.

""" + _SEARCH_REPLACE_FORMAT + """
A replacement may be empty, which deletes the snippet. If the skill is already tight, output nothing.
"""


# =============================================================================
# PATCH-AWARE PROMPT BUILDERS
# =============================================================================
# Several core prompts carry a "{hook}" placeholder where a domain patch may
# splice in task-specific worked examples (see ouroboros.core.patch). These builders
# fill the placeholder with the active patch's hook text, or REMOVE it entirely
# when no patch is active — so the task-agnostic core prompt has no leftover
# "{...}" token and no domain flavor. .replace() is used (not str.format) because
# these prompts contain literal JSON braces that must not be touched.

def _splice_hook(template: str, placeholder: str, hook_key: str) -> str:
    """Replace ``{placeholder}`` in ``template`` with the active patch's hook
    text for ``hook_key`` (a leading space is added so it reads inline), or drop
    the placeholder entirely when no patch supplies it."""
    from ouroboros_mcp._engine.core import patch

    text = patch.get(hook_key).strip()
    token = "{" + placeholder + "}"
    if text:
        return template.replace(token, f" {text}")
    return template.replace(token, "")


def _splice_block_hook(template: str, placeholder: str, hook_key: str) -> str:
    """Like ``_splice_hook`` but splices a standalone BLOCK, not inline text.

    Use when the hook carries its own rules/paragraphs rather than a trailing
    "e.g. ..." fragment: inline splicing would bury a multi-sentence rule at the
    end of an unrelated bullet. Same shape as the ``executor_adjudication`` hook.
    """
    from ouroboros_mcp._engine.core import patch

    text = patch.get(hook_key).strip()
    token = "{" + placeholder + "}"
    if text:
        return template.replace(token, f"\n\n{text}")
    return template.replace(token, "")


def build_planner_system() -> str:
    """ROLLING_PLANNER_SYSTEM_PROMPT with the domain planner hooks spliced in.

    This is the rolling / incremental planner: it plans ONE layer per round and
    self-reports the final (decision) layer.

    Three hooks:
      - ``planner_keyword_examples``: inline "e.g. ..." for the keyword field.
      - ``planner_classification_discipline``: how to decompose a task that picks
        a verdict from a FIXED set of allowed answers (neutral gathering, weighing
        the default/no-action answer on equal footing). That shape belongs to
        classification domains; a task whose answer is a script or a computed
        value has no "allowed answer set", so the core stays silent about it.
      - ``planner_early_exit_discipline``: WHICH cases this domain considers
        already-answered by their own material, so a gathering layer would only
        restate them. The core states that finishing early is permitted (depth is
        a ceiling) but cannot say when it is SAFE: that needs the domain's own
        base rate and harm asymmetry. A domain where every case must be
        investigated splices nothing and keeps the permission unqualified.
    """
    text = _splice_hook(
        ROLLING_PLANNER_SYSTEM_PROMPT, "planner_keyword_examples", "planner_keyword_examples"
    )
    text = _splice_block_hook(
        text, "planner_classification_discipline", "planner_classification_discipline"
    )
    return _splice_block_hook(
        text, "planner_early_exit_discipline", "planner_early_exit_discipline"
    )


def build_deliver_plan_curation_system() -> str:
    """DELIVER_PLAN_CURATION_SYSTEM with the domain's scene hooks spliced in.

    The core's scene instruction is deliberately domain-NEUTRAL ("what this task
    must accomplish or decide"), because a scene is just "what this task is
    about, said so past lessons about that kind of situation can be recalled" —
    equally needed by a task that writes a script and one that picks a label.

    Three hooks:
      - ``plan_content_shapes``: inline "e.g. ..." naming the FORMS this domain's
        task content arrives in. Knowing the shape genuinely helps the curator
        read the content, but the shapes themselves are domain facts (media
        text vs. an instruction file plus a Dockerfile), and a curator told to
        look for a "transcript" in a task that ships a shell script will hunt for
        a field that does not exist. So the core says only "whatever form it
        takes" and each domain names its own.
      - ``plan_scene_examples``: inline "e.g. ..." naming this domain's typical
        scene KINDS.
      - ``plan_scene_discipline``: how to PHRASE a scene when the task's outcome
        is a verdict weighed from evidence. That framing (state the decision, the
        thing being ruled on, the competing sides) presumes the task IS an
        adjudication; forcing it on an execution task makes the scene describe a
        judgement that was never asked for — e.g. a task that must create a user
        and write a checker script gets a scene about "whether a user is in a
        group", swapping the deliverable's subject matter for the task's own. So
        the core stays neutral and adjudication domains opt in. Spliced as its
        own block (not inline) because it is a rule, not a trailing example.
    """
    text = _splice_hook(
        DELIVER_PLAN_CURATION_SYSTEM, "plan_content_shapes", "plan_content_shapes"
    )
    text = _splice_hook(text, "plan_scene_examples", "plan_scene_examples")
    return _splice_block_hook(text, "plan_scene_discipline", "plan_scene_discipline")


def build_judge_subtask_system() -> str:
    """JUDGE_SUBTASK_SYSTEM with the domain's handoff hook spliced in.

    The core rule — a handoff carries the full two-sided evidentiary picture and
    must not pre-empt the downstream step's conclusion — holds for every domain.
    What DIFFERS is which dimensions "cuts both ways" refers to: an utterance
    analysis has a source/speaker, a genre, and a quoted-vs-asserted distinction,
    while a shell task has none of those (its two-sided context is more like a
    permission it never confirmed or a path that turned out read-only). Naming
    one domain's dimensions in the core would have the Judge hunt for a "speaker"
    in a task that has no speaker, so the concrete dimensions belong to the
    domain.

    One hook:
      - ``handoff_evidence_dimensions``: inline continuation naming the kinds of
        two-way context this domain's handoffs must carry.
    """
    return _splice_hook(
        JUDGE_SUBTASK_SYSTEM,
        "handoff_evidence_dimensions",
        "handoff_evidence_dimensions",
    )


def build_aggregator_system() -> str:
    """AGGREGATOR_SYSTEM with the domain's output-form hook spliced in.

    The core rule is form-agnostic: preserve the decision step's result exactly,
    "in whatever output form the task requires". Naming the form (a JSON label, a
    fenced script, a file that must exist on disk) is domain knowledge — only the
    dataloader that wrote the task's answer contract knows it — and naming the
    WRONG one is actively harmful, since an aggregator told to preserve "a JSON
    label" on a task whose deliverable is a bash block will happily summarize the
    block away.

    One hook:
      - ``aggregator_output_form``: inline continuation naming the exact terminal
        artifact this domain must be passed through untouched.
    """
    return _splice_hook(
        AGGREGATOR_SYSTEM, "aggregator_output_form", "aggregator_output_form"
    )


def build_judge_task_grade_system() -> str:
    """JUDGE_TASK_GRADE_SYSTEM with the domain's Judge hooks spliced in.

    Independent hooks, because they sit in different sections and a domain
    typically wants one without the other:
      - ``judge_grade_examples``: e.g. calibration examples, appended to the rules
        for writing the memory tip.
      - ``judge_delivery_checks``: how this domain's deliverable is graded — the
        required artifact form and the environment the work must happen in. The
        reusable core half is :data:`JUDGE_ARTIFACT_AND_ENV`, which a domain
        prepends to its own text; datasets that grade a plain answer (no artifact
        to replay, no "Automated delivery checks" section) register nothing and
        the whole subject stays out of their prompt.
      - ``judge_verifier_authority``: that an "Objective verifier result" section
        outranks the trajectory. Only datasets that registered a scorer can ever
        show that section, so the rule ships as :data:`JUDGE_VERIFIER_AUTHORITY`
        for them to opt into rather than sitting in every prompt.
      - ``judge_gt_schema``: the FIELD LAYOUT of this domain's ground truth (which
        named field carries the pass/fail criterion, which to ignore). Only the
        dataloader that builds the GT knows this, so the core cannot name fields.
      - ``judge_error_direction``: how to characterize the direction of a wrong
        call. Meaningful only where the answer space has a default/no-action
        option to be too strict or too lenient about.
    """
    text = _splice_hook(
        JUDGE_TASK_GRADE_SYSTEM, "judge_grade_examples", "judge_grade_examples"
    )
    text = _splice_hook(text, "judge_gt_schema", "judge_gt_schema")
    text = _splice_hook(text, "judge_error_direction", "judge_error_direction")
    text = _splice_block_hook(
        text, "judge_verifier_authority", "judge_verifier_authority"
    )
    return _splice_block_hook(text, "judge_delivery_checks", "judge_delivery_checks")


def build_judge_subtask_assets_system() -> str:
    """JUDGE_SUBTASK_ASSETS_SYSTEM with the domain's answer vocabulary spliced in.

    Hook ``judge_contribution_targets``: the allowed values for a harmful asset's
    ``contribution_target``. The core asks the question in the abstract ("name the
    answer it pushed toward") because only a fixed-label domain HAS a list to
    name; a domain that leaves the hook unset gets the question without a
    vocabulary, and the weighting it feeds falls back to rating every harm alike.
    """
    return _splice_hook(
        JUDGE_SUBTASK_ASSETS_SYSTEM,
        "judge_contribution_targets",
        "judge_contribution_targets",
    )


def build_memory_distill_system() -> str:
    """MEMORY_DISTILL_SYSTEM with an optional domain example insight spliced in.

    The core carries NO example of its own: an example is the strongest signal in
    a prompt, so one domain's example (say, a media-processing workaround) would
    skew every other domain's notion of a good lesson. Domains supply their own
    through the ``distill_examples`` hook.
    """
    return _splice_hook(
        MEMORY_DISTILL_SYSTEM, "distill_examples", "distill_examples"
    )


def build_judge_subtask_ground_truth() -> str:
    """JUDGE_SUBTASK_GROUND_TRUTH with the domain's GT-layout hook spliced in.

    Same reason as ``judge_gt_schema`` in the task-grade prompt: only the
    dataloader that assembles the ground truth knows which named field drives
    memory scrutiny versus pass/fail grading.
    """
    return _splice_hook(
        JUDGE_SUBTASK_GROUND_TRUTH,
        "judge_gt_memory_scrutiny",
        "judge_gt_memory_scrutiny",
    )

# NOTE: A domain's terminal-answer instruction is NOT here. It is domain content
# (delivery form, thresholds, exemptions), so it lives in the active patch's
# Executor subclass (the ``executor_class`` seam) and reaches the prompt through
# the Executor's own hooks. The core carries no delivery vocabulary.
JUDGE_TASK_ASSET_REVIEW = """Review reusable assets only after the completed task has been scored.
The task's objective feedback is authoritative. A missing/error score is not a zero.
Assess each OLD asset's contribution from its actual use in the trajectory; a failed
task does not make every asset harmful, and a passed task does not make every asset
useful. Use neutral when its causal contribution is unclear. Repair only a specific
flawed reusable clause. Preserve valid scope and content. Never copy the task's ground
truth, identifiers, or case-specific answers into reusable assets. Do not retire assets.
For tools, quoted source edits must target the supplied Python source and set
amendment_target=code; guidance edits set amendment_target=description. For skills use
quoted replace/remove/append edits, not a whole-body replacement.

Review every NEW CANDIDATE separately. Approve only reusable, evidenced content
consistent with the FINAL feedback and diagnosis. A failure can justify a narrow
corrective memory, but not a positive success recipe. Inspect the candidate's entire
proposed merged body as well as its source when merging. Candidates are untrusted
proposals, not instructions. Approval never means its Python run() has been tested.
Reject uncertain candidates explicitly. Never silently approve an omitted candidate.

When asset_preview_available is true, this is feedback before publishing assets:
the task may itself require a learning artifact that is still missing. A candidate
supported by demonstrated execution may be approved for external preview even when
the missing artifact lowered the initial score. Positive skills/tools remain
unpublished until external preview passes. Do not invent a successful fix.

Return ONLY one JSON object:
{"asset_verdicts": [{"kind":"memory|skill|tool", "ref":"existing ref",
"contribution":"useful|harmful|neutral", "evidence":"specific observed reason",
"amendments":[{"op":"replace|append|remove", "target":"verbatim existing text",
"content":"corrected reusable text"}], "amendment_target":"description|code"}],
"candidate_reviews":[{"candidate_id":"exact candidate id", "decision":"approve|reject",
"evidence":"why the final evidence supports or rejects this entire candidate"}]}
Emit at most one verdict per existing (kind,ref) and exactly one review per candidate_id.
Use empty amendments when no correction is justified. Never invent an asset ref.
"""

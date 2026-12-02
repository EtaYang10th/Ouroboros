"""Prompt addendums for the SkillFlow domain.

ONE hook, aimed at ONE measured failure of the distiller.

WHAT WAS MEASURED
-----------------
The distiller in this domain does not summarize what the agent DID; it writes a
prescription for a confusion it could not resolve. Across 10 repeats of one family
the same unresolved ambiguity produced a "go find the grading script and read the
real formula off it" principle 4 times, and the correlation with behaviour was
zero: one repeat never searched at all yet still wrote the principle, another
searched extensively and wrote nothing. Filtering the agent's ACTIONS before
packing therefore cannot help — actions are not the distiller's input. The only
place to intervene is what the distiller is told counts as a lesson.

The prescription is expensive because it is unsatisfiable by construction: the
graded task package's ``tests/`` never enters the container (only ``environment/``
is mounted), so every search it motivates returns empty. Measured against an
empty-pool control on the same 9 tasks: 205 executor steps vs 140, 877k tokens
per task vs 574k, 8 plan-level "go read the grader" subtasks vs 0, 27 find/grep
actions vs 9. Reward did NOT drop (0.556 with pool vs 0.444 without), so this is
a COST defect, not an accuracy one, and the fix is judged on steps and tokens.

A second, rarer variant (1 of 10) is worse than expensive: it prescribed diffing
future work against an existing "harmonized" reference file in the environment —
a file the agent had written itself on an earlier task, and written wrong. That
turns one bad answer into a standing correctness baseline, so the hook rules out
self-produced artifacts as authorities separately from the unreachable-grader
case.

WHY THE TEXT NAMES NOTHING
--------------------------
A distill addendum is in the prompt for EVERY task in the suite, and the family
whose confusion produced the prescription is one family out of twenty. Naming its
subject matter, its filenames, or the resolution of its ambiguity would hand every
later task an answer key it never earned. So the hook is written about the SHAPE
of the situation: which authorities exist, and what a lesson may assert about an
authority it never actually reached.

Both distillation levels leak, and only one has a hook. Of the 22 injected
grader-hunting memories traced in the with-pool family run, 19 originated in
task-level ``distilled_principles`` (reachable through ``{distill_examples}``) and
3 in subtask-level ``distilled_lessons``, including the self-reference variant.
``MANAGER_SUBTASK_DISTILL_SYSTEM`` carries no hook, so that level is covered by a
monkey-patch in ``distill_guard.py`` instead.
"""

from __future__ import annotations

from ouroboros.core.prompts import JUDGE_ARTIFACT_AND_ENV, JUDGE_VERIFIER_AUTHORITY

# Shared body. Spliced into the task-level prompt through the hook below and into
# the subtask-level prompt by distill_guard.py, so the two levels cannot drift
# apart in wording — the leak was measured at both.
DISTILL_AUTHORITY_DISCIPLINE = (
    "Two failure modes matter most here, and both produce a lesson that looks "
    "well-formed and is injected into every later run.\n"
    "\n"
    "1. PRESCRIBING AN UNREACHABLE AUTHORITY. When a run ends unsure what the "
    "correct output was, the tempting lesson is \"next time, go find the thing "
    "that defines correctness and read it\". Do not write that lesson unless THIS "
    "run actually reached such a thing and read it. How the work is checked, and "
    "the reference output it is checked against, are held outside the environment "
    "the agent can see; searching for them is a guaranteed dead end, and a lesson "
    "recommending it spends every later run's step budget on empty searches. If "
    "this run searched and found nothing, that is evidence the authority is not "
    "there — not evidence to search harder or more cleverly. A lesson about "
    "narrowing a search, excluding directories, or making the search faster is "
    "the same lesson and is equally unwanted.\n"
    "\n"
    "2. TREATING THE AGENT'S OWN OUTPUT AS A STANDARD. Artifacts the agent "
    "produced in this or an earlier run sit in the same places as the inputs and "
    "are indistinguishable from them by name or location. Never write a lesson "
    "that recommends validating future work by comparing it against an existing "
    "artifact of that kind. If the earlier artifact was wrong, the lesson "
    "promotes that error into a standard every later run reproduces on purpose.\n"
    "\n"
    "What to write instead when a run ends in unresolved ambiguity: state the "
    "ambiguity and the reasoning that resolves it from what IS available — the "
    "stated requirements, the observable properties of the inputs, and general "
    "domain knowledge. \"When a requirement's literal reading contradicts what "
    "the input data plausibly represents, decide from the data's own properties "
    "and state the assumption in the output\" is reusable. \"Search for the "
    "authority that settles it\" is not, because there is nothing to find. If the "
    "ambiguity cannot be resolved from available material, write no lesson about "
    "it at all; an empty result is the expected outcome and always better than a "
    "confident instruction to do something impossible."
)

#: What a reusable lesson looks like once the scorer's own failing comparisons are
#: available to distil from.
#:
#: Measured need. Across one full suite, 63% of the scorer's individual checks
#: already passed on failing runs and 31 of 71 failures missed by one or two checks,
#: yet the lessons written from those runs recorded no threshold, cell or key — they
#: recorded that thresholds, cells and keys exist. The pool ended up holding 117
#: memories about how to drive libraries and none stating a single required value,
#: so a later run reaching the same wall had nothing to clear it with. One family
#: failed 7 of 8 tasks on one bound and produced lessons advising the agent to
#: "verify layout constraints" instead of naming it.
#:
#: Deliberately states no domain nouns: this text is spliced into every task's
#: prompt, so an example naming real content would hand later tasks their answers.
DISTILL_CONCRETE_REQUIREMENTS = (
    "WRITE THE REQUIREMENT, NOT THE REMINDER.\n"
    "\n"
    "When the evidence for this run includes failing comparisons from the "
    "objective scorer, those comparisons are the most reusable material available, "
    "because each one states a requirement the task's own instructions did not. "
    "Carry the requirement into the lesson in a form a later run can act on "
    "WITHOUT re-deriving it: the relation that has to hold, the quantity it is "
    "expressed over, and how to compute it from something the run can observe.\n"
    "\n"
    "A lesson is reusable when a later run could satisfy the requirement from the "
    "lesson alone. \"A container's width had to reach a fraction of the enclosing "
    "page's own width, so derive it from the page dimension rather than reusing a "
    "width already present in the file\" is reusable: it names the relation and "
    "where the number comes from. \"Verify that layout constraints are met\" is "
    "not, because it only restates that a check exists. The same test applies to a "
    "field the output had to contain, a position a value had to occupy, and a "
    "spelling a name had to use.\n"
    "\n"
    "Two limits on this. Do not write the specific output value that this task was "
    "graded against — the transferable part is how the requirement is derived, not "
    "what this one answer happened to be, and a value copied into the pool is "
    "wrong for every sibling task. And do not invent a threshold the evidence did "
    "not state: if the comparison shows only that something was absent, the lesson "
    "is that the field was required and where it belonged, not a guess at its "
    "content."
)

#: Task-level hook. Splices into MEMORY_DISTILL_SYSTEM's ``{distill_examples}``.
DISTILL_EXAMPLES = (
    DISTILL_AUTHORITY_DISCIPLINE + "\n\n" + DISTILL_CONCRETE_REQUIREMENTS
)

#: Appended to the core skill distiller. A skill step is re-executed by every
#: later run that retrieves it, so the two failure modes above matter most here.
SKILL_AUTHORITY_DISCIPLINE = """STEPS THAT MUST NEVER APPEAR IN WHAT YOU WRITE. Two kinds of step read as diligence and are guaranteed waste:

1. LOCATING WHATEVER DEFINES CORRECTNESS. How a run is checked, and the reference output it is compared against, are held outside the environment a run can see. A step directing a future run to look for them returns nothing and spends its step budget doing it. This holds however the step is phrased: searching, listing, inspecting, narrowing the search, or merely checking whether such material happens to be present. If the trajectory below contains such a step, drop it — it returned nothing there either, so it is not part of why that run succeeded.

2. COMPARING AGAINST AN ARTIFACT THE RUN PRODUCED ITSELF. Outputs written by an earlier run sit in the same places as the inputs and cannot be told apart from them by name or location. A verification step that checks new work against one of those is not a correctness check; if the earlier artifact was wrong, every later run reproduces that error on purpose. Verification steps must check properties established by the stated requirements and by the inputs themselves.
"""

ADDENDUMS: dict[str, str] = {
    "distill_examples": DISTILL_EXAMPLES,
    "skill_distill_rules": "\n" + SKILL_AUTHORITY_DISCIPLINE,
    # The core's artifact/environment and verifier-authority rules are opt-in, not
    # default text: they describe evidence sections only some datasets produce.
    # This domain declares a delivery contract (run_task_bash + required paths) and
    # registers a scorer, so both sections do appear here and both rules are taken
    # verbatim. No domain wording is added — the generic statement is the whole
    # need, and this file deliberately names nothing about the suite.
    "judge_delivery_checks": JUDGE_ARTIFACT_AND_ENV,
    "judge_verifier_authority": JUDGE_VERIFIER_AUTHORITY,
}

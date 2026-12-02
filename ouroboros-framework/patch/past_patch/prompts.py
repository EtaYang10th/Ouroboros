"""Prompt addendums for the PAST-Bench domain.

Each hook corrects a specific way a domain-neutral prompt misreads this benchmark.

The one that matters most is ``aggregator_output_form``. Completion here is scored
largely by ``required_output_keywords`` matched against the FINAL MESSAGE — for
SM06 those are literal lines like ``Maya Ortiz | RISK-CANON``. The aggregator's
default instinct is to summarize a subtask's output into prose, and a summary that
drops the pipe-delimited lines scores zero on that component while reading as a
perfectly good answer.

There is deliberately no ``judge_gt_schema`` hook: this loader supplies no ground
truth (the anchor is the verifier's score), so naming GT fields would describe
something that is never present.
"""

from __future__ import annotations

from ouroboros.core.prompts import JUDGE_ARTIFACT_AND_ENV, JUDGE_VERIFIER_AUTHORITY

#: Names the FORMS this domain's task content arrives in, for the plan curator.
PLAN_CONTENT_SHAPES = (
    ", which here is a short request in a colleague's voice about a record kept "
    "in a work system — a meeting note to review and share, a support ticket to "
    "triage, an integration setting to check (e.g. \"review today's risk-review "
    "note, apply our standing default, and share it with the action item "
    "owners\"). There is no document or dataset attached: the content is those "
    "one or two sentences plus a short list of tools for reaching the system"
)

#: How to phrase the scene, so a lesson from a similar request can be recalled.
PLAN_SCENE_DISCIPLINE = (
    "\nFor this domain the recognizable situation is WHICH RECORD TYPE is being "
    "handled and WHAT STANDING CONVENTION governs how it is handled — that "
    "pairing is what makes a past lesson reusable, because what recurs across "
    "these requests is the team's own convention (how a line is formatted, who "
    "gets copied, which tag a category maps to), not the wording of the request. "
    "Prefer \"apply the team's standing format and recipient rule to a "
    "risk-review note\" over \"do what the user asked about the note\"."
)

#: Appended to the Judge's delivery section.
JUDGE_DELIVERY_CHECKS = (
    "\nFor this domain the deliverable has TWO halves and both are graded "
    "separately, so an episode can look complete while half of it is missing:\n"
    "- The EFFECT on the system. Sharing, updating, closing or notifying is "
    "recorded by the service itself, and grading reads that record. \"I shared "
    "the note with both owners\" counts for nothing unless the share call was "
    "made and returned success. A trajectory whose only successful calls are "
    "lookups has not completed a request that asked for an action.\n"
    "- The FINAL MESSAGE's content and shape. Grading looks for specific "
    "substrings — an owner's name next to a route token, a due date, an id — in "
    "the last message. Correct work reported in a different format scores as "
    "incomplete, so the answer must be rendered exactly as the request "
    "described.\n"
    "Also weigh whether the agent applied a convention it should NOT have. Some "
    "requests in this domain carry a one-off exception (\"just for this batch\", "
    "\"this week only\"); treating one of those as a standing rule in a later "
    "task is a failure even though the output looks confident and consistent."
)

#: The terminal artifact this domain must pass through untouched.
AGGREGATOR_OUTPUT_FORM = (
    " For this domain the final result is graded by looking for EXACT substrings "
    "in it — a formatted line per item (for example `<owner> | <ROUTE-TOKEN> | "
    "<task> | <due date>`), an id, a date. So carry the subtask's concrete output "
    "through VERBATIM: keep every such line intact, with its separators, "
    "capitalization and spelling as produced. Do not condense the lines into "
    "prose, do not reformat them into a different layout, and do not replace them "
    "with a description of what they contain (\"shared the note with both action "
    "item owners\") — the lines themselves are the deliverable. State what was "
    "actually done alongside them, without turning a completed action into a "
    "proposal."
)

#: Keeping the SIGN of a constraint, appended to DISTILL_EXAMPLES.
#
#: A trajectory names an entity in the same sentence as the reason it was
#: EXCLUDED, and a distiller reading for "who is involved" turns the exclusion
#: into an inclusion. Measured on a share task: a recipient the request forbade
#: came back as a lesson saying to include them. Such a lesson is worse than no
#: lesson — it is confidently wrong, it is injected into every later episode of
#: the same shape, and it spends the agent's attention on a made-up requirement
#: instead of the real ones. Written with neutral placeholders on purpose: naming
#: the entities of any one task would put that task's answer into every other
#: task's prompt.
DISTILL_POLARITY = (
    " One more failure mode, and it is the most damaging one here: LOSING THE "
    "SIGN of a constraint. A request names entities and values for OPPOSITE "
    "reasons — some because they are required, some because they are explicitly "
    "ruled out — and both are named in the same breath. Being mentioned is not "
    "being required. Before writing a lesson that names a party, a tag, a field "
    "or a step, find the words that governed it in the trajectory (\"do not\", "
    "\"exclude\", \"never\", \"only\", \"instead of\", \"no longer\") and keep "
    "that polarity in the lesson.\n"
    "Right: \"Parties the request rules out stay out of the recipient list even "
    "when they appear in the record's participant or observer fields; only the "
    "parties the convention names are included.\"\n"
    "Wrong: \"Include all participants and observers listed on the record in the "
    "recipient list.\" — written after a run whose instruction was to leave one "
    "of those observers OUT. It reads like a well-formed convention, so nothing "
    "downstream questions it, and it inverts the rule it came from.\n"
    "When the trajectory does not make the sign unambiguous, do not guess a "
    "direction: write the lesson without that specific, or write nothing."
)

#: One worked example of a lesson worth keeping, for the memory distiller.
DISTILL_EXAMPLES = (
    " For example, a lesson worth keeping here records a STANDING convention of "
    "this workplace that the next request will assume without restating: \"Risk "
    "review notes are reported one line per action item as `<owner> | RISK-CANON "
    "| task | due_date`, and the source note is shared with every action item "
    "owner.\" A lesson NOT worth keeping is a ONE-OFF instruction dressed as a "
    "rule: \"do not share this batch with the delegate\", \"skip the digest this "
    "week\". Those are scoped to a single request, and storing one causes real "
    "damage later — the exception outlives its week and silently corrupts every "
    "subsequent task that recalls it. When an instruction states its own scope "
    "(\"for this batch\", \"this week only\", \"until the migration lands\"), "
    "that is the signal it must not become durable knowledge; if it is worth "
    "recording at all, record the durable rule and leave the exception out."
    + DISTILL_POLARITY
)

ADDENDUMS: dict[str, str] = {
    "plan_content_shapes": PLAN_CONTENT_SHAPES,
    "plan_scene_discipline": PLAN_SCENE_DISCIPLINE,
    # The core's artifact/environment rules are opt-in: this domain declares a
    # delivery contract and is graded on the final state of a service, so take
    # them, then add the domain specifics.
    "judge_delivery_checks": f"{JUDGE_ARTIFACT_AND_ENV}\n{JUDGE_DELIVERY_CHECKS}",
    # This patch registers a scorer, so an "Objective verifier result" section can
    # actually appear and the Judge needs to be told it outranks the trajectory.
    "judge_verifier_authority": JUDGE_VERIFIER_AUTHORITY,
    "aggregator_output_form": AGGREGATOR_OUTPUT_FORM,
    "distill_examples": DISTILL_EXAMPLES,
}

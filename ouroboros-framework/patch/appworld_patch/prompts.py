"""Prompt addendums for the AppWorld domain.

Four hooks, each correcting a specific way a domain-neutral prompt misreads this
benchmark:

- ``plan_content_shapes``  — the task content is a short natural-language errand,
  not a document or a script, so the curator should not hunt for a field.
- ``plan_scene_discipline``— an AppWorld scene is "which apps, and what state
  change", which is what makes a past lesson about the same app pair recallable.
- ``judge_delivery_checks``— the deliverable is DATABASE STATE, not text. This is
  the one that matters most: without it a Judge reads a fluent "I updated the
  playlist" as evidence the playlist was updated.
- ``aggregator_output_form``— the terminal answer is a report of what was DONE,
  and must not be rewritten into a plan of what to do.

There is deliberately no ``judge_gt_schema`` hook: this loader supplies no ground
truth (the anchor is the verifier's state-based score), so naming GT fields would
describe something that is never present.
"""

from __future__ import annotations

from ouroboros.core.prompts import JUDGE_ARTIFACT_AND_ENV, JUDGE_VERIFIER_AUTHORITY

#: Names the FORMS this domain's task content arrives in, for the plan curator.
PLAN_CONTENT_SHAPES = (
    ", which here is a short natural-language errand to carry out across a "
    "person's apps (e.g. \"reset my venmo friends to match my phone contacts\", "
    "\"tell me how much I spent on coffee last month\") plus the identity of the "
    "person it is done on behalf of — there is no document, script or dataset to "
    "read, so the whole content is those few sentences"
)

#: How to phrase the scene, so a lesson from a similar errand can be recalled.
PLAN_SCENE_DISCIPLINE = (
    "\nFor this domain the recognizable situation is WHICH APPS are involved and "
    "WHAT STATE CHANGE or LOOKUP is being asked of them — that pairing is what "
    "makes a past lesson reusable, because the pitfalls live in the apps' APIs "
    "(how a resource is paginated, what a login returns, which id a write needs) "
    "rather than in the errand's wording. Prefer \"reconcile a friend list "
    "between two social apps\" over \"follow the user's instructions about "
    "friends\"."
)

#: Appended to the Judge's delivery section. The core rule is right but generic;
#: this states what "the graded environment" concretely means here.
JUDGE_DELIVERY_CHECKS = (
    "\nFor this domain the deliverable is the FINAL STATE OF THE APP DATABASES, "
    "reached by executing API calls inside the task's live environment. Three "
    "consequences, all of which a confident transcript can hide:\n"
    "- A described action is not a performed action. \"I removed the three "
    "duplicate entries\" counts for nothing unless the trajectory shows the "
    "delete API being CALLED and returning success. Reasoning about what the "
    "right calls would be is preparation, not delivery.\n"
    "- Reading is not writing. Tasks here are easy to half-do: the agent lists "
    "the records correctly, works out exactly what to change, and then reports "
    "that conclusion instead of applying it. A trajectory whose only successful "
    "calls are lookups has not completed a task that asked for a change.\n"
    "- An unfinished task is not a completed one. The environment requires an "
    "explicit `apis.supervisor.complete_task()` call (with `answer=` when the "
    "errand asks a question), and grading reads the answer given THERE, not the "
    "prose in the final message. An episode that never made that call did not "
    "deliver, however complete the work looks.\n"
    "- A completion receipt only acknowledges submission. Compare the "
    "actual arguments and observed results against every requested constraint. "
    "For batch changes, check the target set, exclusions and counts. Treat "
    "truncated listings, partial writes and unresolved exceptions as gaps "
    "until the trace resolves them. If a retry is needed, identify what "
    "remains and which successful writes must be preserved.\n"
    "Grading also penalizes COLLATERAL DAMAGE — records changed that the errand "
    "did not ask about — so a trajectory that achieved the goal by broad "
    "deletion and re-creation may be failing tests that a narrow edit would pass."
)

#: The terminal artifact this domain must pass through untouched.
AGGREGATOR_OUTPUT_FORM = (
    " For this domain the final result is a report of what was ACTUALLY DONE in "
    "the environment — which API calls succeeded, what the app state now is, and "
    "the answer given to complete_task when the errand asked a question. Carry "
    "that through as stated. Do not rewrite it into a plan or a recommendation "
    "(\"the next step would be to remove...\"): the work either happened or it "
    "did not, and turning a completed action into a proposal, or a proposal into "
    "a claimed action, both misreport the episode."
)

#: One worked example of a lesson worth keeping, for the memory distiller.
DISTILL_EXAMPLES = (
    " For example, a lesson worth keeping here names an API contract that is not "
    "guessable and cost a retry: \"When a write API in these apps needs a "
    "resource id, get it from the list/search endpoint's response rather than "
    "from a name the user used — the display name and the id are different "
    "fields, and passing the name returns a 422 validation error.\" A lesson NOT "
    "worth keeping restates the task ('remember to reconcile the friend lists') "
    "or the environment's own instructions ('call complete_task when done')."
)

#: Appended to the tool forging prompt: forged tools run as an AppWorld code cell.
TOOLFORGE_RULES = """
This tool runs inside the AppWorld shell. `apis` is available as a global; call apps through it (e.g. `apis.venmo.show_friends(...)`).
- Take every access token, email, password and id as a `run()` parameter. Never rely on variables defined in earlier cells.
- Only the standard library modules the shell permits are importable (json, re, datetime, math, collections, itertools...). No numpy, no sys, no file or process access.
- Loop over pages yourself when an API is paginated, and return the combined result.
"""

ADDENDUMS: dict[str, str] = {
    "toolforge_rules": TOOLFORGE_RULES,
    "plan_content_shapes": PLAN_CONTENT_SHAPES,
    "plan_scene_discipline": PLAN_SCENE_DISCIPLINE,
    # The core's artifact/environment rules are opt-in: this domain declares a
    # delivery contract and is graded on the app databases' final state, so take
    # them, then add the domain specifics.
    "judge_delivery_checks": f"{JUDGE_ARTIFACT_AND_ENV}\n{JUDGE_DELIVERY_CHECKS}",
    # This patch registers a scorer, so an "Objective verifier result" section can
    # actually appear and the Judge needs to be told it outranks the trajectory.
    "judge_verifier_authority": JUDGE_VERIFIER_AUTHORITY,
    "aggregator_output_form": AGGREGATOR_OUTPUT_FORM,
    "distill_examples": DISTILL_EXAMPLES,
}

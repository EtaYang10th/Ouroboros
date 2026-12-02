"""lifelong_patch domain prompt hooks.

These are the string hooks the core splices into its own prompts (planner content
shapes, aggregator output form, Judge grading contract, distillation example). The
terminal-answer discipline is NOT here: it needs the executor loop, so it lives in
this patch's ``executor.py`` behind the ``executor_class`` seam.
"""

from __future__ import annotations


# The FORMS this domain's task content arrives in (core hook: spliced inline after
# the neutral "whatever form it takes" in the plan curator's input list). Worth
# filling rather than leaving blank: the curator plans against the content, and
# knowing an os_interaction item is an instruction plus a setup script -- not a
# document to read -- is what keeps it from planning a reading step.
PLAN_CONTENT_SHAPES = (
    "(e.g. a natural-language instruction plus the task's own initialization "
    "script / seed SQL — the material the commands must operate on)"
)


# The exact terminal artifact the aggregator must pass through untouched (core hook:
# appended to the "preserve the DECISION's final result exactly" rule). This is the
# same failure the terminal discipline guards against, one stage later: the
# aggregator synthesizes the decision layer's message, so a summary that drops the
# fence destroys the only thing the grader can replay.
AGGREGATOR_OUTPUT_FORM = (
    "Here the DECISION's result is graded by REPLAYING its final fenced code "
    "block (```bash for a shell task, ```sql for a database task): reproduce that "
    "block verbatim and in full in your answer. Never paraphrase it, summarize "
    "it, or describe what it does instead of emitting it — an answer with no "
    "fenced block scores zero however correct the prose is."
)


# Spliced as a standalone block into JUDGE_TASK_GRADE_SYSTEM. States the domain's
# grading contract so the Judge stops accepting host-side "success". Written as
# rules rather than examples because the core hook for examples
# (judge_grade_examples) sits in the memory-tip section, where a rule would be
# misplaced.
JUDGE_DELIVERY_CHECKS = """DOMAIN GRADING CONTRACT (LifelongAgentBench). Correctness here is decided by replaying the agent's artifact in the task's own environment:
- A shell task is graded by running the LAST ```bash block and inspecting the final state of the environment. No ```bash block => nothing to replay => "failure", even if the trajectory shows the work being done some other way.
- A database task is graded by executing the LAST ```sql block. Prose describing the query does not count.
- Verification must have happened in the TASK's sandbox (run_bash / run_sql). Commands run through a general-purpose executor act on the host, where the task's paths may be absent or read-only; a tool reporting success there is NOT evidence that the graded environment changed.
- Treat these as disqualifying, not cosmetic: an answer that reproduces the task's setup in a substitute location (e.g. under /tmp), or that assumes a privilege it never confirmed, is at best "partial"."""


# The Judge's own calibration examples (core hook: appended to the memory-tip
# rules). Deliberately about DELIVERY mistakes, since those dominate the observed
# failures in this domain.
JUDGE_GRADE_EXAMPLES = """ e.g. "In a shell task whose answer must be a ```bash block, the agent submitted a tool's stdout instead — the correct call is failure, because the grader has no script to replay." e.g. "In a shell task targeting a protected path, work was verified only in a /tmp copy — the correct call is failure, because the graded environment was never changed."""


# Distillation hook: keeps lessons pointed at the durable habit rather than the
# transient tool outage that triggered this class of failure.
DISTILL_EXAMPLES = """ e.g. "Execute the task's commands with the task's own sandbox tool and read its output before finalizing; a command that was never run in the graded environment is unverified no matter how standard it looks."""

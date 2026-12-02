"""Deterministic checks on a task's final answer, before the Judge sees it.

Two failure modes motivate it, both observed at scale:

1. WRONG ARTIFACT. The task asks for a self-contained fenced script; the agent
   instead submits the raw return value of a tool it happened to call last
   (``'Total errors: 3'``, ``"{'stdout': ...}"``, even a bare path). A grader that
   needs a replayable script scores these zero however good the reasoning was.
2. WRONG MACHINE. The agent cannot reach the task sandbox, so it operates on the
   HOST, "verifies" its work there, and reports success. Nothing in the
   trajectory contradicts it — every tool did return ``success: True``.

The Judge is an LLM reading a transcript; it is the wrong instrument for either
check. Whether a fence exists is a regex question, and whether the sandbox tool
ever touched the required path is a set-membership question. Both are decided
here, deterministically, and the RESULT is handed to the Judge as evidence.

Task-agnostic by construction: contracts are declared by each dataloader in
``Task.context["delivery_contract"]``; a task without one is unconstrained and
every function here degrades to "no findings".

WHY THE PATH CHECK WAS REBUILT (the 28/28 measurement)
------------------------------------------------------
The original path check asked one question: "does this path appear as a substring
of some sandbox tool's INPUT?". That is satisfied by merely MENTIONING the path in
a command, so it passed for episodes where nothing ran at all. Measured on
``results/skills/trajectories_clean1``: 28 items whose container never built
(every sandbox call returned ``env_missing``) had ``delivery_check.ok == True``,
28 out of 28. On ``ada-bathroom-plan-repair`` the tool returned "this task's
environment could not be built (build-failed:run(exit=100) ...)" while the Judge's
diagnosis read "All JSON files are fully schema-compliant and validated
successfully." The Judge was not being credulous — the evidence handed to it said
the delivery was fine.

``ToolResult.success`` cannot be used to fix this: measured over the same runs it
is ``True`` for all 680 ``env_missing`` calls AND all 549 non-zero-exit calls,
because the patch tools return their failures as ordinary text. So the OUTPUT text
is the only carrier of truth, and this module now reads it:

- ``env_missing`` in a sandbox tool's output means there is no container. When
  EVERY sandbox call says that, the episode has no graded environment at all —
  a HARD violation, distinct from a wrong answer.
- ``exit code: N`` lines give real command outcomes, so "the agent ran commands
  and every one failed" is visible.
- The sandbox tool already ``stat``s the declared paths INSIDE the rootfs and
  reports the absent ones ("still absent — /a, /b"). That is a real filesystem
  observation, so a path the tool last reported absent is treated as genuinely
  absent rather than guessed at. Only the tool knows where the rootfs lives, so
  this module consumes that observation instead of re-deriving the path — which
  would duplicate environment-build logic that does not belong in the core.

Nothing here reads a verifier, an oracle, or an expected value. The paths come
from the task statement alone (regex-extracted by the dataloader), so this signal
is available at train AND test time without touching the held-out grader.

BOTH SIDES OF THE MARKER PROTOCOL LIVE HERE
-------------------------------------------
The sentinels below are a contract between a dataset's sandbox tool (which WRITES
them into its result text) and this module (which READS them back). Only the
reader used to live here, and the writers were hand-typed in each patch -- which
is exactly how one of them drifted: ``still absent`` was only ever emitted by
SkillsBench's tool, so lifelong's declared ``required_paths`` silently fell back
to the mention heuristic this module documents as unsafe for a pass/fail claim.
:func:`env_missing_message`, :func:`absent_paths_note` and :func:`exit_code_line`
are therefore the producers, so a tool cannot phrase a marker the parser will not
recognize. Domain-specific prose stays with the tool: each producer takes the
guidance text as an argument rather than inventing it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

# A fenced block whose language tag we care about, e.g. ```bash ... ```
_FENCE_RE = r"```{lang}[^\n]*\n(.*?)```"
# Any fenced block, used to tell "wrong language" from "no fence at all" -- a
# distinction worth making in the message the agent gets back.
_ANY_FENCE_RE = r"```[^\n]*\n(.*?)```"

# --- Sentinels the sandbox tools emit in their RESULT TEXT ------------------
# These are a contract between the patch tools and this module, not a guess at
# prose: every one is asserted in the tests, so a tool that renames its marker
# breaks a test instead of silently restoring the 28/28 false-pass.

#: "there is no container for this task". Written by run_task_bash /
#: run_bash whenever the environment could not be built, located or entered.
ENV_MISSING_MARKER = "env_missing"

#: The tool's own in-rootfs ``stat`` result for the declared paths. The text after
#: it lists the paths that DO NOT exist in the graded environment.
_ABSENT_PREFIX = "still absent"
# Captures to end of line, NOT to the first "." — the paths themselves contain
# dots (``/root/answer.json``), so a dot-excluding class truncated every path at
# its extension and silently matched nothing.
_ABSENT_RE = re.compile(r"still absent\s*[—\-:]+\s*([^\n]+)", re.IGNORECASE)

#: A real command outcome line, e.g. "exit code: 0".
_EXIT_CODE_RE = re.compile(r"^exit code:\s*(-?\d+)", re.MULTILINE)


# --- Marker PRODUCERS (the writing half of the protocol above) --------------

def env_missing_message(reason: str, guidance: str = "") -> str:
    """The message a sandbox tool returns when there is no environment.

    Carries :data:`ENV_MISSING_MARKER`, which is what makes
    :func:`observe_sandbox` count the call as container-less instead of reading
    the tool's prose as a real observation. ``guidance`` is the tool's own advice
    to the agent, appended verbatim -- what to do without an environment depends
    on what the tool was for, so the core does not invent it.
    """
    text = (
        f"Error: this task's environment could not be built ({reason}) — "
        f"{ENV_MISSING_MARKER}."
    )
    guidance = (guidance or "").strip()
    return f"{text} {guidance}" if guidance else text


def absent_paths_note(paths: Iterable[str], guidance: str = "") -> str:
    """A ``still absent`` note naming required paths missing from the sandbox.

    This is a real filesystem observation (the tool stat'd inside the rootfs), and
    emitting it is what lets :func:`check_delivery` treat a missing deliverable as
    a mechanical violation rather than guessing from command text. Returns "" for
    an empty path list, so a caller can append it unconditionally.

    The listing ends with a period because the parser cuts trailing prose at the
    first sentence boundary; ``guidance`` therefore starts a new sentence.
    """
    listed = [str(p).strip() for p in (paths or ()) if str(p).strip()]
    if not listed:
        return ""
    note = (
        "\n\nDELIVERY CHECK (this environment's current state, which is what "
        f"grading reads): {_ABSENT_PREFIX} — " + ", ".join(listed) + "."
    )
    guidance = (guidance or "").strip()
    return f"{note} {guidance}" if guidance else note


def exit_code_line(exit_code: Any) -> str:
    """The ``exit code: N`` line, so a real command outcome is machine-readable.

    Without it a call that ran and failed is indistinguishable from one that never
    ran, and :attr:`DeliveryReport.environment_verified` -- the weakest honest
    claim that the graded environment was reachable -- cannot be established.
    """
    return f"exit code: {exit_code}"


#: How many required paths one reminder names. A wall of paths stops being read.
_MAX_REPORTED_PATHS = 6


def contract_required_paths(context: Optional[dict[str, Any]], limit: int = _MAX_REPORTED_PATHS):
    """The absolute paths a task's delivery contract declares, bounded.

    Reads the same ``Task.context["delivery_contract"]`` the checker reads, so a
    tool's in-sandbox reminder and the post-hoc check can never disagree about
    which paths matter. Relative entries are dropped: only an absolute path can be
    stat'd inside a rootfs without guessing a working directory.
    """
    contract = DeliveryContract.from_context(context)
    if contract is None:
        return []
    return [p for p in contract.required_paths if p.startswith("/")][:limit]


def missing_paths(rootfs: Any, paths: Iterable[str]) -> list[str]:
    """Which of ``paths`` do not exist inside the ``rootfs`` tree.

    Checked host-side against the tree rather than with a shell call, so the
    observation costs no time in the agent's environment and cannot itself fail.
    A symlink counts as present: the task asked for a path to exist, not for it to
    be a regular file.
    """
    root = Path(rootfs)
    out: list[str] = []
    for p in paths or ():
        target = root / str(p).lstrip("/")
        if not (target.exists() or target.is_symlink()):
            out.append(str(p))
    return out


@dataclass(frozen=True)
class DeliveryContract:
    """What a task's final answer must LOOK like to be gradeable.

    fence_language: required fenced-block tag ("bash", "sql", "answer").
    required_paths: paths whose final state the grader inspects. Used only to
        check that a sandbox tool actually touched them - never to guess intent.
    sandbox_tools:  tools that execute in the REAL task environment. Evidence from
        anything else does not prove the graded environment changed.
    """

    fence_language: str = ""
    required_paths: tuple[str, ...] = ()
    sandbox_tools: tuple[str, ...] = ()

    @classmethod
    def from_context(cls, context: Optional[dict[str, Any]]) -> Optional["DeliveryContract"]:
        """Build from ``Task.context["delivery_contract"]``; None when absent."""
        if not isinstance(context, dict):
            return None
        raw = context.get("delivery_contract")
        if not isinstance(raw, dict):
            return None
        lang = str(raw.get("fence_language", "") or "").strip()
        paths = tuple(
            str(p).strip() for p in (raw.get("required_paths") or []) if str(p).strip()
        )
        tools = tuple(
            str(t).strip() for t in (raw.get("sandbox_tools") or []) if str(t).strip()
        )
        if not lang and not paths and not tools:
            return None
        return cls(fence_language=lang, required_paths=paths, sandbox_tools=tools)


@dataclass
class DeliveryReport:
    """Findings about one final answer. Empty ``violations`` => contract met.

    The fields below ``sandbox_tool_calls`` are the rebuilt path check. They are
    kept SEPARATE from ``unverified_paths`` on purpose: that field is heuristic
    (a path was never mentioned) and only ever informs, whereas ``absent_paths``
    and ``environment_missing`` are real observations of the graded environment
    and are allowed to fail an episode.
    """

    violations: list[str] = field(default_factory=list)
    unverified_paths: list[str] = field(default_factory=list)
    sandbox_tool_calls: int = 0
    #: True when EVERY sandbox call reported ``env_missing`` — there is no graded
    #: environment, so nothing the agent claims about it can be true. Distinct
    #: from "wrong answer": the cause is infrastructure, and the artifacts must
    #: say so rather than record it as an agent error.
    environment_missing: bool = False
    #: How many sandbox calls reported no environment.
    env_missing_calls: int = 0
    #: Declared paths the sandbox tool last reported ABSENT from inside the
    #: container. A real filesystem observation, not a text guess.
    absent_paths: list[str] = field(default_factory=list)
    #: Declared paths the tool last reported PRESENT. Recorded so a case study
    #: can tell "confirmed written" from "never observed either way".
    confirmed_paths: list[str] = field(default_factory=list)
    #: Sandbox calls that ran and exited non-zero / exited zero.
    failed_calls: int = 0
    ok_calls: int = 0

    @property
    def ok(self) -> bool:
        return not self.violations

    @property
    def environment_verified(self) -> bool:
        """Whether any sandbox command actually ran successfully in the container.

        The weakest honest claim that the graded environment was reachable. False
        for the 28-item population where every call returned ``env_missing``.
        """
        return self.ok_calls > 0

    def as_evidence(self) -> str:
        """Render for the Judge's evidence view (empty when nothing to report).

        Phrased as findings, not as a verdict: the Judge still decides the outcome.
        Stating the consequence ("scores zero") keeps it from being read as a
        cosmetic nit, which is how a plain "no fence found" tends to be treated.
        """
        if not (self.violations or self.unverified_paths
                or self.absent_paths or self.environment_missing):
            return ""
        lines = ["Automated delivery checks (deterministic, not LLM judgement):"]
        for v in self.violations:
            lines.append(f"  - VIOLATION: {v}")
        if self.environment_missing:
            lines.append(
                f"  - NO GRADED ENVIRONMENT: all {self.env_missing_calls} sandbox "
                f"call(s) reported that this task's container could not be built "
                f"or entered. Nothing was executed, so no claim about files, "
                f"tests, or validation in that environment can be true — however "
                f"specific such a claim looks in the transcript. This is an "
                f"INFRASTRUCTURE failure, not a wrong answer: grade it as not "
                f"successful, and do NOT blame the memories/skills/tools in play."
            )
        for p in self.absent_paths:
            lines.append(
                f"  - REQUIRED FILE ABSENT: the sandbox tool checked inside the "
                f"graded environment and '{p}' does not exist there. This is a "
                f"filesystem fact, not an inference from the transcript."
            )
        if self.absent_paths or self.environment_missing:
            lines.append(
                f"  - Sandbox call outcomes: {self.ok_calls} exited 0, "
                f"{self.failed_calls} exited non-zero, "
                f"{self.env_missing_calls} had no environment."
            )
        for p in self.unverified_paths:
            lines.append(
                f"  - UNVERIFIED IN SANDBOX: nothing in the trajectory shows the task "
                f"sandbox tool operating on '{p}'. Work done elsewhere (e.g. on the "
                f"host, or in a substitute directory) does not change the graded "
                f"environment."
            )
        lines.append(
            "  These are mechanical facts about the delivered artifact. A task whose "
            "required artifact is absent or unverified is NOT a success, however "
            "sound the reasoning looks."
        )
        return "\n".join(lines)


def extract_fence(text: Optional[str], language: str) -> Optional[str]:
    """Return the LAST fenced block for ``language``, or None.

    Last, not first: agents commonly show scratch attempts before the final
    artifact, and the offline graders (calc_metrics*.py) also take the last one.
    Keeping the two in agreement matters -- a mismatch would let this gate pass an
    answer the grader then scores zero.
    """
    if not text or not language:
        return None
    blocks = re.findall(_FENCE_RE.format(lang=re.escape(language)), text, re.DOTALL)
    return blocks[-1].strip() if blocks else None


def check_delivery(
    final_answer: Optional[str],
    contract: Optional[DeliveryContract],
    trajectory: Optional[list] = None,
) -> DeliveryReport:
    """Check one final answer against its contract. Never raises.

    Returns an empty report when there is no contract, so callers can run this
    unconditionally and datasets that declare nothing are unaffected.
    """
    report = DeliveryReport()
    if contract is None:
        return report

    answer = final_answer or ""
    if contract.fence_language:
        body = extract_fence(answer, contract.fence_language)
        if body is None:
            has_any_fence = bool(re.search(_ANY_FENCE_RE, answer, re.DOTALL))
            if has_any_fence:
                report.violations.append(
                    f"the final answer has a fenced block, but not the required "
                    f"```{contract.fence_language} one; the grader reads only "
                    f"```{contract.fence_language}"
                )
            else:
                preview = " ".join(answer.split())[:120]
                report.violations.append(
                    f"the final answer contains no ```{contract.fence_language} "
                    f"block at all, so there is nothing for the grader to replay "
                    f"(it starts: {preview!r})"
                )
        elif not body.strip():
            report.violations.append(
                f"the ```{contract.fence_language} block is empty"
            )

    if contract.sandbox_tools and trajectory:
        observed = observe_sandbox(trajectory, contract.sandbox_tools)
        report.sandbox_tool_calls = observed.calls
        report.env_missing_calls = observed.env_missing_calls
        report.ok_calls = observed.ok_calls
        report.failed_calls = observed.failed_calls
        # No environment AT ALL: every call said so and none ever ran. A hard
        # violation, because the deliverable lives in an environment that does not
        # exist. Guarded on "and nothing ever ran" so a task that failed to build
        # once and then succeeded is not condemned for the first attempt.
        if observed.calls > 0 and observed.env_missing_calls == observed.calls:
            report.environment_missing = True
            report.violations.append(
                f"this task's container never existed: all {observed.calls} "
                f"sandbox call(s) returned '{ENV_MISSING_MARKER}', so nothing ran "
                f"in the graded environment and no deliverable can be there"
            )

        if contract.required_paths:
            # The tool's own in-rootfs stat is authoritative where we have it.
            for path in contract.required_paths:
                if path in observed.absent_paths:
                    report.absent_paths.append(path)
                elif path in observed.checked_paths:
                    report.confirmed_paths.append(path)
            # A declared path the tool reported absent means the artifact is not
            # in the graded environment. Mechanical, so it is a real violation --
            # unlike the mention-based heuristic below.
            for path in report.absent_paths:
                report.violations.append(
                    f"required file '{path}' does not exist in the graded "
                    f"environment (checked inside the container)"
                )
            # Fall back to the legacy mention heuristic ONLY for paths the tool
            # never reported on either way. It stays advisory: substring matching
            # over commands is a guess, and a false positive must not fail a run.
            for path in contract.required_paths:
                if path in observed.checked_paths:
                    continue
                if path not in observed.text:
                    report.unverified_paths.append(path)
    return report


def absent_required_paths(trajectory: Optional[list], contract, sandbox_tools=None):
    """Declared paths the sandbox tool itself last reported ABSENT, or [].

    The mechanical half of :func:`check_delivery`, reusable at SUBTASK scope where
    there is no final answer to check a fence against. Only the tool's own
    in-rootfs stat counts; the mention-based heuristic is deliberately excluded so
    a caller cannot fail a subtask on a text guess. Never raises.
    """
    if contract is None or not trajectory:
        return []
    tools = sandbox_tools or getattr(contract, "sandbox_tools", None)
    required = [p for p in getattr(contract, "required_paths", ()) or ()]
    if not tools or not required:
        return []
    try:
        observed = observe_sandbox(trajectory, tools)
    except Exception:  # noqa: BLE001
        return []
    return [p for p in required if p in observed.absent_paths]


@dataclass
class SandboxObservation:
    """What the sandbox tools actually reported, parsed from their result text."""

    calls: int = 0
    env_missing_calls: int = 0
    ok_calls: int = 0
    failed_calls: int = 0
    #: Paths the tool explicitly reported as ABSENT in its most recent check.
    absent_paths: frozenset[str] = frozenset()
    #: Every path the tool reported on at all (absent or, by elimination, present).
    checked_paths: frozenset[str] = frozenset()
    #: Concatenated call inputs, for the legacy mention heuristic.
    text: str = ""


def observe_sandbox(trajectory: list, sandbox_tools) -> SandboxObservation:
    """Read the real outcomes out of the sandbox tools' result text.

    Reads the RESULT TEXT rather than ``ToolResult.success``: the patch tools
    return failures as ordinary strings rather than raising, so ``success`` is
    ``True`` even for ``env_missing`` and non-zero-exit calls. The text is the only
    place the truth reaches this module.

    The tool's ``still absent — /a, /b`` line is its own ``stat`` INSIDE the
    rootfs, so a path listed there is genuinely missing from the graded
    environment. Later calls supersede earlier ones (the agent may write the file
    after being warned), so the LAST report for a path wins — and a path that
    stopped being listed once the tool checked again is treated as present.
    """
    wanted = {str(t).lower() for t in (sandbox_tools or ())}
    obs_calls = obs_env = obs_ok = obs_fail = 0
    chunks: list[str] = []
    # path -> whether the most recent observation said it was absent.
    path_absent: dict[str, bool] = {}

    for step in trajectory or []:
        name = (getattr(step, "tool_name", None) or "").lower()
        content = getattr(step, "content", "") or ""
        if not name:
            match = re.match(r"\s*([A-Za-z_]\w*)\s*\(", content)
            name = match.group(1).lower() if match else ""
        if name not in wanted:
            continue
        obs_calls += 1
        chunks.append(content)
        tool_input = getattr(step, "tool_input", None)
        if tool_input is not None:
            chunks.append(str(tool_input))

        result = getattr(step, "tool_result", None)
        body = " ".join(filter(None, [
            (getattr(result, "output", "") or "") if result is not None else "",
            (getattr(result, "error", "") or "") if result is not None else "",
        ])) if result is not None else ""
        if not body:
            continue

        if ENV_MISSING_MARKER in body:
            obs_env += 1
            # No container => nothing is observable about any path. Deliberately
            # records NOTHING about presence: claiming "absent" here would be
            # true but would conflate "the file is missing" with "there was
            # nowhere for it to be", and those need different handling.
            continue

        codes = _EXIT_CODE_RE.findall(body)
        if codes:
            if any(c.strip() == "0" for c in codes):
                obs_ok += 1
            else:
                obs_fail += 1

        # The tool's in-rootfs check. Everything it reported on this call is
        # observed; the ones it names are absent, the rest are present.
        reported = _parse_absent_paths(body)
        if reported is not None:
            for p in path_absent:
                if p not in reported:
                    path_absent[p] = False
            for p in reported:
                path_absent[p] = True
        elif _ABSENT_PREFIX not in body.lower():
            # A successful call with no absence warning means the tool found every
            # declared path present (that is when it returns ""). Only trust this
            # when the call really ran.
            if codes and any(c.strip() == "0" for c in codes):
                for p in path_absent:
                    path_absent[p] = False

    return SandboxObservation(
        calls=obs_calls,
        env_missing_calls=obs_env,
        ok_calls=obs_ok,
        failed_calls=obs_fail,
        absent_paths=frozenset(p for p, absent in path_absent.items() if absent),
        checked_paths=frozenset(path_absent),
        text="\n".join(chunks),
    )


def _parse_absent_paths(body: str) -> Optional[frozenset[str]]:
    """Paths named in a ``still absent — /a, /b`` line, or None if there is none.

    None and ``frozenset()`` mean different things: None is "the tool said nothing
    about paths on this call", while an empty set would be "it checked and found
    nothing missing". Only the former can be safely ignored.
    """
    match = _ABSENT_RE.search(body)
    if not match:
        return None
    # The tool's line ends with a sentence ("... /root/a.json. These paths were
    # detected in the task instruction; ..."), so the trailing prose is cut at the
    # sentence boundary before splitting. Done on the CAPTURE rather than in the
    # regex because a path may itself end in a dot-extension.
    listing = match.group(1).split(". ")[0]
    paths = set()
    for chunk in listing.split(","):
        candidate = chunk.strip().rstrip(",;.")
        if candidate.startswith("/"):
            paths.add(candidate)
    return frozenset(paths) if paths else None

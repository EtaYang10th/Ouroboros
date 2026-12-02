"""SkillsBench dataset loader (task loading only; the task's own container does the work).

Each SkillsBench task is a directory under ``<data_path>/`` containing:
    task.md              YAML frontmatter (schema_version/metadata/verifier/
                         environment/agent) + a markdown instruction body
    environment/         Dockerfile, support files, and skills/<name>/SKILL.md
                         (the CANDIDATE skills the benchmark evaluates use of)
    oracle/solve.sh      reference solution (used only by the offline verifier)
    verifier/            deterministic pytest check (offline pass/fail)

This loader turns each task into a Ouroboros ``Task``: the instruction body becomes
the query, and the frontmatter + candidate-skill paths + verifier info ride in
context (for the later offline verifier and the skill-injection study). No
ground_truth is attached — the Judge grades independently; authoritative
pass/fail comes from SkillsBench's own verifier run OFFLINE.

Skill mode (the benchmark's whole point)
----------------------------------------
SkillsBench measures whether an agent USES a provided skill, under the paired
conditions upstream calls ``--skill-mode``: ``no-skill`` / ``with-skill`` /
``self-skill``. This loader implements that switch, read from the environment
variable ``OURO_SKILL_MODE``. Direct loader use defaults to ``no-skill``;
registered evaluation datasets select their mode explicitly in datasets.yaml.

The arms SHARE one accumulating asset pool (``.sea/skills/`` +
``sea_memories_skills``) and are separated only by ``--traj-dirname``. Splitting
the pool per arm was considered and rejected: carrying experience across tasks is
the whole premise being evaluated, so a per-arm wipe would benchmark a plain ReAct
agent. The single variable between arms is therefore whether the benchmark's
CURATED skills are handed over.

In ``with-skill`` the loader publishes each candidate skill's NAME and
DESCRIPTION into the prompt and asks ``run_task_bash`` to place the skill files in
the task environment, so the agent can read a body on demand. That split is
upstream's "progressive disclosure" (docs/harnesses/skill-invocation-surfaces.md)
and it matters twice over: citation-management's SKILL.md alone is 33KB against a
context that is resent every turn, and a skill the agent CHOSE to read is
distinguishable in the trajectory from one that was force-fed.

Why this is not optional: the first full run shipped names only, with no
descriptions and no files anywhere the agent could reach — 47 of 71 finished tasks
never touched a skill, so what was measured was the no-skill baseline.

Run isolation (why every task carries a ``run_id``)
---------------------------------------------------
A SkillsBench submission is the writable rootfs the agent leaves behind, not a
written answer. That rootfs used to be keyed on ``item_id`` alone, so every run
of a task wrote into ONE directory: a second run overwrote the first one's
answer, and the offline verifier — which recomputed the same path from item_id —
then graded whichever run wrote last, under whatever label it was pointed at.
Measured on the 71-task baseline: 25 clean, 25 overwritten by another arm, 21 with
no workspace; 7 of the 8 apparent passes were a different arm's artifact.

The fix is a ``run_id`` minted once per loader process and attached to every task
(see ``run_id``). ``run_task_bash`` appends it to the workspace directory name and
records it in the workspace's ``state.json``; ``run_eval`` saves ``Task.context``
verbatim into each trajectory JSON, so the verifier can read the run_id out of the
trajectories it was pointed at and grade exactly that run's artifact.

Time budgets
------------
Each ``task.md`` declares its own ``agent.timeout_sec`` (300-7200 s, median
1800) and ``verifier.timeout_sec`` (120-1800 s). Upstream's reference configs
run those values unmodified — every ``override_*`` is null and
``timeout_multiplier`` is 1.0 — and the leaderboard's submission rules class an
agent-timeout override as anti-gaming. This loader therefore carries both into
``Task.context`` so ``run_task_bash`` and ``verify_skills.py`` can size their
deadlines per task rather than sharing one flat constant across all 87.

No train/test split
-------------------
All 87 tasks are one whole set. The tasks are mutually independent packages with
their own environment, skills and verifier, so a held-out half would not measure
generalization from the other half — it would just be 43 unrelated tasks nobody
ran. Read-only/test-time conditions come from an explicit ``--frozen``.

``data_path`` (datasets.yaml) points at the ``tasks/`` root; each task's folder
name is its item_id (exposed under context["item_id"], so --item works).
"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from ouroboros.core.schemas import Task
from ouroboros.dataloader.base import BaseDataLoader

logger = logging.getLogger(__name__)

_TASK_FILE = "task.md"

#: Fallbacks for a task whose frontmatter omits a timeout. All 87 current tasks
#: declare both, so these only guard a malformed or newly added package. The
#: values are upstream's own minima (agent 300, verifier 120) rather than
#: something generous: a task with no declared budget should not silently get a
#: bigger one than the smallest task that declares one.
DEFAULT_AGENT_TIMEOUT_SEC = 300.0
DEFAULT_VERIFIER_TIMEOUT_SEC = 120.0

#: Tasks this rootless backend CANNOT build, so a run should not spend an attempt
#: on them. Each one was measured as container-never-built, which costs a full
#: task's budget (tens of minutes, three attempts) and yields no score either
#: way — the item is UNJUDGEABLE, not a 0.
#:
#: These are backend limitations, NOT agent failures, and they are excluded here
#: rather than silently scored:
#:   suricata-custom-exfil  FROM jasonish/suricata:7.0.11
#:   fix-build-agentops     FROM bugswarm/cached-images:...
#:   setup-fuzzing-py       FROM gcr.io/oss-fuzz-base/base-builder-python
#:     -> three third-party images outside SUPPORTED_BASES. skopeo can pull them,
#:        but the prepared-base step (apt shim + fakeroot + uv) is written for
#:        debian/ubuntu userland and they are not it.
#:   fix-build-google-auto  multi-stage: `COPY --from=auto` references an earlier
#:        BUILD STAGE, which a single-stage replay does not have. Supporting it
#:        means implementing multi-stage builds, not widening a whitelist.
#:
#: The denominator stays 87 for reporting (verify_skills.SUITE_SIZE): skipping an
#: item must not inflate the score, so these are reported as ungraded, exactly as
#: they were when they burned the budget first. Remove an entry when its base
#: becomes buildable.
UNBUILDABLE_ITEMS = frozenset({
    "suricata-custom-exfil",
    "fix-build-agentops",
    "setup-fuzzing-py",
    "fix-build-google-auto",
})

#: Set to "1" to load the unbuildable items anyway (e.g. to re-measure whether a
#: sandbox change made one of them work).
LOAD_UNBUILDABLE_ENV = "OURO_SKILLS_LOAD_UNBUILDABLE"

#: Env var pinning this run's identity. Set it to reattach a restarted process to
#: the workspaces an earlier process of the SAME run created; leave it unset and
#: each process mints its own.
RUN_ID_ENV = "OURO_SKILLS_RUN_ID"

#: Env var selecting the arm of the paired evaluation.
SKILL_MODE_ENV = "OURO_SKILL_MODE"
NO_SKILL, WITH_SKILL, SELF_SKILL = "no-skill", "with-skill", "self-skill"
_SKILL_MODES = (NO_SKILL, WITH_SKILL, SELF_SKILL)


def skill_mode(config: Optional[dict[str, Any]] = None) -> str:
    """The arm this run is measuring. Unknown values fail loudly.

    A typo silently degrading to the baseline would produce a "with-skill" number
    that is really a no-skill one — the exact confusion this whole change exists
    to fix.
    """
    selected = os.environ.get(SKILL_MODE_ENV)
    source = SKILL_MODE_ENV
    if selected is None:
        selected = (config or {}).get("skill_mode", NO_SKILL)
        source = "skill_mode"
    mode = str(selected).strip().lower()
    if mode not in _SKILL_MODES:
        raise ValueError(
            f"{source}={mode!r} is not one of {_SKILL_MODES}."
        )
    return mode


_RUN_ID_CACHE: str = ""


def run_id() -> str:
    """This run's id — the component that keeps two runs' workspaces apart.

    A SkillsBench submission IS the writable rootfs ``run_task_bash`` leaves
    behind, so two runs of the same item_id sharing one directory means the second
    overwrites the first one's answer and grading reads the wrong artifact.
    Measured on the 71-task baseline: 25 of the 71 directories had last been
    written by a different arm than the one being graded.

    ``item_id`` cannot separate them and neither can a per-process value: one task
    spans the worker AND the synthesized-tool subprocess, which must agree.
    ``Task.context`` is the channel both see, so the id is minted here, ONCE per
    loader process, and attached to every task.

    Set ``OURO_SKILLS_RUN_ID`` to pin it — that is how a resumed or re-invoked
    process reattaches to the same run's workspaces instead of starting fresh
    ones. Unset, it is a timestamp plus 6 random hex chars: sortable, so the
    directory listing reads chronologically, and collision-free across concurrent
    processes.
    """
    global _RUN_ID_CACHE
    if _RUN_ID_CACHE:
        return _RUN_ID_CACHE
    pinned = (os.environ.get(RUN_ID_ENV) or "").strip()
    if pinned:
        _RUN_ID_CACHE = _safe_component(pinned)
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        _RUN_ID_CACHE = f"{stamp}-{uuid.uuid4().hex[:6]}"
        # Published so any child process that re-imports this module (and any
        # later verify_skills invocation) resolves the SAME run.
        os.environ[RUN_ID_ENV] = _RUN_ID_CACHE
    return _RUN_ID_CACHE


def _safe_component(value: str) -> str:
    """Filesystem-safe form of a run id, mirroring ``_taskenv.slug``."""
    return "".join(
        c if c.isalnum() or c in ("-", "_") else "_" for c in str(value)
    ) or "run"


def _timeout_sec(section: Any, default: float) -> float:
    """A frontmatter ``timeout_sec`` as a positive float, else ``default``.

    Every one of the 87 tasks declares both ``agent.timeout_sec`` and
    ``verifier.timeout_sec``, so the default is a guard against a malformed or
    future task rather than a routine path. A non-numeric or non-positive value
    degrades to the default instead of raising: losing the task entirely would
    cost more than running it on the fallback budget.
    """
    if not isinstance(section, dict):
        return float(default)
    try:
        value = float(section.get("timeout_sec"))
    except (TypeError, ValueError):
        return float(default)
    return value if value > 0 else float(default)


def _host_scratch_root() -> str:
    """The HOST scratch root the runtime advertises as ``work_dir``.

    Read from the same env var the core's sandbox reads, so naming it in the
    prompt cannot drift from the path actually injected.
    """
    return str(os.environ.get("OURO_SANDBOX_CACHE_DIR", "/tmp/sea/cache")).rstrip("/")


def _taskenv():
    """Load the patch's task-environment helper (shared with the seed tool)."""
    path = Path(__file__).resolve().parent.parent / "base_SOP" / "tools" / "_taskenv.py"
    spec = importlib.util.spec_from_file_location("_ouro_skills_taskenv_loader", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class SkillsBenchLoader(BaseDataLoader):
    """Loader for SkillsBench (87 runnable skill-use tasks)."""

    #: Output folder each arm should write to, so a later run cannot overwrite an
    #: earlier arm's trajectories and the paired comparison stays reconstructable.
    #: Pass with --traj-dirname; the asset POOL is deliberately shared.
    ARM_TRAJ_DIRS = {
        NO_SKILL: "trajectories_noskill",
        WITH_SKILL: "trajectories_withskill",
        SELF_SKILL: "trajectories_selfskill",
    }

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self._mode = skill_mode(config)
        self._run_id = run_id()
        logger.info(
            f"SkillsBenchLoader: skill_mode={self._mode} run_id={self._run_id} "
            f"(expected --traj-dirname {self.ARM_TRAJ_DIRS[self._mode]}); "
            f"workspaces are scoped to this run_id, so grade this run with "
            f"verify_skills.py --traj <that dir>"
        )

    @staticmethod
    def _skill_specs(task_dir: Path) -> list[dict[str, str]]:
        """Name/description/in-container path for each candidate skill."""
        return _taskenv().skill_specs(task_dir)

    # Tools this loader's tasks CANNOT be done without. run_task_bash is the only
    # route into the task's real environment: without it every absolute path the
    # instruction names is missing, and the agent answers from the host instead
    # (measured on the pre-existing trajectories). run_eval's preflight reads this
    # and refuses to start when it is unregistered.
    required_tools = ("run_task_bash",)

    # Absolute paths named in a task instruction, used by _output_paths to find
    # likely deliverables. A slash after + or - is arithmetic, not a path.
    _ABS_PATH_RE = re.compile(r"(?<![\w/+\-])(/[A-Za-z0-9._\-]+(?:/[A-Za-z0-9._\-]+)*)")
    # Paths mentioned incidentally, or that are the WRONG place to work.
    _PATH_NOISE = frozenset({
        "/tmp", "/bin/bash", "/bin/sh", "/dev/null", "/etc", "/", "/root",
        "/usr/bin/env", "/app", "/logs",
    })
    _FILE_RE = re.compile(
        r"(?<![\w./-])([A-Za-z][\w.-]*\.(?:jsonl?|csv|xlsx?|txt|pdf|docx?|pptx|"
        r"py|scala|md|npz|nc|srt|wav|lean|dot|html|js|css|obj|pddl|"
        r"png|jpe?g|yaml|sh))\b",
        re.IGNORECASE,
    )
    _OUTPUT_CUE_RE = re.compile(
        r"\b(?:write|written|save|create|generate|produce|producing|submit|"
        r"implement|export|render|store|output|deliver|result(?:s)? in|"
        r"called|named)\b",
        re.IGNORECASE,
    )
    _INPUT_CUE_RE = re.compile(
        r"\b(?:read|from|input|source|provided|located at|given|using)\b",
        re.IGNORECASE,
    )

    @classmethod
    def _delivery_notice(cls, task_dir: Path, required: list[str]) -> str:
        """Name the IN-CONTAINER working directory, and correct the host one.

        The runtime appends a ``work_dir: /tmp/sea/cache/<item_id>`` line to every
        executor subtask. That path is real ON THE HOST, but this agent works
        inside a userns+chroot rootfs where the same string resolves to a
        different, in-sandbox directory that no verifier ever reads. Measured
        consequence: hvac-control wrote all five required JSON deliverables there
        with correct content and scored 0, and its own diagnosis dismissed the
        path warning as a false positive.

        It cannot be suppressed declaratively: ``tool_only_keys`` filters
        ``Task.context``, while that line is rendered from the Executor's own
        ``_work_dir`` attribute, outside the context dict. Editing the core to
        remove it is out of scope for a dataset patch. So the query — which this
        loader owns — states the in-container directory explicitly and says what
        the host path is not.

        The directory named is the one the built rootfs actually ends on (the
        Dockerfile's last WORKDIR, recorded by ``_taskenv.WORKDIR_MARKER``), read
        here from the same parse both the tool and the verifier use, so all three
        agree without a second source of truth.
        """
        workdir = _taskenv().dockerfile_workdir(task_dir)
        lines = [
            "WHERE YOUR WORK MUST LAND. Everything you do happens inside this "
            "task's own Linux container, reached ONLY through run_task_bash. "
            f"Its working directory is {workdir}, and a relative path in a "
            f"run_task_bash command resolves against {workdir} — not against "
            "any directory on the machine running you.",
            "",
            "You may also be shown a `work_dir:` line under 'Task metadata' "
            f"pointing at a {_host_scratch_root()}/... scratch path. That path "
            "belongs to the HOST, NOT to this container. Inside the container the "
            "same string resolves to an unrelated directory that GRADING NEVER "
            "READS. Do not write deliverables there, and do not treat it as the "
            "place relative paths resolve. Ignore it for every file this task "
            "asks you to produce.",
        ]
        if required:
            lines += [
                "",
                "The task's own text is authoritative about output locations. "
                f"Likely output paths inferred from it are: {', '.join(required)}. "
                "After inspecting the inputs and any relevant available skill, "
                "write a substantive first version to the requested location "
                "as soon as you can, then improve and test it. Do not leave "
                "all file writes until the end of exploration: the final "
                "response has no access to this tool. Before finishing, "
                "confirm the requested output exists with run_task_bash "
                "(e.g. `ls -l <path>`); grading reads the container's final "
                "state, not your written answer.",
            ]
        else:
            lines += [
                "",
                "If the task asks for a file or code change, write a substantive "
                "first version in this environment while you still have tool "
                "access, then improve and test it. Grading reads the final "
                "container state, not your written answer.",
            ]
        return "\n".join(lines)

    @classmethod
    def _output_paths(cls, instruction: str, workdir: str) -> list[str]:
        """Conservative output candidates from instruction lines, not input files."""
        from pathlib import PurePosixPath

        outputs: list[str] = []
        output_list = False
        for line in instruction.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            bullet = bool(re.match(r"(?:[-*]|\d+[.)])\s", stripped))
            listed = output_list and bullet
            if not bullet:
                output_list = bool(re.search(
                    r"\b(?:generate|save|write|create|produce|give).*"
                    r"\b(?:files|results|solution to)\b.*:\s*$",
                    stripped, re.IGNORECASE,
                ))
            sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", line)
            for sentence in sentences:
                cues = [
                    (m.start(), True) for m in cls._OUTPUT_CUE_RE.finditer(sentence)
                ] + [
                    (m.start(), False) for m in cls._INPUT_CUE_RE.finditer(sentence)
                ]
                cues.sort()
                candidates = [
                    (m.start(), m.group(1).rstrip(".,;:)`\"'"), True)
                    for m in cls._ABS_PATH_RE.finditer(sentence)
                ] + [
                    (m.start(), m.group(1), False)
                    for m in cls._FILE_RE.finditer(sentence)
                ]
                for index, (pos, path, absolute) in enumerate(sorted(candidates)):
                    preceding = [is_output for offset, is_output in cues if offset < pos]
                    if not listed and (not preceding or not preceding[-1]):
                        continue
                    if listed and index > 0:
                        break
                    if absolute:
                        if path in cls._PATH_NOISE:
                            continue
                    else:
                        following = sentence[pos + len(path):]
                        if re.match(r"\s+code\b", following, re.IGNORECASE):
                            continue
                        if re.search(r"\bspecified by\b.*\bin\s*[`'\"]?$", sentence[:pos],
                                     re.IGNORECASE):
                            continue
                        if any(PurePosixPath(p).name == path for p in outputs):
                            continue
                        folder = re.search(
                            r"\bin\s+[`'\"]?(/[\w./-]+)[`'\"]?\s+folder\b",
                            following, re.IGNORECASE,
                        )
                        path = str(PurePosixPath(folder.group(1) if folder else workdir) / path)
                    if path not in outputs:
                        outputs.append(path)
        return outputs[:6]

    @classmethod
    def _absolute_paths(cls, instruction: str) -> list[str]:
        """Distinct absolute paths named in the instruction, noise removed."""
        if not instruction:
            return []
        out: list[str] = []
        for match in cls._ABS_PATH_RE.findall(instruction):
            path = match.rstrip(".,;:)`\"'")
            if path in cls._PATH_NOISE or len(path) < 2:
                continue
            if path not in out:
                out.append(path)
        return out[:6]  # a handful is plenty; keeps the evidence block readable

    @staticmethod
    def _split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
        """Split a task.md into (frontmatter dict, instruction body).

        The file starts with a ``---`` fenced YAML block, then the markdown
        instruction. On any parse issue, degrade to ({}, full text) rather than
        dropping the task — a missing frontmatter must not lose the instruction.
        """
        import yaml

        if not text.startswith("---"):
            return {}, text.strip()
        parts = text.split("---", 2)
        # parts = ["", "<yaml>", "<body>"]
        if len(parts) < 3:
            return {}, text.strip()
        try:
            fm = yaml.safe_load(parts[1]) or {}
            if not isinstance(fm, dict):
                fm = {}
        except yaml.YAMLError:
            fm = {}
        return fm, parts[2].strip()

    @staticmethod
    def _skill_names(task_dir: Path) -> list[str]:
        """Candidate skill names shipped in environment/skills/<name>/SKILL.md."""
        skills_dir = task_dir / "environment" / "skills"
        if not skills_dir.is_dir():
            return []
        return sorted(
            p.parent.name for p in skills_dir.glob("*/SKILL.md")
        )

    @staticmethod
    def _skill_offer(specs: list[dict[str, str]]) -> str:
        """The prompt block that OFFERS the skills, without pasting their bodies.

        Names + descriptions + where to read the full text. Upstream calls this
        progressive disclosure: the description is what lets the agent judge
        relevance, and the body is fetched only if it decides to. Handing over the
        bodies instead would cost ~33KB per turn and would also make "used a skill"
        unmeasurable, since the agent could no longer choose not to.
        """
        if not specs:
            return ""
        lines = [
            "AVAILABLE SKILLS. Reference guides written for this kind of task are "
            "installed in this task's environment. Each entry below gives a name, "
            "what it covers, and the file holding the full instructions. If one is "
            "relevant, READ IT FIRST with run_task_bash (e.g. "
            "`cat /skills/<name>/SKILL.md`) before designing your own approach — "
            "they encode the domain's methods and pitfalls, and a skill folder may "
            "also carry references/ and assets/ files worth listing. They are "
            "guidance, not instructions to follow blindly: the task statement "
            "always wins.",
            "",
        ]
        for s in specs:
            desc = s.get("description") or "(no description provided)"
            lines.append(f"- {s['name']} — {desc}")
            lines.append(f"  full text: {s['path']}")
        return "\n".join(lines)

    def _dir_to_task(self, task_dir: Path) -> Optional[Task]:
        """Convert one task directory to a Task, or None if it has no task.md."""
        md = task_dir / _TASK_FILE
        if not md.exists():
            return None
        text = md.read_text(encoding="utf-8", errors="replace")
        fm, body = self._split_frontmatter(text)
        meta = fm.get("metadata", {}) if isinstance(fm.get("metadata"), dict) else {}
        item_id = task_dir.name

        # with-skill: offer the benchmark's own curated skills (name + description
        # in the prompt, files placed in the environment by run_task_bash).
        #
        # The other arms get nothing FROM THE TASK PACKAGE — which is not the same
        # as getting nothing: every arm still retrieves whatever Ouroboros has
        # accumulated in its own pool. no-skill is "our agent, unaided by curated
        # skills"; self-skill is the same pool with the framework's skill retrieval
        # as the object of study. Only the curated material differs.
        specs = self._skill_specs(task_dir) if self._mode == WITH_SKILL else []
        query = body or f"(no instruction body found in {item_id}/task.md)"
        required_paths = self._output_paths(body, _taskenv().dockerfile_workdir(task_dir))
        # Appended AFTER the instruction so the task's own text is read first and
        # stays authoritative; this block only corrects where "here" is.
        query = f"{query}\n\n{self._delivery_notice(task_dir, required_paths)}"
        offer = self._skill_offer(specs)
        if offer:
            query = f"{query}\n\n{offer}"

        return Task(
            query=query,
            context={
                "item_id": item_id,
                # This RUN's id. Together with item_id it keys the writable
                # workspace, so a later run of the same task cannot overwrite an
                # earlier run's submission. It is also what lets verify_skills.py
                # find the workspace belonging to the run whose trajectories it
                # was pointed at: run_eval saves Task.context verbatim into the
                # trajectory JSON, so this value is on disk next to the answer it
                # produced. Tool-only: it is plumbing, and a prompt-visible run
                # label is one more thing for the agent to reason about.
                "run_id": self._run_id,
                # Candidate skills the benchmark ships for this task. Names are kept
                # in EVERY arm for analysis (so a no-skill run can still be told
                # which skill it was denied); only with-skill actually delivers them.
                "candidate_skills": self._skill_names(task_dir),
                "skill_mode": self._mode,
                # Read by run_task_bash: install the skill files into this task's
                # workspace clone. Absent/false => the environment stays skill-free.
                "inject_skills": bool(specs),
                # Frontmatter descriptors kept for analysis / offline verifier.
                "difficulty": meta.get("difficulty", ""),
                "category": meta.get("category", ""),
                "verifier": fm.get("verifier", {}),
                # The task's OWN declared budgets, which upstream's reference
                # configs run unmodified (every override_* is null and
                # timeout_multiplier is 1.0), and which the leaderboard's
                # submission rules treat as anti-gaming if altered. Carrying them
                # here is what lets run_task_bash size its per-call ceiling per
                # task instead of using one flat constant for all 87.
                #
                # agent_timeout_sec is tool-only: it is an execution budget, and
                # putting a number in the prompt would invite the agent to
                # reason about its own deadline rather than the task. The
                # verifier value is never prompt-relevant either but rides in
                # the existing `verifier` dict, which was already visible.
                "agent_timeout_sec": _timeout_sec(
                    fm.get("agent"), DEFAULT_AGENT_TIMEOUT_SEC),
                "verifier_timeout_sec": _timeout_sec(
                    fm.get("verifier"), DEFAULT_VERIFIER_TIMEOUT_SEC),
                # Absolute task-package dir, so run_task_bash can replay the
                # Dockerfile. Declared tool-only below: the package also holds
                # verifier/ and oracle/, and 30 of the 87 verifiers state their
                # expected values as literal constants, so a prompt-visible path
                # to it is a path to the answer key. The task's real environment
                # is reachable through the tool, which is the only place the
                # agent should be working anyway.
                "task_dir": str(task_dir),
                # The deliverable is the FILES left in the task environment (the
                # verifier grades that environment's final state, not the written
                # answer). No fence_language: there is no artifact to replay.
                # Declaring likely output paths from the instruction lets the
                # framework check mechanically whether the sandbox tool ever
                # touched them — the exact gap that made the earlier runs "succeed"
                # while working on the host.
                "delivery_contract": {
                    "sandbox_tools": ["run_task_bash"],
                    "required_paths": required_paths,
                },
                "tool_only_keys": ["task_dir", "agent_timeout_sec",
                                   "verifier_timeout_sec", "run_id"],
                "media": {"type": "none"},
            },
            # No ground_truth: authoritative pass/fail is the offline verifier's.
            ground_truth=None,
        )

    def load(
        self,
        limit: Optional[int] = None,
        random: bool = False,
    ) -> list[Task]:
        """Load every SkillsBench task directory under data_path as a Task."""
        tasks_root = self._resolve_path(self._config["data_path"])
        if not tasks_root.is_dir():
            raise FileNotFoundError(
                f"SkillsBench tasks root not found: {tasks_root}. "
                f"Expected a directory of task packages (each with {_TASK_FILE})."
            )

        # Items whose container cannot be built here are dropped BEFORE any
        # budget is spent. An explicit --item request still reaches them (that
        # filtering happens in run_eval against the loaded set), so set
        # LOAD_UNBUILDABLE_ENV to re-measure one.
        skip = (
            frozenset()
            if os.environ.get(LOAD_UNBUILDABLE_ENV, "").strip() == "1"
            else UNBUILDABLE_ITEMS
        )

        tasks: list[Task] = []
        skipped: list[str] = []
        for task_dir in sorted(p for p in tasks_root.iterdir() if p.is_dir()):
            if task_dir.name in skip:
                skipped.append(task_dir.name)
                continue
            task = self._dir_to_task(task_dir)
            if task is not None:
                tasks.append(task)

        logger.info(f"SkillsBenchLoader: {len(tasks)} tasks from {tasks_root}.")
        if skipped:
            logger.info(
                f"SkillsBenchLoader: skipped {len(skipped)} task(s) this backend "
                f"cannot build: {', '.join(skipped)}. They stay in the reported "
                f"denominator as ungraded; set {LOAD_UNBUILDABLE_ENV}=1 to load them."
            )
        return self._apply_limit_and_random(tasks, limit, random)

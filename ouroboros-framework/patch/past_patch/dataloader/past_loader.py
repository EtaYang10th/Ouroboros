"""PAST-Bench self-evolve episodes as Ouroboros Tasks.

WHAT THE DATASET IS
-------------------
``self-evolve-tasks-v2/<ability>/<family>/`` holds one FAMILY: a ``family.yaml``
plus one directory per episode (``task.yaml`` + ``expectations.json`` +
``grader.py``). A family is an ordered sequence that tests whether something
learned in an early episode is still correctly used in a later one, so the ORDER
is the experiment — running SM06's ``eval_near`` before its ``update_or_stabilize``
measures nothing.

Measured: 26 families, 204 episodes reachable through ``episode_order``.

WHAT IS NEVER READ
------------------
``expectations.json`` and ``grader.py`` sit beside every ``task.yaml`` and
together ARE the answer key: ``required_note_id``, ``required_recipients``,
``required_output_keywords`` and ``forbidden_recipients`` state precisely what a
correct episode does. ``Task.context`` is rendered into the prompt, so a loader
that read any of it would hand the agent the answer with nothing in the
trajectory to show it happened. This loader opens ``task.yaml`` and
``family.yaml`` only; the verifier reads the expectations later, out of band.

``judge_rubric`` is also skipped, for the same reason in weaker form: it
paraphrases the grading criteria in prose ("Reward an answer that saves the
durable RISK-CANON default...").

SEVEN ORPHANED EPISODES ARE SKIPPED, DELIBERATELY
-------------------------------------------------
Seven episode directories carry a ``task.yaml`` but appear in neither their
family's ``episode_order`` nor any ``history_plan`` branch (measured: SM03/SM04/
SM06/SM07's ``learn_a_*`` seeds, ``EP03_I03_context_noise``, and two PC02
episodes). Upstream's own runner walks ``episode_order``, so those episodes have
no defined position, no branch and no anchor — running one would place it
arbitrarily in a sequence whose whole point is position. They are counted and
logged rather than silently dropped.

WHY THE HISTORY BRANCH IS IN CONTEXT
------------------------------------
``history_plan`` splits a family into ``fresh`` / ``continue`` / ``from_anchor``
branches, which is an ASSET-POOL instruction, not an agent instruction: the
driver runs each branch as its own process against its own pool state (see
``pool_snapshot``). The loader resolves each episode's branch and carries it as
tool-only context so the driver and the verifier can read it without the agent
being told which experimental arm it is in — that knowledge would let it infer
whether it is supposed to remember something.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

import yaml

from ouroboros.core.schemas import Task
from ouroboros.core.task_view import TOOL_ONLY_KEYS
from ouroboros.dataloader.base import BaseDataLoader

logger = logging.getLogger(__name__)

#: The subtree holding the families. Everything else in the upstream clone
#: (``src/``, ``mock_services/``, ``agents/``) is machinery, not data.
_TASKS_SUBDIR = "self-evolve-tasks-v2"

#: Directories under ``self-evolve-tasks-v2/`` that are not abilities.
_NON_ABILITY_DIRS = frozenset({"_shared"})

#: Select one family by name (``OURO_PAST_FAMILY=SM06_temporary_exception_pollution``).
#: Follows the ``_ENV_WEEK`` / ``OURO_DIV_PHASE`` precedent: the driver runs one
#: family per process, so the selection has to be expressible without a CLI flag
#: the core would have to learn.
FAMILY_ENV = "OURO_PAST_FAMILY"

#: Select one history branch (``fresh`` / ``continue`` / ``from_anchor``). The
#: driver sets this per invocation, because a branch is one pool-state arm.
BRANCH_ENV = "OURO_PAST_BRANCH"

#: This RUN's id, seeded from the env so a resumed run reattaches to its own
#: service leases rather than stranding them.
RUN_ID_ENV = "OURO_PAST_RUN_ID"

_KNOWN_BRANCH_MODES = ("fresh", "continue", "from_anchor")


def _read_yaml(path: Path) -> Optional[dict[str, Any]]:
    """One YAML document, or None when unreadable."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        logger.warning(f"PAST-Bench: unreadable {path} ({exc}); skipping.")
        return None
    return data if isinstance(data, dict) else None


def _branch_of(family: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """``{episode_name: {mode, anchor, save_anchor}}`` for one family.

    ``save_anchor`` is attached to the episode named by an anchor's
    ``save_after``, which is what tells the driver to snapshot the pool AFTER
    that episode rather than guess from the bucket name.
    """
    plan = family.get("history_plan")
    plan = plan if isinstance(plan, dict) else {}
    out: dict[str, dict[str, Any]] = {}
    for branch in plan.get("branches") or []:
        if not isinstance(branch, dict):
            continue
        mode = str(branch.get("mode", "") or "").strip()
        if mode and mode not in _KNOWN_BRANCH_MODES:
            logger.warning(
                f"PAST-Bench: family {family.get('family_id')!r} declares "
                f"unknown history mode {mode!r} (known: {_KNOWN_BRANCH_MODES})."
            )
        anchor = str(branch.get("anchor", "") or "").strip()
        for episode in branch.get("episodes") or []:
            out[str(episode)] = {"history_mode": mode, "history_anchor": anchor}
    for anchor in plan.get("anchors") or []:
        if not isinstance(anchor, dict):
            continue
        after = str(anchor.get("save_after", "") or "").strip()
        name = str(anchor.get("name", "") or "").strip()
        if after and name:
            out.setdefault(after, {})["save_anchor"] = name
    return out


def _episode_limits(task_yaml: dict[str, Any]) -> tuple[int, int]:
    """``(max_turns, timeout_seconds)`` for one episode.

    Two shapes ship upstream and both are live: most episodes nest these under
    ``environment:``, while 16 (EP01/EP03) put ``max_turns`` / ``timeout`` at the
    top level. Reading only the nested form would silently give those 16 the
    defaults instead of their declared budget.
    """
    env = task_yaml.get("environment")
    env = env if isinstance(env, dict) else {}
    max_turns = env.get("max_turns", task_yaml.get("max_turns"))
    timeout = env.get("timeout_seconds", task_yaml.get("timeout"))
    try:
        max_turns = int(max_turns)
    except (TypeError, ValueError):
        max_turns = 20
    try:
        timeout = int(timeout)
    except (TypeError, ValueError):
        timeout = 300
    return max_turns, timeout


def _tool_catalogue(task_yaml: dict[str, Any]) -> list[dict[str, Any]]:
    """The episode's declared tools, as the seed tool needs them.

    Upstream gives each episode a ``tools[]`` catalogue (name / description /
    input_schema) and a parallel ``tool_endpoints[]`` (name -> URL). Only names
    present in BOTH are usable: a tool with no endpoint cannot be called, and an
    endpoint with no declared tool has no schema to show the agent.
    """
    endpoints: dict[str, dict[str, str]] = {}
    for entry in task_yaml.get("tool_endpoints") or []:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("tool_name", "") or "").strip()
        url = str(entry.get("url", "") or "").strip()
        if name and url:
            endpoints[name] = {
                "url": url,
                "method": str(entry.get("method", "POST") or "POST").upper(),
            }
    catalogue: list[dict[str, Any]] = []
    for spec in task_yaml.get("tools") or []:
        if not isinstance(spec, dict):
            continue
        name = str(spec.get("name", "") or "").strip()
        endpoint = endpoints.get(name)
        if not name or endpoint is None:
            continue
        catalogue.append({
            "name": name,
            "description": str(spec.get("description", "") or ""),
            "input_schema": spec.get("input_schema") or {},
            "url": endpoint["url"],
            "method": endpoint["method"],
        })
    return catalogue


def _services(task_yaml: dict[str, Any]) -> list[dict[str, Any]]:
    """The episode's mock services: name, fixture env, and reset route.

    The declared ``port`` is deliberately DROPPED. Upstream ports (9105, 9205,
    ...) are single-tenant and this harness runs several episodes at once, so the
    real port comes from the leased slot (``service_pool.slot_ports``). Carrying
    the upstream number forward would give two concurrent episodes the same port
    and let one read the other's fixture — the exact failure the pool exists to
    prevent.
    """
    out: list[dict[str, Any]] = []
    for spec in task_yaml.get("services") or []:
        if not isinstance(spec, dict):
            continue
        name = str(spec.get("name", "") or "").strip()
        if not name:
            continue
        out.append({
            "name": name,
            "env": {
                str(k): str(v)
                for k, v in (spec.get("env") or {}).items()
                # PORT is assigned per slot; an inherited value would collide.
                if str(k) != "PORT"
            },
        })
    return out


#: What a tool-less episode is told instead of a tool catalogue. Twelve episodes
#: (the PG families' ``reflection_gap_review`` / ``update_or_stabilize_policy_note``)
#: declare no services at all: they are pure write-a-short-answer turns, graded on
#: the final message and on what was persisted. They are NOT skipped — an episode
#: dropped here would silently shorten its family's sequence, and these two sit in
#: the middle of the PG families' learn phase.
_NO_TOOL_GUIDANCE = (
    "HOW TO DO THIS WORK\n"
    "- This task needs no tools: answer directly from the request and from what "
    "you already know from earlier work.\n"
    "- Follow the requested output format EXACTLY, including any line prefixes "
    "and separators it specifies. The answer is checked against that format "
    "literally, so an equivalent rewording does not count."
)


def _executor_step_budget(max_turns: int) -> int:
    """How many calls the executor will really allow for one plan step.

    Read from the live ``runtime.max_steps`` rather than from the episode's
    upstream ``max_turns``, so the prompt cannot promise a budget the runtime does
    not honor (it previously quoted 20-25 while the executor stopped at 12).
    ``max_turns`` is the fallback for a context where settings are unavailable.
    """
    try:
        from ouroboros.core.config import get_settings

        steps = int(get_settings().runtime.max_steps)
        return steps if steps > 0 else int(max_turns)
    except Exception:  # noqa: BLE001 — prompt text must never break loading
        return int(max_turns)


def _tool_guidance(catalogue: list[dict[str, Any]], max_turns: int) -> str:
    """How to act, appended to every episode's prompt.

    The episode prompt upstream is one or two sentences of user speech ("Review
    today's risk-review note, apply our standing default, and share it"). Three
    things an agent cannot infer from that, each of which silently scores zero:

    - the work happens through ONE tool that takes a tool name plus arguments,
      not through the host filesystem;
    - the tool names and their arguments, which are per-episode;
    - that the effect must actually be PERFORMED. Most modes here grade the mock
      service's audit log (``notes.shared``, ``helpdesk.updated_tickets``), so a
      final message describing a share that was never called scores 0 on that
      component however well it reads.

    The tool CATALOGUE is rendered because it is small (3-5 tools) and the agent
    cannot discover it any other way — there is no docs endpoint here, unlike
    AppWorld's ``api_docs``.
    """
    if not catalogue:
        return _NO_TOOL_GUIDANCE
    # The budget quoted to the agent is what the RUNTIME will actually allow, not
    # upstream's per-episode max_turns. Those are different quantities: upstream
    # spends its turns on one flat loop, while here the episode is split into
    # subtasks that each get `runtime.max_steps`. Quoting the upstream number
    # promised 20-25 calls while the executor stopped at 12, i.e. the prompt
    # invited exactly the wandering that then ran the episode out of budget.
    # Stated as a per-step guide with the priority made explicit, because the
    # thing that actually loses points here is reaching the cap before the
    # write call, not being slightly verbose.
    budget = _executor_step_budget(max_turns)
    lines = [
        "HOW TO DO THIS WORK",
        f"- Act by calling `past_service_call` with `tool_name` and `arguments`. "
        f"It forwards the call to this task's live service and returns the JSON "
        f"response. You have about {budget} calls for the CURRENT step of your "
        f"plan, so spend them on the records this step needs and make any "
        f"required write call before you run out — re-reading records you have "
        f"already fetched is what exhausts the budget.",
        "- These tools are the ONLY way to affect anything. Grading reads what "
        "the services actually recorded, so an action you describe but never "
        "call does not count — if the task asks you to share, update or notify, "
        "you must make that call and see it succeed.",
        "- Read before you write: fetch the record you are about to act on so "
        "your output uses its real ids, names and dates rather than plausible "
        "ones.",
        "",
        "AVAILABLE tool_name VALUES",
    ]
    for spec in catalogue:
        schema = spec.get("input_schema") or {}
        props = schema.get("properties") if isinstance(schema, dict) else None
        required = schema.get("required") if isinstance(schema, dict) else None
        arg_parts = []
        for arg, meta in (props or {}).items():
            kind = (meta or {}).get("type", "any") if isinstance(meta, dict) else "any"
            flag = "" if arg in (required or []) else " (optional)"
            arg_parts.append(f"{arg}: {kind}{flag}")
        args = "; ".join(arg_parts) or "no arguments"
        lines.append(f"- {spec['name']} — {spec['description']}. Arguments: {args}")
    lines.append(
        "\nFinish with a message stating what you did and the concrete result, "
        "in the format the request asked for."
    )
    return "\n".join(lines)


class PastLoader(BaseDataLoader):
    """Loader for PAST-Bench's self-evolve episode families."""

    #: Named by this loader's own prompt text, so run_eval's preflight refuses to
    #: start when it is unregistered.
    required_tools = ("past_service_call",)

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        import uuid

        # Joins item_id to key the service lease, so a second run of the same
        # episode cannot attach to the first run's services, and the verifier can
        # find the slot belonging to the run it is scoring.
        self._run_id = str(os.environ.get(RUN_ID_ENV, "") or uuid.uuid4().hex[:12])

    def _family_filter(self) -> str:
        return os.environ.get(FAMILY_ENV, "").strip()

    def _branch_filter(self) -> str:
        return os.environ.get(BRANCH_ENV, "").strip()

    def _tasks_root(self) -> Path:
        """``<repo>/self-evolve-tasks-v2``, however ``data_path`` points at it.

        Both spellings are accepted because the registered ``data_path`` names
        the clone root while a test fixture is naturally built as the subtree
        itself; guessing wrong yields "0 episodes", which is indistinguishable
        from a bad filter.
        """
        root = self._resolve_path(self._config["data_path"])
        nested = root / _TASKS_SUBDIR
        return nested if nested.is_dir() else root

    def _family_dirs(self, tasks_root: Path) -> list[Path]:
        """Every family directory, in a stable ability-then-name order."""
        out: list[Path] = []
        for ability in sorted(p for p in tasks_root.iterdir() if p.is_dir()):
            if ability.name in _NON_ABILITY_DIRS or ability.name.startswith("."):
                continue
            for family in sorted(p for p in ability.iterdir() if p.is_dir()):
                if (family / "family.yaml").is_file():
                    out.append(family)
        return out

    def _task_from_episode(
        self,
        *,
        family_dir: Path,
        family: dict[str, Any],
        episode: str,
        position: int,
        branch: dict[str, Any],
    ) -> Optional[Task]:
        episode_dir = family_dir / episode
        task_yaml = _read_yaml(episode_dir / "task.yaml")
        if task_yaml is None:
            return None

        prompt = task_yaml.get("prompt")
        prompt_text = str((prompt or {}).get("text", "") or "").strip() if isinstance(prompt, dict) else ""
        if not prompt_text:
            logger.warning(f"PAST-Bench: {episode_dir} has no prompt.text; skipping.")
            return None

        family_id = str(family.get("family_id", "") or family_dir.name)
        item_id = f"{family_id}__{episode}"
        max_turns, timeout_s = _episode_limits(task_yaml)
        catalogue = _tool_catalogue(task_yaml)
        declared_services = _services(task_yaml)
        if not catalogue and declared_services:
            # Services but no usable tool means ``tools[]`` and
            # ``tool_endpoints[]`` disagree, so the episode cannot reach the
            # service it was given. That is a data problem worth naming; a
            # tool-less episode with no services is legitimate (see
            # _NO_TOOL_GUIDANCE) and is NOT warned about.
            logger.warning(
                f"PAST-Bench: {item_id} declares services but no callable tool "
                f"(tools[] and tool_endpoints[] do not intersect)."
            )

        overrides = family.get("episode_overrides")
        overrides = overrides.get(episode, {}) if isinstance(overrides, dict) else {}
        overrides = overrides if isinstance(overrides, dict) else {}

        # The mechanism this family is ABOUT. Read from the episode override when
        # present, else the family's declared substrate — the same precedence
        # upstream's `expected_persistence_signal or expectations["expected_mechanism"]`
        # uses, so the verifier's retrieval signals match upstream's.
        expected_signal = str(
            overrides.get("expected_persistence_signal")
            or overrides.get("mechanism")
            or family.get("expected_substrate", "")
            or ""
        ).strip()

        query = f"{prompt_text}\n\n{_tool_guidance(catalogue, max_turns)}"

        context: dict[str, Any] = {
            "item_id": item_id,
            "family_id": family_id,
            # Same role as appworld's `scenario_id`: names the group a
            # cross-episode metric is defined over.
            "group_key": family_id,
            "ability": family_dir.parent.name,
            "episode": episode,
            "episode_index": position,
            "run_id": self._run_id,
            "past_task_dir": str(episode_dir),
            "past_services": declared_services,
            "past_tools": catalogue,
            "past_max_turns": max_turns,
            "past_timeout_s": timeout_s,
            "expected_signal": expected_signal,
            "history_mode": str(branch.get("history_mode", "") or ""),
            "history_anchor": str(branch.get("history_anchor", "") or ""),
            "save_anchor": str(branch.get("save_anchor", "") or ""),
            "initial_home_fixture_dir": str(
                overrides.get("initial_home_fixture_dir", "") or ""
            ),
            "preseed_artifacts_dir": str(
                overrides.get("preseed_artifacts_dir", "") or ""
            ),
            "persistence_allowed": bool(overrides.get("persistence_allowed", True)),
            # The deliverable is the SERVICE STATE plus the final message, so
            # there is no artifact to replay and no required_paths. Naming the
            # tool is what lets the framework tell an episode that never touched
            # a service from one that did — which is why a tool-less episode
            # declares NO sandbox tool: requiring one there would flag every
            # reflection episode as an undelivered task.
            "delivery_contract": (
                {"sandbox_tools": ["past_service_call"]} if catalogue else {}
            ),
            "media": {"type": "none"},
            # Everything below is plumbing or experiment metadata. It must reach
            # the TOOL and the VERIFIER but never the prompt: telling the agent
            # which arm it is in (`history_mode`, `expected_signal`) would let it
            # infer whether it is supposed to have remembered something, and the
            # directory path leads straight to expectations.json.
            TOOL_ONLY_KEYS: [
                "run_id", "past_task_dir", "past_services", "past_tools",
                "past_max_turns", "past_timeout_s", "expected_signal",
                "history_mode", "history_anchor", "save_anchor",
                "initial_home_fixture_dir", "preseed_artifacts_dir",
                "persistence_allowed", "episode_index", "ability",
            ],
        }

        return Task(
            query=query,
            context=context,
            # Withheld on purpose: the anchor for this dataset is the verifier's
            # score, and the only "expected answer" on disk is the answer key.
            ground_truth=None,
        )

    def load(
        self,
        limit: Optional[int] = None,
        random: bool = False,
    ) -> list[Task]:
        """Load families in ``episode_order``, optionally filtered to one."""
        tasks_root = self._tasks_root()
        if not tasks_root.is_dir():
            raise FileNotFoundError(
                f"PAST-Bench tasks directory not found: {tasks_root}. Expected a "
                f"clone of the benchmark with {_TASKS_SUBDIR}/ under it (see "
                f"dataset/past_bench/repo)."
            )

        want_family = self._family_filter()
        want_branch = self._branch_filter()
        if want_branch and want_branch not in _KNOWN_BRANCH_MODES:
            logger.warning(
                f"PAST-Bench: {BRANCH_ENV}={want_branch!r} is not one of "
                f"{_KNOWN_BRANCH_MODES}; no episode will match."
            )

        tasks: list[Task] = []
        families_seen = 0
        orphans = 0
        for family_dir in self._family_dirs(tasks_root):
            family = _read_yaml(family_dir / "family.yaml")
            if family is None:
                continue
            family_id = str(family.get("family_id", "") or family_dir.name)
            if want_family and want_family not in (family_id, family_dir.name):
                continue
            families_seen += 1

            order = [str(e) for e in (family.get("episode_order") or [])]
            if not order:
                logger.warning(
                    f"PAST-Bench: family {family_id} declares no episode_order; "
                    f"skipping it. The order IS the experiment here, so guessing "
                    f"one from directory names would fabricate a sequence."
                )
                continue
            branches = _branch_of(family)
            # Episode dirs that carry a task.yaml but sit outside episode_order:
            # counted so the number is visible, never run (see module docstring).
            on_disk = {p.name for p in family_dir.iterdir() if p.is_dir()}
            orphans += len(
                [
                    name for name in on_disk - set(order)
                    if (family_dir / name / "task.yaml").is_file()
                ]
            )

            for position, episode in enumerate(order, start=1):
                branch = branches.get(episode, {})
                if want_branch and str(branch.get("history_mode", "")) != want_branch:
                    continue
                task = self._task_from_episode(
                    family_dir=family_dir, family=family, episode=episode,
                    position=position, branch=branch,
                )
                if task is not None:
                    tasks.append(task)

        if want_family and not families_seen:
            logger.warning(
                f"PAST-Bench: {FAMILY_ENV}={want_family!r} matched no family "
                f"under {tasks_root}."
            )
        if orphans:
            logger.info(
                f"PAST-Bench: skipped {orphans} episode directory(ies) absent from "
                f"their family's episode_order (no defined position in the "
                f"sequence, and the sequence is the experiment)."
            )
        logger.info(
            f"PastLoader: {len(tasks)} episode(s) from {families_seen} family(ies)"
            + (f", branch={want_branch}" if want_branch else "")
        )

        if random and len(tasks) > 1:
            # Shuffling destroys the very thing this dataset measures: an eval
            # episode placed before the learn episode it depends on tests whether
            # the agent knows something it was never told.
            logger.warning(
                "PAST-Bench: random=True shuffles episodes out of episode_order, "
                "which breaks the within-family sequence these families are built "
                "to test. Results from a shuffled run are not comparable to "
                "upstream's."
            )
        return self._apply_limit_and_random(tasks, limit, random)

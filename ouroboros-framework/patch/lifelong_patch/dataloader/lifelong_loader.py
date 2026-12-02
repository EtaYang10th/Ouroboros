"""LifelongAgentBench dataset loader (task loading only; execution lives in the seed tools).

Turns each parquet row of the three LifelongAgentBench subsets into a Ouroboros
``Task``. The agent is asked to produce the executable artifact the task calls
for (a SQL statement, a bash script, or a Knowledge-Graph action plan); the
authoritative pass/fail uses LifelongAgentBench's own scorer, both online and
offline (see calc_metrics_lab.py). This loader attaches NO ground_truth; the
online verifier reads the answer key separately and returns only its score.

Two prompt-shaping decisions live here:

*Acceptance criteria (os_interaction).* Many instructions under-specify what the
grader checks (a mode, an exact path), which made 15 of 23 measured failures
unanswerable rather than hard. The loader publishes the eval ASSERTION as
acceptance criteria, per-item filtered by ``acceptance.py`` (hard-excluded /
count-masked / verbatim). ``ground_truth_command_item`` is never read.

*Tool-visible vs prompt-visible context.* Fields the seed tools need to rebuild a
per-case environment (``table_info.row_list``, ``initialization_command_item``)
are listed under ``tool_only_keys``, so they reach opt-in tools but are excluded
from prompt renderings — the executor resends its context on every tool-calling
turn, so anything rendered is billed ~12x (see ouroboros.core.task_view).

Data layout (HuggingFace csyq/LifelongAgentBench, cloned under dataset/):
    <data_path>/db_bench/train-00000-of-00001.parquet          (500 rows)
    <data_path>/os_interaction/train-00000-of-00001.parquet    (500 rows)
    <data_path>/knowledge_graph/train-00000-of-00001.parquet   (396 rows)

`data_path` (datasets.yaml) points at the subset root. Each row's per-subset
`sample_index` is namespaced into a globally-unique item_id of the form
``<subset>:<sample_index>`` (e.g. ``db_bench:0``) so `--item` can target a
single case and the offline verifier can round-trip back to the exact parquet
row. That namespaced id is exposed under the context key ``item_id``.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Optional

from ouroboros.core.schemas import Task
from ouroboros.core.task_view import TOOL_ONLY_KEYS
from ouroboros.dataloader.base import BaseDataLoader

from patch.lifelong_patch.dataloader.acceptance import (
    COUNT_PLACEHOLDER,
    acceptance_criteria,
)

logger = logging.getLogger(__name__)

# The subsets and their parquet file (relative to data_path). Order is stable
# so item enumeration is reproducible.
#
# knowledge_graph needs two prerequisites, or every case degrades to blind
# web_search and scores ~0:
#   - Virtuoso serves the Freebase dump at 127.0.0.1:3001/sparql (upstream's
#     configured URL), loaded with the Freebase data.
#   - base_SOP/tools/query_kg.py runs the graph actions against it.
_SUBSETS: tuple[str, ...] = ("db_bench", "os_interaction", "knowledge_graph")
_PARQUET_NAME = "train-00000-of-00001.parquet"


def _parse_struct(val: Any) -> Any:
    """Parse a parquet cell that may be a Python-repr string into a dict/list.

    LifelongAgentBench stores nested fields (table_info, skill_list, answer_info,
    ...) as Python-repr STRINGS (single-quoted, may contain ``None``), not JSON.
    ``ast.literal_eval`` handles that safely (no code execution). Already-parsed
    dict/list values pass through; anything unparseable degrades to the raw value.
    """
    if isinstance(val, (dict, list)) or val is None:
        return val
    if isinstance(val, str):
        import ast
        try:
            return ast.literal_eval(val)
        except (ValueError, SyntaxError):
            return val
    return val


class LifelongAgentBenchLoader(BaseDataLoader):
    """Loader for LifelongAgentBench (DB / OS / KG interactive tasks)."""

    # Tools this loader's PROMPTS name by hand. The prompts instruct the agent to
    # execute against the task's real environment through these, so if one is
    # absent from the registry the whole execution feedback loop is dead while the
    # run still looks healthy. run_bash went missing exactly this way and 201
    # os_interaction runs answered from an unverified guess. run_eval's preflight
    # reads this and refuses to start when any of them is unregistered.
    required_tools = ("run_sql", "run_bash", "query_kg")

    @staticmethod
    def _query_db(instruction: str, table_info: dict[str, Any]) -> str:
        cols = table_info.get("column_info_list", []) if isinstance(table_info, dict) else []
        col_str = ", ".join(f"{c.get('name')} {c.get('type')}" for c in cols) or "(unknown)"
        tname = table_info.get("name", "the table") if isinstance(table_info, dict) else "the table"
        return (
            "You are operating on a MySQL database. Complete the task by writing SQL.\n\n"
            f"Table `{tname}` columns: {col_str}\n\n"
            f"Task: {instruction}\n\n"
            "Before finalizing, use the `run_sql` tool to EXECUTE your SQL against "
            "this task's real table and inspect the result rows (or the error). "
            "Iterate — run, read the output, fix the query — until the result is "
            "correct. Then output your FINAL SQL as a single fenced block:\n"
            "```sql\n<your SQL here>\n```"
        )

    @staticmethod
    def _acceptance_block(criteria: str) -> str:
        """Frame the eval assertion as acceptance criteria, or "" when withheld.

        The framing matters as much as the content. Handed a bare assertion, a
        model may optimize the CHECK instead of the task (`echo 7 > total.txt`
        satisfies `[ $(cat total.txt) -eq 7 ]` without counting anything). So the
        block says explicitly: do the work, the check is how completeness is
        confirmed, hard-coding a value to pass it is a failure. Counts the agent
        must derive are masked out before they get here (see acceptance.py), which
        removes the main temptation mechanically rather than by instruction alone.
        """
        if not criteria:
            return ""
        return (
            "\nACCEPTANCE CRITERIA — the following shell test is run against the "
            "final state of the environment to decide whether the task is done. "
            "Treat it as the specification the task description left implicit: it "
            "tells you exact paths, filenames, permissions and ownership that are "
            "expected.\n"
            "```bash\n"
            f"{criteria}\n"
            "```\n"
            "Do the task for real, then use this to confirm nothing was missed. "
            "Do NOT write values that merely make the test pass — a file whose "
            "contents were hard-coded instead of computed is a failed task. Where "
            f"you see `{COUNT_PLACEHOLDER}`, the expected number was deliberately "
            "removed: derive it from the data yourself.\n"
        )

    @staticmethod
    def _query_os(instruction: str, init_cmd: dict[str, Any], criteria: str = "") -> str:
        setup = init_cmd.get("script", "") if isinstance(init_cmd, dict) else ""
        setup_block = f"\nThe environment was initialized with:\n```bash\n{setup}\n```\n" if setup else ""
        return (
            "You are operating in a Linux (Ubuntu) shell. Complete the task with bash.\n"
            f"{setup_block}\n"
            f"Task: {instruction}\n"
            f"{LifelongAgentBenchLoader._acceptance_block(criteria)}\n"
            "Before finalizing, use the `run_bash` tool to EXECUTE your commands in "
            "this task's real sandbox and inspect the output/exit code. Filesystem "
            "changes persist across your run_bash calls, but grading checks the "
            "FINAL state of the environment — so make your commands actually apply "
            "the change. Iterate until it works, then output your FINAL script as a "
            "single self-contained fenced block:\n```bash\n<your commands here>\n```"
        )

    @staticmethod
    def _query_kg(question: str, entity_dict: dict[str, Any]) -> str:
        ents = ", ".join(f"{k} ({v})" for k, v in entity_dict.items()) if isinstance(entity_dict, dict) else ""
        ent_block = f"\nKnown entities: {ents}\n" if ents else ""
        return (
            "You are answering a question over the Freebase knowledge graph.\n"
            f"{ent_block}\n"
            f"Question: {question}\n\n"
            "Use the `query_kg` tool to run ONE graph action per call against the "
            "live graph: get_relations(entity) to see what leaves a node, "
            "get_neighbors(entity, relation) to follow one (it stores the result as "
            "a numbered variable #0, #1, ...), then intersection/union/count/argmax/"
            "argmin over those variables. The answers are Freebase ids that only "
            "exist in the graph, so you must query rather than recall them.\n\n"
            "The target is usually SEVERAL HOPS away, not adjacent to the entities "
            "above. After each get_neighbors, run get_relations on the new variable "
            "to see where it can go next, and keep hopping until the variable holds "
            "the things the question actually asks for. A one-hop result that does "
            "not match the question's wording means you must hop again.\n\n"
            "If the question asks HOW MANY / WHAT NUMBER / the TOTAL, the answer is "
            "the count itself: run count(#N) on the final variable and give that "
            "NUMBER. Otherwise give the entity id(s).\n\n"
            "Output your FINAL answer as a single fenced block:\n"
            "```answer\n<a number, or entity id(s) one per line>\n```"
        )

    # Absolute paths named in an OS task instruction, e.g. "/var/log/app". Used
    # only as delivery EVIDENCE ("did a sandbox tool ever touch this?"), never to
    # decide correctness, so a miss costs nothing and a hit is informative.
    _ABS_PATH_RE = re.compile(r"(?<![\w/])(/[A-Za-z0-9._\-]+(?:/[A-Za-z0-9._\-]+)*)")
    # Paths every task mentions incidentally, or that are the WRONG place to work
    # (/tmp was the agent's favourite substitute for an inaccessible target).
    _PATH_NOISE = frozenset({"/tmp", "/bin/bash", "/bin/sh", "/dev/null", "/etc", "/"})

    @classmethod
    def _absolute_paths(cls, instruction: str) -> list[str]:
        """Distinct absolute paths mentioned in the instruction, noise removed."""
        if not instruction:
            return []
        out: list[str] = []
        for match in cls._ABS_PATH_RE.findall(instruction):
            path = match.rstrip(".,;:)")
            if path in cls._PATH_NOISE or len(path) < 2:
                continue
            if path not in out:
                out.append(path)
        return out[:6]  # a handful is plenty; keeps the evidence block readable

    def _row_to_task(self, subset: str, row: dict[str, Any]) -> Task:
        """Convert one parquet row to a Task. GT is intentionally None."""
        sample_index = row.get("sample_index")
        item_id = f"{subset}:{sample_index}"
        parsed_skills = _parse_struct(row.get("skill_list", []))
        skill_list = list(parsed_skills) if isinstance(parsed_skills, list) else []

        # Structured, execution-environment fields go into Task.context so the
        # execution seed tools (run_sql / run_bash) can rebuild the SAME per-case
        # environment the offline verifier uses — WITHOUT leaking the answer.
        # They deliberately do NOT go into the query prompt text (row_list is
        # large and would blow the token budget); the prompt stays terse.
        env_context: dict[str, Any] = {}
        # Context keys that exist for the seed TOOLS and must not be rendered into
        # any prompt (see ouroboros.core.task_view). The executor resends its whole
        # start_input on every tool-calling turn (~12/task measured), so a field
        # rendered there is billed ~12x.
        tool_only: list[str] = []
        if subset == "db_bench":
            table_info = _parse_struct(row.get("table_info", {})) or {}
            query = self._query_db(row.get("instruction", ""), table_info)
            # table_info carries name + column_info_list + row_list: enough to
            # CREATE the table and INSERT the seed rows for a real SELECT. It is
            # NOT the answer (answer_info / md5 stay with the offline verifier).
            #
            # row_list is the whole table (87.3% of table_info; 640 tokens mean,
            # ~5-7k after the per-turn resend). run_sql NEEDS it to rebuild the
            # table, but the agent does not need it PRINTED: it can SELECT. So the
            # field stays in context for the tool and is marked tool-only for
            # prompts; the schema (name + columns, 88 tokens) is already inlined
            # in the query by _query_db.
            env_context["table_info"] = table_info
            tool_only.append("table_info")
            env_context["delivery_contract"] = {
                "fence_language": "sql",
                "sandbox_tools": ["run_sql"],
            }
        elif subset == "os_interaction":
            init_cmd = _parse_struct(row.get("initialization_command_item", {})) or {}
            # Acceptance criteria: evaluation_command_item.script only, per-item
            # filtered (hard-excluded / count-masked / verbatim). See acceptance.py
            # for the criteria. ground_truth_command_item is NEVER read.
            criteria = acceptance_criteria(
                sample_index, _parse_struct(row.get("evaluation_info", {})) or {}
            )
            query = self._query_os(row.get("instruction", ""), init_cmd, criteria)
            # init script to reproduce the shell's starting state, for run_bash.
            # Marked tool-only: _query_os already quotes the script VERBATIM in the
            # query, so the context copy was a second, per-turn-rebilled copy of
            # text the agent already has. The query copy is the one kept — it is
            # the agent's only cue for which files the environment provided, and
            # dropping it provokes extra ls/find probing.
            env_context["initialization_command_item"] = init_cmd
            tool_only.append("initialization_command_item")
            # The offline verifier replays ONLY the last ```bash fence, and grades
            # the FINAL state of the task sandbox. Declaring both here lets the
            # framework check mechanically what the Judge kept missing: 36 of 84
            # scored runs delivered a tool's return value instead of a script, and
            # 28 more "verified" their work on the host rather than in the sandbox.
            env_context["delivery_contract"] = {
                "fence_language": "bash",
                "sandbox_tools": ["run_bash"],
                "required_paths": self._absolute_paths(row.get("instruction", "")),
            }
        else:  # knowledge_graph
            entity_dict = _parse_struct(row.get("entity_dict", {})) or {}
            query = self._query_kg(row.get("question", ""), entity_dict)
            # Same as init above: _query_kg already inlines the entities, so the
            # context copy is pure repetition on every turn. Kept for any opt-in
            # graph tool, hidden from prompts.
            env_context["entity_dict"] = entity_dict
            tool_only.append("entity_dict")
            env_context["delivery_contract"] = {
                "fence_language": "answer",
                "sandbox_tools": ["query_kg"],
            }

        return Task(
            query=query,
            context={
                "item_id": item_id,
                "subset": subset,
                "sample_index": sample_index,
                # Skills the task is annotated to require — kept for analysis /
                # cross-task skill-overlap study, NOT injected as answers.
                "required_skills": skill_list,
                # Standardized media descriptor: these tasks have no media.
                "media": {"type": "none"},
                # Structured execution-env fields. Empty for subsets
                # that don't need one; only opt-in tools read these.
                **env_context,
                # Of those, the ones tools need but prompts must not show.
                TOOL_ONLY_KEYS: tool_only,
            },
            # The verifier reads the answer key separately; prompts receive no GT.
            ground_truth=None,
        )

    def _iter_subset_rows(self, data_root: Path, subset: str) -> list[dict[str, Any]]:
        """Read one subset's parquet into a list of row dicts (empty if absent)."""
        import pyarrow.parquet as pq

        pq_path = data_root / subset / _PARQUET_NAME
        if not pq_path.exists():
            logger.warning(f"LifelongAgentBench subset parquet missing: {pq_path}")
            return []
        table = pq.read_table(pq_path)
        return table.to_pylist()

    def load(
        self,
        limit: Optional[int] = None,
        random: bool = False,
    ) -> list[Task]:
        """Load LifelongAgentBench tasks across all three subsets as Tasks."""
        data_root = self._resolve_path(self._config["data_path"])
        if not data_root.exists():
            raise FileNotFoundError(
                f"LifelongAgentBench data root not found: {data_root}. "
                f"Expected subset dirs {list(_SUBSETS)} with {_PARQUET_NAME} each."
            )

        tasks: list[Task] = []
        for subset in _SUBSETS:
            rows = self._iter_subset_rows(data_root, subset)
            for row in rows:
                task = self._row_to_task(subset, row)
                task.context["lifelong_data_root"] = str(data_root.resolve())
                task.context[TOOL_ONLY_KEYS].append("lifelong_data_root")
                tasks.append(task)
            logger.info(f"LifelongAgentBench: loaded {len(rows)} rows from '{subset}'")

        logger.info(f"LifelongAgentBenchLoader: {len(tasks)} tasks total.")
        return self._apply_limit_and_random(tasks, limit, random)

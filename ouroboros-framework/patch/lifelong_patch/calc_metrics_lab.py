#!/usr/bin/env python3
"""Offline scorer for LifelongAgentBench (DB / OS / KG) Ouroboros runs.

Follows the common ``calc_metrics.py`` four-stage shape (load_preds / extract /
load_gt / evaluate) but is self-contained and routes by item_id prefix:

    knowledge_graph:*   set-based EM (outcome) + F1   -- PURE OFFLINE
    db_bench:*  (direct) tuple-text comparison        -- PURE OFFLINE
    db_bench:*  (md5)    replay CREATE+INSERT+agent-SQL in a user-space
                         MariaDB, compare md5(group_concat(...))  -- needs mariadb
    os_interaction:*     replay init + agent bash + evaluation script in a
                         rootless userns+chroot rootfs, check exit code -- needs sandbox

The authoritative judging logic is copied from the upstream tasks:
  - KG : dataset/LifelongAgentBench/.../knowledge_graph/task.py:504-524
  - DB : dataset/LifelongAgentBench/.../db_bench/task.py  (DirectTypeAnswerValidator)
  - OS : dataset/LifelongAgentBench/.../os_interaction/task.py:241-262

Predictions come from results/lifelong/trajectories[_test]/<item_id>.json
(top-level ``final_answer``, which carries a fenced sql/bash/answer block).
GT is read straight from the parquet subsets under
dataset/LifelongAgentBench_data/<subset>/train-00000-of-00001.parquet
(nested struct columns are Python-repr strings -> ast.literal_eval).

This scorer lives in the lifelong PATCH, not under ``results/``: every judging
rule below is LifelongAgentBench-specific (upstream validators, per-subset fence
languages, the MariaDB md5 replay), and the layering rule is that dataset-specific
code stays in its patch. ``results/lifelong/`` holds only run OUTPUT.

Usage (from the framework root):
  python3 patch/lifelong_patch/calc_metrics_lab.py
  python3 patch/lifelong_patch/calc_metrics_lab.py --subset knowledge_graph
  python3 patch/lifelong_patch/calc_metrics_lab.py --traj results/lifelong/trajectories_h2
"""
import argparse
import ast
import glob
import json
import math
import os
import re
import time
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
# <root>/ouroboros-framework/patch/lifelong_patch/ -> <root>
_FRAMEWORK_ROOT = os.path.normpath(os.path.join(_HERE, "..", ".."))
_DATA_ROOT = os.path.normpath(os.path.join(_FRAMEWORK_ROOT, ".."))
_PARQUET_ROOT = os.path.join(_DATA_ROOT, "dataset", "LifelongAgentBench_data")
_PARQUET_NAME = "train-00000-of-00001.parquet"
_SUBSETS = ("db_bench", "os_interaction", "knowledge_graph")
# Run output stays under results/, which is where --traj defaults point.
_RESULTS_DIR = os.path.join(_FRAMEWORK_ROOT, "results", "lifelong")

def _parse_struct(val):
    """Parse a parquet cell that may be a Python-repr string into dict/list.

    Nested fields (answer_info, table_info, ...) are stored as Python-repr
    STRINGS. ast.literal_eval handles that safely (no code execution).
    """
    if isinstance(val, (dict, list)) or val is None:
        return val
    if isinstance(val, str):
        try:
            return ast.literal_eval(val)
        except (ValueError, SyntaxError):
            return val
    return val


# ── GT loading (parquet, keyed by "<subset>:<sample_index>") ────────────────
def load_gt(subsets, data_root=None):
    """Return {item_id: {subset, row}} for the requested subsets."""
    import pyarrow.parquet as pq

    gt = {}
    for subset in subsets:
        pq_path = os.path.join(data_root or _PARQUET_ROOT, subset, _PARQUET_NAME)
        if not os.path.exists(pq_path):
            print(f"  [warn] parquet missing for '{subset}': {pq_path}")
            continue
        for row in pq.read_table(pq_path).to_pylist():
            iid = f"{subset}:{row.get('sample_index')}"
            gt[iid] = {"subset": subset, "row": row}
    return gt
def _extract_fence(text, lang):
    """Return the LAST ```<lang> ... ``` block body, or None.

    Agents sometimes emit several fenced blocks (scratch + final); the task's
    FINAL artifact is conventionally the last one. Falls back to a bare ```
    fence when no language tag is present.
    """
    if not text:
        return None
    blocks = re.findall(rf"```{lang}\s*\n(.*?)```", text, re.DOTALL)
    if not blocks:
        # bare fence fallback (no language marker)
        blocks = re.findall(r"```\s*\n(.*?)```", text, re.DOTALL)
    return blocks[-1].strip() if blocks else None


def _group_files(traj_dir):
    """{item_id: {attempt_num: path}} (0 = final .json). Mirrors calc_metrics."""
    groups = defaultdict(dict)
    for fp in glob.glob(os.path.join(traj_dir, "*.json")):
        m = re.match(r"(.+?)(?:\.attempt(\d+))?\.json$", os.path.basename(fp))
        if not m:
            continue
        att = int(m.group(2)) if m.group(2) else 0
        groups[m.group(1)][att] = fp
    return groups


def load_preds(traj_dir):
    """Return {item_id: {final_answer, outcome, src}} from final (.json) files."""
    preds = {}
    for iid, files in _group_files(traj_dir).items():
        fp = files.get(0) or (files[sorted(k for k in files if k > 0)[0]] if any(k > 0 for k in files) else None)
        if not fp:
            continue
        try:
            d = json.load(open(fp, encoding="utf-8"))
        except Exception as e:  # noqa
            print(f"  [warn] parse failed {os.path.basename(fp)}: {e}")
            continue
        preds[iid] = {
            "final_answer": d.get("final_answer", "") or "",
            "outcome": d.get("outcome"),
            "src": os.path.basename(fp),
        }
    return preds


# ── KG: set-based EM + F1 (task.py:504-524, zero-dependency) ────────────────
def _kg_answer_set(final_answer):
    """Agent answer entity set from the ```answer fence (one id per line)."""
    body = _extract_fence(final_answer, "answer")
    if body is None:
        return None
    ents = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if len(ents) == 1 and "," in ents[0]:
        ents = [e.strip() for e in ents[0].split(",") if e.strip()]
    return set(ents)


def score_kg(gt_row, final_answer):
    """Return (exact_match: bool, f1: float, executable: bool)."""
    gt_list = _parse_struct(gt_row.get("answer_list"))
    gt_set = set(gt_list) if isinstance(gt_list, list) else set()
    agent_set = _kg_answer_set(final_answer)
    if agent_set is None:
        return False, 0.0, False
    tp = len(gt_set & agent_set)
    fp = len(agent_set - gt_set)
    fn = len(gt_set - agent_set)
    if not gt_set and not agent_set:
        # Both empty: the agent correctly reported "no entities". tp is 0 here
        # for the same reason it is 0 when everything is wrong, so without this
        # branch a perfect answer scored EM=True alongside F1=0.0.
        f1 = 1.0
    elif tp == 0:
        f1 = 0.0
    else:
        p = tp / (tp + fp)
        r = tp / (tp + fn)
        f1 = 2 * p * r / (p + r)
    return (gt_set == agent_set), f1, True
# ── DB-direct: DirectTypeAnswerValidator (ported from db_bench/task.py) ──────
def _decimal_scale(value, max_scale=8):
    """Smallest k <= max_scale for which ``value`` is exactly a k-decimal number.

    Returns None when no such k exists (an unrounded double). Works on the VALUE,
    not its text: MySQL's 4-decimal 4.6667 is stored as a double and reprs as
    ``4.6667000000000005``, so counting characters after the '.' would say 16.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    for k in range(max_scale + 1):
        if math.isclose(v, round(v, k), rel_tol=1e-12, abs_tol=1e-12):
            return k
    return None


def _is_two_float_equal(f1, f2, gt_repr=None):
    """Float comparison tolerant of the GT's own rounding.

    Upstream compares with rel_tol=1e-06, correct when both sides come from the
    same engine. Ours do not: the ground truth was produced by MySQL, whose ``AVG``
    returns a DECIMAL rounded to 4 decimal places (3.6667), while we replay the
    agent's SQL in sqlite, whose ``AVG`` is a double (3.6666666666666665). The two
    agree on every digit the GT actually carries, yet the strict tolerance called
    15 correct answers wrong -- a scorer artifact reported as agent error.

    Relaxation is deliberately narrow. It applies ONLY when the GT value is a
    rounded decimal with 3..6 places, i.e. it bears the fingerprint of MySQL's
    DECIMAL scale. Coarser GTs are left strict: for 3.0 (scale 0) an agent value of
    3.4 must still fail, which a blanket "round both sides" rule would wave
    through. And the agent's value is never rounded to rescue a genuinely
    different number -- both sides are rounded to the GT's own scale and must then
    be equal.
    """
    if math.isclose(f1, f2, rel_tol=1e-06, abs_tol=1e-06):
        return True
    if gt_repr is None:
        return False
    scale = _decimal_scale(gt_repr)
    if scale is None or not (3 <= scale <= 6):
        return False
    return round(float(f1), scale) == round(float(gt_repr), scale)


def _get_tuple_position_list(answer):
    """List of (start,end) paren positions, or None if parsing fails."""
    positions = []
    start = end = None
    disable_flag = False
    disable_word = "Decimal"
    for index, char in enumerate(answer):
        if char == "(":
            if disable_word == answer[index - len(disable_word):index]:
                if disable_flag:
                    return None
                disable_flag = True
                continue
            start = index
        elif char == ")":
            if disable_flag:
                disable_flag = False
                continue
            end = index
            if start is None:
                return None
            positions.append((start, end))
            start = end = None
    if start is not None or end is not None:
        return None
    return positions


def _validate_single_tuple_str(agent_tuple_str, gt_tuple):
    raw = re.split(r"\s*,\s*", agent_tuple_str)
    elems = [e.strip() for e in raw if e.strip() != ""]
    if len(elems) != len(gt_tuple):
        return False
    for ae, ge in zip(elems, gt_tuple):
        if isinstance(ge, (int, float)):
            if not _validate_num_element(ae, ge):
                return False
        elif isinstance(ge, str):
            if not _validate_str_element(ae, ge):
                return False
        else:
            return False
    return True


_NUM_WRAPPER_CHARS = "'\"` \t\r\n"


def _validate_num_element(ae, ge):
    """Compare one agent element against a numeric ground-truth element.

    The wrapper strip handles the quoted forms an agent legitimately emits
    (``'-55'``, ``"-55"``, `` `-55` ``) as well as surrounding whitespace. It
    matters: mis-stripping a wrapper scores a correct answer wrong, which charges a
    scorer artifact to the agent.
    """
    if not isinstance(ae, str):
        return False
    ae = re.sub(r'^Decimal\((["\']?)(.*?)(["\']?)\)$', r"\2", ae)
    ae = ae.strip(_NUM_WRAPPER_CHARS)
    try:
        val = float(ae)
    except Exception:  # noqa
        return False
    # Pass the GT's ORIGINAL literal so its decimal precision is known (MySQL
    # DECIMAL vs sqlite double -- see _is_two_float_equal).
    return _is_two_float_equal(val, ge, gt_repr=ge)


def _validate_str_element(ae, ge):
    if 0 < len(ae) - len(ge) <= 2:
        head = tail = False
        for ch in ["'", '"']:
            if ae.startswith(ch) and not ge.startswith(ch) and not head:
                ae = ae[1:]
                head = True
            if ae.endswith(ch) and not ge.endswith(ch) and not tail:
                ae = ae[:-1]
                tail = True
    return ae == ge


def _db_direct_validate(agent_answer, ground_truth):
    """Port of DirectTypeAnswerValidator.validate. ground_truth: list[tuple]."""
    positions = _get_tuple_position_list(agent_answer)
    if positions is None:
        return False
    if len(positions) == 0:
        if len(ground_truth) == 0:
            return True
        if len(ground_truth) != 1:
            return False
        return _validate_single_tuple_str(agent_answer, ground_truth[0])
    if len(positions) != len(ground_truth):
        return False
    for (s, e), gt_tuple in zip(positions, ground_truth):
        if not _validate_single_tuple_str(agent_answer[s + 1:e], gt_tuple):
            return False
    return True


def _build_sqlite(table_info):
    """In-memory sqlite table from table_info (name/columns/row_list)."""
    import sqlite3

    conn = sqlite3.connect(":memory:")
    name = table_info["name"]
    cols = table_info["column_info_list"]
    col_defs = ", ".join(f'"{c["name"]}" {c["type"]}' for c in cols)
    conn.execute(f'CREATE TABLE "{name}" ({col_defs})')
    ph = ", ".join("?" for _ in cols)
    for row in table_info.get("row_list", []):
        conn.execute(f'INSERT INTO "{name}" VALUES ({ph})', list(row))
    conn.commit()
    return conn


def _row_sort_key(row):
    """Canonical order-insensitive sort key for a result row.

    Renders every element to a string so mixed int/float/str/None tuples are
    orderable without TypeErrors (e.g. 1050000 vs 1050000.0 both -> their str).
    Used only to canonicalize row ORDER before an unordered comparison.
    """
    return tuple(("" if e is None else str(e)) for e in row)


def _order_by_key_indexes(gt_sql):
    """Column POSITIONS the GT's ORDER BY sorts on, or None if undeterminable.

    Resolves each ORDER BY term against the SELECT list, matching either the output
    alias (``AVG(rating) AS avg_rating`` -> ``avg_rating``) or the bare column name,
    ignoring any table qualifier (``e.status`` -> ``status``). Returns None when any
    term cannot be resolved, so an unparsed clause degrades to the strict
    positional comparison instead of silently relaxing it.
    """
    if not gt_sql:
        return None
    text = " ".join(gt_sql.split())
    mo = re.search(r"\bselect\b(.*?)\bfrom\b", text, re.IGNORECASE | re.DOTALL)
    mob = re.search(r"\border\s+by\b(.*?)(?:\blimit\b|;|$)", text, re.IGNORECASE | re.DOTALL)
    if not mo or not mob:
        return None

    def _split_top_level(body):
        """Split on commas that are not inside parentheses (AVG(a, b) is one item)."""
        parts, depth, cur = [], 0, ""
        for ch in body:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            if ch == "," and depth == 0:
                parts.append(cur)
                cur = ""
            else:
                cur += ch
        if cur.strip():
            parts.append(cur)
        return [p.strip() for p in parts if p.strip()]

    names: list[tuple[str, str]] = []  # (alias, bare column) per SELECT position
    for item in _split_top_level(mo.group(1)):
        alias = ""
        am = re.search(r"\bas\s+([`\"\[]?)([\w]+)\1\s*$", item, re.IGNORECASE)
        if am:
            alias = am.group(2).lower()
            item = item[:am.start()].strip()
        bare = item.split(".")[-1].strip(" `\"[]").lower() if re.fullmatch(
            r"[\w`\"\[\].]+", item.strip()) else ""
        names.append((alias, bare))

    indexes = []
    for term in _split_top_level(mob.group(1)):
        token = re.sub(r"\s+(asc|desc)\s*$", "", term, flags=re.IGNORECASE).strip()
        key = token.split(".")[-1].strip(" `\"[]").lower()
        if token.isdigit():  # ORDER BY 2 -> 1-based SELECT position
            pos = int(token) - 1
            if not (0 <= pos < len(names)):
                return None
            indexes.append(pos)
            continue
        for i, (alias, bare) in enumerate(names):
            if key and (key == alias or key == bare):
                indexes.append(i)
                break
        else:
            return None
    return indexes or None


def _gt_rows_have_ordering_ties(gt_tuples, gt_sql):
    """True if adjacent GT rows are TIED on the ORDER BY keys.

    When two neighbours carry identical sort keys, nothing in the query decides
    which comes first: SQL leaves the order of tied rows unspecified. The GT simply
    recorded whichever arrangement MySQL's scan produced, and sqlite legitimately
    produces another, so a content-correct answer must not be failed for it.

    Compares ONLY the resolved ORDER BY key columns (that is where a tie can occur)
    and only ADJACENT pairs, so a tie excuses a local swap rather than blessing an
    arbitrary permutation. If the clause cannot be resolved, returns False and the
    strict positional comparison stands.
    """
    key_idx = _order_by_key_indexes(gt_sql)
    if not key_idx:
        return False
    for prev, cur in zip(gt_tuples, gt_tuples[1:]):
        if max(key_idx) >= min(len(prev), len(cur)):
            continue
        if all(str(prev[i]) == str(cur[i]) for i in key_idx):
            return True
    return False


def score_db_direct(gt_row, final_answer, timeout_sec=None):
    """DB SELECT (direct): execute agent SQL offline in sqlite, compare tuples.

    Returns (correct: bool|None, executable: bool). With no timeout, correct=None
    means the GT is order-ambiguous (step 3 below). With a timeout, (None, False)
    means SQLite interrupted the query, so no score was produced. Result rows are
    rendered as a Python list-repr string (same shape the upstream MySQL
    container returns) and validated with the ported DirectTypeAnswerValidator,
    preserving its float/quote tolerance.

    Order handling (fidelity fix): the upstream validator compares rows BY
    POSITION. That is correct only when the query pins an order (ORDER BY);
    otherwise SQL row order is undefined and differs between engines (the GT was
    produced on MySQL, we replay on sqlite), so a content-correct answer whose
    GROUP BY happens to emit a different row order is wrongly failed. We
    therefore: (1) always try the strict positional match first (unchanged for
    ORDER BY queries and for already-aligned results); (2) ONLY when the GROUND
    TRUTH sql has no ORDER BY, retry after canonically sorting BOTH sides, so an
    unordered result set is compared as a set. When the GT sql *does* have
    ORDER BY, row order is part of the answer and we never relax it.
    """
    ai = _parse_struct(gt_row.get("answer_info")) or {}
    direct = ai.get("direct")
    gt_tuples = [tuple(x) for x in direct] if isinstance(direct, list) else []
    sql = _extract_fence(final_answer, "sql")
    if sql is None:
        return False, False
    # keep only the first statement (agents sometimes add trailing commentary)
    sql_stmt = sql.strip().rstrip(";").split(";")[0]
    table_info = _parse_struct(gt_row.get("table_info")) or {}
    conn = None
    timed_out = False
    try:
        conn = _build_sqlite(table_info)
        if timeout_sec is not None:
            deadline = time.monotonic() + max(0.0, float(timeout_sec))

            def _query_expired():
                nonlocal timed_out
                timed_out = time.monotonic() >= deadline
                return int(timed_out)

            conn.set_progress_handler(_query_expired, 1000)
        cur = conn.execute(sql_stmt)
        result_rows = [tuple(r) for r in cur.fetchall()]
    except Exception:  # noqa - malformed / non-sqlite SQL -> not executable
        if timed_out:
            return None, False
        return False, False
    finally:
        if conn is not None:
            conn.close()
    # 1) Strict positional match (upstream behaviour, unchanged).
    if _db_direct_validate(str(result_rows), gt_tuples):
        return True, True
    # 2) Order-insensitive retry when row ORDER is not part of the answer:
    #    either the GT query pins no order at all, or it does but its sort keys
    #    TIE -- and the relative order of tied rows is undefined in SQL, so MySQL's
    #    incidental arrangement is not a requirement the agent can be held to.
    gt_sql = (ai.get("sql") or "")
    gt_sql_l = gt_sql.lower()
    has_order_by = "order by" in gt_sql_l
    if not has_order_by or _gt_rows_have_ordering_ties(gt_tuples, gt_sql):
        sorted_agent = sorted(result_rows, key=_row_sort_key)
        sorted_gt = sorted(gt_tuples, key=_row_sort_key)
        if _db_direct_validate(str(sorted_agent), sorted_gt):
            return True, True
    # 3) UNSCORABLE: the GT query truncates (LIMIT/OFFSET) WITHOUT an ORDER BY, so
    # WHICH rows land in the answer is undefined -- SQL guarantees no row order
    # absent ORDER BY. The GT captured MySQL's incidental order; sqlite's differs,
    # so even a semantically identical query returns a different (equally valid)
    # subset. Six db_bench items are like this. Marking them wrong reports a
    # dataset defect as agent error; marking them right would be unearned. They
    # are excluded from the denominator instead.
    if ("limit" in gt_sql_l or "offset" in gt_sql_l) and not has_order_by:
        return None, True
    return False, True
# ── OS: replay init + agent bash + evaluation in a rootless rootfs ──────────
# Skills that the rootless sandbox cannot reproduce faithfully, and which therefore
# must not be scored. Currently EMPTY: ownership/user-management tasks (chgrp,
# chown, usermod) would be unscorable under a single-UID namespace, but
# rootless.py's fakeroot emulation shares one ownership state file across the init /
# agent / eval phases, so the eval's `stat %U/%G` checks observe the intended
# owner:group.
#
# Kept as an (empty) seam rather than deleted: if a future host loses fakeroot, or
# a new skill turns out to be unemulatable, adding it back here is the documented
# escape hatch. Anything listed here is EXCLUDED from the accuracy denominator, so
# add to it only with evidence -- an over-broad entry hides real failures.
_USERNS_UNFAITHFUL_SKILLS = frozenset()

# A SECOND, independent skip dimension: tasks whose EVALUATION SCRIPT asks about
# live process state. /proc cannot be mounted in this rootless sandbox (the host's
# own /proc is masked, so the kernel returns EPERM -- see rootless.py),
# and the sandbox now uses a pid namespace per run() call, so no process survives
# from the agent phase into the eval phase anyway. Either way `pgrep`/`pidof`/`ps`
# find nothing and the eval exits non-zero for EVERY answer, correct or not.
# Verified on os_interaction:2, whose eval is
#   pgrep -f 'monitor.sh' >/dev/null && [ -s /home/monitor/system.log ]
# by feeding it a deliberately correct answer three times: the daemon provably ran
# and the log provably grew, yet pgrep saw nothing and the eval still exited 1.
#
# Why the script and not skill_list: os_interaction:2's skills are
# chmod/chown/echo/groupadd/mkdir/sleep/useradd -- not one process-related word.
# The dependency only exists in the eval script, so that is what we inspect.
#
# Matched as a COMMAND, never as a substring. `ps` especially shows up inside
# ordinary English: os_interaction:103's eval contains "Account expires", yet that
# task only checks groups and file modes, so a naive `"ps " in script` would drop
# a perfectly scorable item. So we tokenize instead: cut the script at shell
# separators and keywords, then look only at the first WORD of each resulting
# command position. "expires" is an argument to grep, never a command, so it can
# never match.
_PROCESS_STATE_COMMANDS = frozenset(
    ("pgrep", "pidof", "pkill", "killall", "ps", "pstree", "pwdx")
)
# Wrappers that precede the real command without being the command.
_CMD_WRAPPERS = frozenset(("sudo", "nohup", "exec", "time", "env", "command",
                           "builtin", "!", "\\"))
# Anything that ends one command and starts another.
_CMD_SEPARATORS = re.compile(
    r"(?:\|\||&&|[;|&\n`()<>{}]|\$\(|\b(?:if|then|else|elif|fi|do|done|while|"
    r"until|case|esac|not)\b)"
)


def _process_state_dependency(eval_script):
    """Return the process-state command an eval script depends on, or ''.

    See _PROCESS_STATE_COMMANDS for why this inspects command positions rather
    than doing a substring test.
    """
    if not eval_script:
        return ""
    for segment in _CMD_SEPARATORS.split(eval_script):
        words = segment.split()
        while words and (words[0] in _CMD_WRAPPERS or "=" in words[0]):
            words.pop(0)
        if words and words[0] in _PROCESS_STATE_COMMANDS:
            return words[0]
    return ""


def score_os(gt_row, final_answer, sandbox, rootfs):
    """Return (correct: bool|None, executable: bool, note: str).

    correct=None means SKIPPED. Mirrors task.py:241-262: run init script, then
    the agent's bash, then the evaluation script; the sample is correct iff the
    evaluation command exits 0. All three share one workspace so filesystem
    effects carry over (upstream container semantics).

    SKIP cases (correct=None, not counted in the accuracy denominator):
      - the sandbox is unavailable, OR
      - the task's declared skills include ownership/user-management ops that
        the userns+chroot sandbox cannot faithfully emulate on this host (see
        _USERNS_UNFAITHFUL_SKILLS), OR
      - the evaluation script inspects live process state, which no answer can
        satisfy here (see _PROCESS_STATE_COMMANDS).
    Such tasks would fail even for a perfect answer, so scoring them would
    understate accuracy dishonestly.
    """
    init = _parse_struct(gt_row.get("initialization_command_item")) or {}
    eval_info = _parse_struct(gt_row.get("evaluation_info")) or {}
    eval_item = eval_info.get("evaluation_command_item", {}) or {}
    init_script = init.get("script", "") or ""
    eval_script = eval_item.get("script", "") or ""
    agent_bash = _extract_fence(final_answer, "bash")
    if agent_bash is None:
        return False, False, "no-bash-fence"
    if sandbox is None or rootfs is None:
        return None, True, "sandbox-unavailable"
    # Ownership/user-mgmt tasks are unscorable under the single-UID userns -> SKIP.
    skills = _parse_struct(gt_row.get("skill_list")) or []
    unfaithful = sorted(set(s for s in skills if s in _USERNS_UNFAITHFUL_SKILLS)) if isinstance(skills, list) else []
    if unfaithful:
        return None, True, f"userns-unfaithful(skills={','.join(unfaithful)})"
    # Evals that ask "is this process running?" cannot pass here -> SKIP.
    proc_cmd = _process_state_dependency(eval_script)
    if proc_cmd:
        return None, True, (
            f"eval-needs-process-state('{proc_cmd}'; /proc unmountable + "
            f"per-run pid namespace -> unscorable for any answer)"
        )

    with sandbox.Workspace(rootfs) as ws:
        if init_script:
            ri = ws.run(init_script, timeout=120)
            if ri.timed_out:
                return None, True, "init-timeout"
            if ri.exit_code != 0:
                # init failure is an environment issue, not the agent's fault
                return None, True, f"init-failed(exit={ri.exit_code})"
        ws.run(agent_bash, timeout=180)
        re_ = ws.run(eval_script, timeout=120)
        if re_.timed_out:
            return None, True, "eval-timeout"
        return (re_.exit_code == 0), True, f"eval-exit={re_.exit_code}"
# ── DB-md5: replay CREATE+INSERT+agent-SQL in a user-space MariaDB ──────────
# INSERT/UPDATE/DELETE tasks are graded by a table fingerprint:
#   md5(group_concat(substring(MD5(CONCAT_WS(',',<cols>)),1,5) order by rowhash))
# whose MySQL-specific value stringification we do NOT try to reproduce in
# sqlite (would be unfaithful). Instead we replay against a real, user-space
# MariaDB/MySQL server if one is discoverable; otherwise we SKIP and count.
def _build_init_sql(table_info, database_name):
    """Port of DBBench._build_init_sql: CREATE DATABASE/TABLE + INSERT rows."""
    cols = table_info["column_info_list"]
    col_str = ",".join(f"`{c['name']}` {c['type']}" for c in cols)
    col_names = ",".join(f"`{c['name']}`" for c in cols)
    rows = table_info.get("row_list", [])
    items = []
    for row in rows:
        vals = []
        for v in row:
            if isinstance(v, str):
                # MariaDB/MySQL treat `\` as an escape character by default, so
                # doubling the quote alone is not enough: a trailing backslash
                # would escape the closing quote and shift every following
                # statement. Backslash FIRST, then the quote, or the doubled
                # quote's own backslash would be escaped twice.
                v = v.replace("\\", "\\\\").replace("'", "''")
                vals.append(f"'{v}'")
            elif v is None:
                vals.append("NULL")
            else:
                vals.append(f"'{v}'")
        items.append("(" + ",".join(vals) + ")")
    tname = table_info["name"]
    sql = (
        f"CREATE DATABASE IF NOT EXISTS `{database_name}`;\n"
        f"USE `{database_name}`;\n"
        f"CREATE TABLE IF NOT EXISTS `{tname}` ({col_str});\n"
    )
    if items:
        sql += f"INSERT INTO `{tname}` ({col_names}) VALUES {','.join(items)};\n"
    sql += "COMMIT;\n"
    return sql


def _md5_query(table_info, database_name):
    cols = table_info["column_info_list"]
    col_names = ",".join(f"`{c['name']}`" for c in cols)
    tname = table_info["name"]
    return (
        f"USE `{database_name}`; "
        f"select md5(group_concat(rowhash order by rowhash)) as hash from( "
        f"SELECT substring(MD5(CONCAT_WS(',', {col_names})), 1, 5) AS rowhash "
        f"FROM `{tname}`) as sub;"
    )


_MARIA_ROOTFS_CACHE = "/tmp/sea/sandbox/rootfs/ubuntu_maria"


def ensure_maria_rootfs(sandbox):
    """Return a rootfs path with mariadb-server installed, or None.

    Installs mariadb-server ONCE into a persistent cached rootfs clone (inside
    the userns+chroot sandbox, where apt works). Subsequent runs reuse it. This keeps
    the DB-md5 replay fully self-contained -- no host MariaDB, no conda/root.
    """
    import shutil as _sh
    from pathlib import Path

    cache = Path(_MARIA_ROOTFS_CACHE)
    with sandbox.file_lock(cache.parent / ".maria-build.lock"):
        if (cache / "usr/sbin/mariadbd").exists() or (cache / "usr/sbin/mysqld").exists():
            return cache
        base = sandbox.ensure_rootfs("ubuntu:24.04")
        if base is None:
            return None
        if cache.exists():
            _sh.rmtree(cache, ignore_errors=True)
        _sh.copytree(base, cache, symlinks=True)
        ws = sandbox.Workspace(cache, clone=False)
        ws.root = cache
        # apt cannot drop to _apt in a single-UID namespace. A partially failed
        # postinst is harmless if the server binary was unpacked: each replay
        # initializes its own throwaway datadir.
        r = ws.run(
            "apt-get update -qq -o APT::Sandbox::User=root >/dev/null 2>&1 && "
            "apt-get install -y -qq -o APT::Sandbox::User=root mariadb-server "
            ">/dev/null 2>&1; test -e /usr/sbin/mariadbd || test -e /usr/sbin/mysqld",
            timeout=900)
        if r.exit_code != 0:
            _sh.rmtree(cache, ignore_errors=True)
            return None
        return cache


# Inside-sandbox replay script: boot a throwaway mariadb on a unix socket,
# load init SQL + agent SQL, print the md5 fingerprint prefixed with a
# sentinel we can grep out of the noisy server log.
_MARIA_REPLAY = r"""
set -e
DATADIR=/tmp/mdb_data
SOCK=/tmp/mdb.sock
rm -rf "$DATADIR"; mkdir -p "$DATADIR"
(mariadb-install-db --datadir="$DATADIR" --auth-root-authentication-method=normal \
  >/dev/null 2>&1) || (mysql_install_db --datadir="$DATADIR" >/dev/null 2>&1)
/usr/sbin/mariadbd --datadir="$DATADIR" --socket="$SOCK" --user=root \
  --pid-file=/tmp/mdb.pid --skip-networking --skip-grant-tables >/dev/null 2>&1 &
MPID=$!
for i in $(seq 1 60); do
  mariadb --socket="$SOCK" -u root -e "SELECT 1" >/dev/null 2>&1 && break
  sleep 0.5
done
CLIENT="mariadb --socket=$SOCK -u root -N -B"
$CLIENT < /tmp/init.sql >/dev/null 2>&1 || true
$CLIENT < /tmp/agent.sql >/dev/null 2>&1 || true
echo -n "SEA_MD5:"; $CLIENT < /tmp/md5.sql 2>/dev/null | head -1
kill $MPID 2>/dev/null || true
"""


def score_db_md5(gt_row, final_answer, maria_rootfs, sandbox):
    """Return (correct: bool|None, executable, note). None = SKIPPED.

    Replays CREATE+INSERT+agent-SQL and computes the same
    md5(group_concat(...)) table fingerprint the upstream MySQL container uses,
    all inside a rootless sandbox rootfs with mariadb-server.
    """
    ai = _parse_struct(gt_row.get("answer_info")) or {}
    gt_md5 = ai.get("md5")
    ti = _parse_struct(gt_row.get("table_info")) or {}
    agent_sql = _extract_fence(final_answer, "sql")
    if agent_sql is None:
        return False, False, "no-sql-fence"
    if maria_rootfs is None or sandbox is None:
        return None, True, "mariadb-unavailable"
    db = ti["name"]
    with sandbox.Workspace(maria_rootfs) as ws:
        ws.put_file("/tmp/init.sql", _build_init_sql(ti, db))
        ws.put_file("/tmp/agent.sql",
                    f"USE `{db}`;\n{agent_sql.strip().rstrip(';')};\n")
        ws.put_file("/tmp/md5.sql", _md5_query(ti, db))
        r = ws.run(_MARIA_REPLAY, timeout=180)
    got = ""
    for line in r.output.splitlines():
        if line.startswith("SEA_MD5:"):
            got = line[len("SEA_MD5:"):].strip()
            break
    if not got:
        return None, True, "replay-no-output"
    return (got == gt_md5), True, f"md5={got[:8]}"


def _load_sandbox():
    """Load this patch's sandbox module, which sits beside run_bash.

    The agent practises in this exact sandbox and is graded in it; resolving the
    same module (rather than a copy) is what keeps the two from drifting. It adds
    ``ensure_os_rootfs`` (this benchmark's image) on top of the framework's
    rootless machinery in :mod:`ouroboros.core.rootless`, and re-exports the rest.
    """
    import importlib.util
    path = os.path.join(_HERE, "base_SOP", "tools", "_sandbox.py")
    spec = importlib.util.spec_from_file_location("_ouro_sandbox_impl", path)
    _sb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_sb)
    return _sb


# ── Evaluate: join preds with GT, dispatch by subset, tally ─────────────────
def evaluate(preds, gt):
    sandbox = os_rootfs = maria_rootfs = None
    need_os = any(
        gt.get(i, {}).get("subset") == "os_interaction" for i in preds)
    need_md5 = any(
        gt.get(i, {}).get("subset") == "db_bench"
        and (_parse_struct(gt[i]["row"].get("answer_info")) or {}).get("md5")
        for i in preds)

    if need_os or need_md5:
        sb = _load_sandbox()
        if sb.sandbox_available():
            sandbox = sb
            if need_os:
                # Use the lifelong-OS rootfs (ubuntu + upstream apt packages +
                # adduser) so the verifier's replay environment MATCHES both the
                # env the ground truth was generated in AND the env the agent's
                # run_bash tool practiced in. Falls back to the bare base image
                # if provisioning is unavailable. See _sandbox.ensure_os_rootfs.
                os_rootfs = (
                    sb.ensure_os_rootfs()
                    if hasattr(sb, "ensure_os_rootfs")
                    else None
                ) or sb.ensure_rootfs("ubuntu:24.04")
            if need_md5:
                maria_rootfs = ensure_maria_rootfs(sb)
                if maria_rootfs is None:
                    print("  [warn] mariadb rootfs unavailable -> DB-md5 SKIP")
        else:
            print("  [warn] userns+chroot sandbox unavailable -> OS/DB-md5 SKIP")

    tally = defaultdict(lambda: {"n": 0, "correct": 0, "skipped": 0,
                                 "f1_sum": 0.0, "exec": 0})
    rows = []
    missing = []
    for iid, p in preds.items():
        g = gt.get(iid)
        if g is None:
            missing.append(iid)
            continue
        subset = g["subset"]
        row = g["row"]
        fa = p["final_answer"]
        t = tally[subset]
        if subset == "knowledge_graph":
            em, f1, ex = score_kg(row, fa)
            t["n"] += 1
            t["correct"] += int(em)
            t["f1_sum"] += f1
            t["exec"] += int(ex)
            rows.append((iid, subset, em, f"f1={f1:.3f}"))
        elif subset == "db_bench":
            ai = _parse_struct(row.get("answer_info")) or {}
            if ai.get("md5") is not None:
                c, ex, note = score_db_md5(row, fa, maria_rootfs, sandbox)
            else:
                c, ex = score_db_direct(row, fa)
                note = "direct" if c is not None else "gt-unordered-limit(unscorable)"
            _apply(t, c, ex)
            rows.append((iid, subset, c, note))
        elif subset == "os_interaction":
            c, ex, note = score_os(row, fa, sandbox, os_rootfs)
            _apply(t, c, ex)
            rows.append((iid, subset, c, note))

    _report(tally, rows, missing)


def _apply(t, correct, executable):
    t["n"] += 1
    t["exec"] += int(bool(executable))
    if correct is None:
        t["skipped"] += 1
    else:
        t["correct"] += int(correct)


def _report(tally, rows, missing):
    print(f"\n{'=' * 72}")
    print(f"  {'subset':<18}{'N':>5}{'scored':>8}{'correct':>9}"
          f"{'acc':>8}{'skip':>6}{'avgF1':>8}")
    print(f"  {'-' * 62}")
    for subset in ("knowledge_graph", "db_bench", "os_interaction"):
        t = tally.get(subset)
        if not t or t["n"] == 0:
            continue
        scored = t["n"] - t["skipped"]
        acc = (t["correct"] / scored) if scored else 0.0
        avgf1 = (t["f1_sum"] / t["n"]) if subset == "knowledge_graph" else 0.0
        f1s = f"{avgf1:.3f}" if subset == "knowledge_graph" else "-"
        print(f"  {subset:<18}{t['n']:>5}{scored:>8}{t['correct']:>9}"
              f"{acc:>7.1%}{t['skipped']:>6}{f1s:>8}")
    print(f"{'=' * 72}")
    print("\n  per-item:")
    for iid, subset, correct, note in sorted(rows):
        mark = "SKIP" if correct is None else ("PASS" if correct else "fail")
        print(f"    [{mark}] {iid:<24} {note}")
    # Skipped items are excluded from the accuracy denominator, so list them
    # again with their reason: an accuracy number is only readable next to what
    # it left out.
    skipped = [(iid, note) for iid, _s, correct, note in sorted(rows)
               if correct is None]
    if skipped:
        print(f"\n  skipped ({len(skipped)}, excluded from the accuracy "
              f"denominator — the environment cannot score them, so counting "
              f"them would report an env limit as agent error):")
        for iid, note in skipped:
            print(f"    [SKIP] {iid:<24} {note}")
    if missing:
        print(f"\n  [warn] {len(missing)} preds not found in GT: {missing[:10]}")


def _resolve_traj_dir(arg_traj):
    # run_eval's default output, used directly. The previous "prefer
    # trajectories_test/ if it has JSONs" fallback silently graded a NEW full run
    # against an OLD directory's trajectories — the numbers looked normal but were
    # not this run's. Historical dirs are still gradeable via an explicit --traj.
    if arg_traj:
        return arg_traj
    return os.path.join(_RESULTS_DIR, "trajectories")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traj", default=None,
                    help="trajectories dir (default: trajectories/; pass a "
                         "historical dir explicitly to grade it)")
    ap.add_argument("--subset", choices=_SUBSETS, default=None,
                    help="restrict to one subset (default: all present)")
    args = ap.parse_args()

    traj_dir = _resolve_traj_dir(args.traj)
    subsets = (args.subset,) if args.subset else _SUBSETS

    print("=" * 72)
    print(f"  Pred: {traj_dir}")
    print(f"  GT  : {_PARQUET_ROOT}")
    print(f"  subsets: {list(subsets)}")
    print("=" * 72)

    gt = load_gt(subsets)
    preds = load_preds(traj_dir)
    preds = {i: p for i, p in preds.items()
             if i in gt or i.split(":")[0] in subsets}
    if not preds:
        print("\n  no matching predictions found.")
        return
    evaluate(preds, gt)


if __name__ == "__main__":
    main()

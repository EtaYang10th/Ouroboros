"""Fidelity tests for the offline LifelongAgentBench scorer.

The scorer replays the agent's SQL in sqlite while the ground truth came from
MySQL. Three differences between the engines used to be charged to the agent as
errors, and one class of ground truth is not answerable at all. These tests pin
the corrections AND, just as importantly, pin the limits of those corrections: a
scorer that is too lenient hides real failures, which is worse than the artifact
it replaces.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_LAB = (Path(__file__).resolve().parents[3]
        / "patch" / "lifelong_patch" / "calc_metrics_lab.py")


def _load():
    spec = importlib.util.spec_from_file_location("calc_metrics_lab", _LAB)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m = _load()


# ── MySQL DECIMAL vs sqlite double ───────────────────────────────────────────
def test_mysql_rounded_decimal_matches_sqlite_double():
    """3.6667 (MySQL AVG) == 3.6666666666666665 (sqlite AVG)."""
    assert m._is_two_float_equal(3.6666666666666665, 3.6667, gt_repr=3.6667)
    assert m._is_two_float_equal(4.666666666666667, 4.6667000000000005,
                                 gt_repr=4.6667000000000005)


def test_precision_tolerance_does_not_hide_a_wrong_number():
    """A genuinely different value must still fail at the GT's own scale."""
    assert not m._is_two_float_equal(3.75, 3.6667, gt_repr=3.6667)
    assert not m._is_two_float_equal(3.6767, 3.6667, gt_repr=3.6667)


def test_coarse_gt_stays_strict():
    """Scale 0-2 GTs get no relaxation; 3.4 vs 3.0 must fail."""
    assert not m._is_two_float_equal(3.4, 3.0, gt_repr=3.0)
    assert not m._is_two_float_equal(2.5, 2.0, gt_repr=2.0)
    assert m._is_two_float_equal(3.0, 3.0, gt_repr=3.0)


def test_decimal_scale_reads_the_value_not_its_repr():
    """4.6667000000000005 is a 4-decimal number despite a 16-digit repr."""
    assert m._decimal_scale(4.6667000000000005) == 4
    assert m._decimal_scale(3.6667) == 4
    assert m._decimal_scale(5.0) == 0
    assert m._decimal_scale(1 / 3) is None  # unrounded double


# ── ORDER BY with tied keys ──────────────────────────────────────────────────
def test_order_by_key_indexes_resolves_alias_and_column():
    sql = ("SELECT event_id, AVG(rating) AS avg_rating FROM event_feedback "
           "GROUP BY event_id ORDER BY avg_rating DESC;")
    assert m._order_by_key_indexes(sql) == [1]

    sql2 = ("SELECT student_id, course_id, final_score, term FROM academic_records "
            "ORDER BY final_score DESC, term ASC;")
    assert m._order_by_key_indexes(sql2) == [2, 3]

    # Table-qualified terms and aliases mixed together.
    sql3 = ("SELECT e.status AS equipment_status, e.equipment_name, "
            "SUM(e.maintenance_cost) AS total_cost FROM equipment_maintenance e "
            "GROUP BY e.status ORDER BY equipment_status ASC, total_cost DESC;")
    assert m._order_by_key_indexes(sql3) == [0, 2]


def test_order_by_key_indexes_supports_positional_terms():
    sql = "SELECT a, b FROM t ORDER BY 2 DESC;"
    assert m._order_by_key_indexes(sql) == [1]


def test_order_by_key_indexes_gives_up_rather_than_guessing():
    """Unresolvable clause => None => the strict comparison is kept."""
    assert m._order_by_key_indexes("SELECT a FROM t") is None
    assert m._order_by_key_indexes("SELECT a FROM t ORDER BY unknown_col") is None
    assert m._order_by_key_indexes("") is None


def test_ties_detected_only_on_the_sort_keys():
    sql = ("SELECT employee_id, name, projects_completed FROM employee_performance "
           "ORDER BY projects_completed DESC;")
    tied = [(1, "James", 30), (2, "Emily", 28), (17, "Steven", 28)]
    assert m._gt_rows_have_ordering_ties(tied, sql) is True

    distinct = [(1, "James", 30), (2, "Emily", 28), (17, "Steven", 27)]
    assert m._gt_rows_have_ordering_ties(distinct, sql) is False


def test_ties_ignore_non_key_columns():
    """Differing non-key columns must not be mistaken for a tie."""
    sql = "SELECT a, b FROM t ORDER BY a ASC;"
    rows = [(1, "x"), (2, "y"), (3, "z")]
    assert m._gt_rows_have_ordering_ties(rows, sql) is False


def test_ties_require_adjacency():
    """A repeat far from its twin is not an adjacent swap."""
    sql = "SELECT a, b FROM t ORDER BY a ASC;"
    rows = [(1, "x"), (2, "y"), (3, "z"), (1, "w")]
    assert m._gt_rows_have_ordering_ties(rows, sql) is False


def test_ties_are_not_relaxed_without_a_resolvable_clause():
    rows = [(1, "x"), (1, "y")]
    assert m._gt_rows_have_ordering_ties(rows, "SELECT a, b FROM t") is False


# ── End-to-end scoring behaviour ─────────────────────────────────────────────
def _gt_row(sql, direct, columns, rows):
    return {
        "answer_info": {"sql": sql, "direct": direct},
        "table_info": {
            "name": "t",
            "column_info_list": columns,
            "row_list": rows,
        },
    }


def test_score_db_direct_accepts_tied_order_swap():
    gt = _gt_row(
        "SELECT k, v FROM t ORDER BY v DESC;",
        [["a", 5], ["b", 5], ["c", 1]],
        [{"name": "k", "type": "TEXT"}, {"name": "v", "type": "INTEGER"}],
        [["a", 5], ["b", 5], ["c", 1]],
    )
    answer = "```sql\nSELECT k, v FROM t ORDER BY v DESC;\n```"
    correct, executable = m.score_db_direct(gt, answer)
    assert executable is True
    assert correct is True


def test_score_db_direct_still_fails_a_wrong_answer():
    gt = _gt_row(
        "SELECT k, v FROM t WHERE v > 3 ORDER BY v DESC;",
        [["a", 5]],
        [{"name": "k", "type": "TEXT"}, {"name": "v", "type": "INTEGER"}],
        [["a", 5], ["c", 1]],
    )
    answer = "```sql\nSELECT k, v FROM t ORDER BY v DESC;\n```"  # missing WHERE
    correct, executable = m.score_db_direct(gt, answer)
    assert executable is True
    assert correct is False


def test_unordered_limit_ground_truth_is_unscorable_not_wrong():
    """LIMIT without ORDER BY: which rows appear is undefined => SKIP (None)."""
    gt = _gt_row(
        "SELECT k, v FROM t GROUP BY k LIMIT 2;",
        [["zzz", 1], ["yyy", 2]],  # an order sqlite will not reproduce
        [{"name": "k", "type": "TEXT"}, {"name": "v", "type": "INTEGER"}],
        [["aaa", 3], ["bbb", 4], ["yyy", 2], ["zzz", 1]],
    )
    answer = "```sql\nSELECT k, v FROM t GROUP BY k LIMIT 2;\n```"
    correct, executable = m.score_db_direct(gt, answer)
    assert executable is True
    assert correct is None, "order-ambiguous GT must be skipped, not failed"


def test_limit_with_order_by_is_still_scored():
    """A pinned order makes LIMIT deterministic, so it stays scorable."""
    gt = _gt_row(
        "SELECT k, v FROM t ORDER BY v DESC LIMIT 2;",
        [["b", 9], ["a", 5]],
        [{"name": "k", "type": "TEXT"}, {"name": "v", "type": "INTEGER"}],
        [["a", 5], ["b", 9], ["c", 1]],
    )
    answer = "```sql\nSELECT k, v FROM t ORDER BY v DESC LIMIT 2;\n```"
    correct, executable = m.score_db_direct(gt, answer)
    assert correct is True and executable is True


def test_missing_sql_fence_is_not_executable():
    gt = _gt_row("SELECT 1;", [[1]], [{"name": "v", "type": "INTEGER"}], [[1]])
    correct, executable = m.score_db_direct(gt, "here is my answer: SELECT 1")
    assert correct is False and executable is False


# ── Numeric element comparison: quote/whitespace wrappers ────────────────────
def test_num_element_accepts_quoted_numbers():
    """Quoted numerals are a legitimate agent rendering, not a wrong answer."""
    for text in ("-55", "'-55'", '"-55"', "`-55`", " -55 ", "  '-55'  "):
        assert m._validate_num_element(text, -55), text


def test_num_element_keeps_previously_passing_forms():
    assert m._validate_num_element("55", 55)
    assert m._validate_num_element("3.14", 3.14)
    assert m._validate_num_element("+55", 55)
    assert m._validate_num_element("1e3", 1000)
    assert m._validate_num_element('Decimal("3.14")', 3.14)
    assert m._validate_num_element("Decimal('3.14')", 3.14)


def test_num_element_still_rejects_non_numbers():
    for bad in ("abc", "5x", "", "-", "(55)", "abc5", "$5.00"):
        assert not m._validate_num_element(bad, 5), bad
    assert not m._validate_num_element(None, 5)
    assert not m._validate_num_element("5", 6)


def test_num_element_quotes_do_not_bypass_the_value_check():
    """Stripping the wrapper must not make a WRONG quoted number pass."""
    assert not m._validate_num_element("'-56'", -55)
    assert not m._validate_num_element('"3.4"', 3.0)


# ── KG scoring ───────────────────────────────────────────────────────────────
def _kg_answer(entities):
    return "```answer\n" + "\n".join(entities) + "\n```"


def test_score_kg_both_empty_is_a_perfect_answer():
    """GT empty + agent empty: EM and F1 must agree (both perfect)."""
    em, f1, executable = m.score_kg({"answer_list": "[]"}, _kg_answer([]))
    assert (em, f1, executable) == (True, 1.0, True)


def test_score_kg_exact_match():
    em, f1, _ = m.score_kg({"answer_list": '["a", "b"]'}, _kg_answer(["a", "b"]))
    assert em is True and f1 == 1.0


def test_score_kg_partial_credit():
    em, f1, _ = m.score_kg({"answer_list": '["a", "b"]'}, _kg_answer(["a", "c"]))
    assert em is False and abs(f1 - 0.5) < 1e-9


def test_score_kg_all_wrong():
    em, f1, _ = m.score_kg({"answer_list": '["a", "b"]'}, _kg_answer(["x", "y"]))
    assert em is False and f1 == 0.0


def test_score_kg_empty_gt_with_a_guess_is_wrong():
    em, f1, _ = m.score_kg({"answer_list": "[]"}, _kg_answer(["a"]))
    assert em is False and f1 == 0.0


# ── init SQL escaping ────────────────────────────────────────────────────────
def _init_sql(rows):
    return m._build_init_sql(
        {"name": "t", "column_info_list": [{"name": "c", "type": "TEXT"}],
         "row_list": rows},
        "d",
    )


def test_init_sql_escapes_backslashes():
    r"""A trailing `\` would escape the closing quote and shift every statement."""
    sql = _init_sql([["a\\"]])
    assert "'a\\\\'" in sql
    assert sql.count("VALUES ('a\\\\')") == 1


def test_init_sql_escapes_quotes_and_both_together():
    assert "'a''b'" in _init_sql([["a'b"]])
    # `\'` must become `\\''`: backslash first, then the quote.
    assert "'a\\\\''b'" in _init_sql([["a\\'b"]])


def _mysql_parse_literals(sql):
    """Read back the VALUES literals using MySQL's own lexing rules.

    sqlite cannot stand in here: it has NO backslash escape, so it would happily
    "parse" the broken pre-fix SQL. This walks the string with the two escapes a
    default-configured MySQL actually honours (`\\x` and `''`) and returns the
    decoded values, so a statement shift shows up as a wrong value list.
    """
    body = sql.split("VALUES ", 1)[1].rstrip().rstrip(";")
    out, i, n = [], 0, len(body)
    while i < n:
        if body[i] != "'":
            if body[i] == "N" and body[i:i + 4] == "NULL":
                out.append(None)
                i += 4
                continue
            i += 1
            continue
        i += 1
        chars = []
        while i < n:
            ch = body[i]
            if ch == "\\":
                chars.append(body[i + 1])
                i += 2
            elif ch == "'" and body[i:i + 2] == "''":
                chars.append("'")
                i += 2
            elif ch == "'":
                i += 1
                break
            else:
                chars.append(ch)
                i += 1
        out.append("".join(chars))
    return out


def test_init_sql_survives_mysql_lexing():
    """Every value must round-trip; a bad escape shifts or merges the tuples."""
    rows = [["plain"], ["a\\"], ["a'b"], ["a\\'b"], ["c:\\path\\to"], [None]]
    got = _mysql_parse_literals(_init_sql(rows))
    assert got == [r[0] for r in rows]


def test_the_pre_fix_escaping_really_did_shift_statements():
    """Pin WHY this matters: quote-doubling alone breaks on a trailing `\\`."""
    broken = "INSERT INTO `t` (`c`) VALUES ('{}'),('next');".format(
        "a\\".replace("'", "''")
    )
    # The trailing backslash eats the closing quote, so the first literal
    # swallows the tuple separator and only ONE value comes back.
    assert _mysql_parse_literals(broken) != ["a\\", "next"]


# ── OS ownership: the SKIP list must stay empty now that fakeroot emulates it ─
def test_ownership_skills_are_no_longer_skipped():
    """fakeroot emulation means chown/chgrp tasks are scorable again.

    They were excluded from the denominator, which silently removed ~80 of ~164
    answered os tasks. If this list regains entries, accuracy is being computed
    over a subset again and the reported number needs that caveat.
    """
    assert m._USERNS_UNFAITHFUL_SKILLS == frozenset()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

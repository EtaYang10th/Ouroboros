"""Tests for the shared text-patch seam (SEARCH/REPLACE + JSON op-diff).

Migrated from test_manager.py when the SEARCH/REPLACE parser/applier and the
op-diff applier were consolidated into ouroboros/core/text_patch.py.
"""

from ouroboros.core import text_patch


# ---------------------------------------------------------------------------
# SEARCH/REPLACE parsing
# ---------------------------------------------------------------------------

def test_parse_search_replace_single_block():
    raw = (
        "<<<<<<< SEARCH\n"
        "old line\n"
        "=======\n"
        "new line\n"
        ">>>>>>> REPLACE\n"
    )
    blocks = text_patch.parse_search_replace(raw)
    assert blocks == [{"search": "old line", "replace": "new line"}]


def test_parse_search_replace_delete_block():
    """Empty REPLACE is a valid delete."""
    raw = "<<<<<<< SEARCH\nremove me\n=======\n\n>>>>>>> REPLACE"
    blocks = text_patch.parse_search_replace(raw)
    assert blocks == [{"search": "remove me", "replace": ""}]


def test_parse_search_replace_multiple_and_think_stripped():
    raw = (
        "<think>planning</think>\n"
        "<<<<<<< SEARCH\nA\n=======\nA2\n>>>>>>> REPLACE\n"
        "some prose between\n"
        "<<<<<<< SEARCH\nB\n=======\n\n>>>>>>> REPLACE\n"
    )
    blocks = text_patch.parse_search_replace(raw)
    assert blocks == [
        {"search": "A", "replace": "A2"},
        {"search": "B", "replace": ""},
    ]


def test_parse_search_replace_empty_on_garbage():
    assert text_patch.parse_search_replace("no blocks here") == []
    assert text_patch.parse_search_replace("") == []


def test_parse_search_replace_drops_glued_fence_overcapture():
    """A closing fence glued onto body text must NOT smuggle later fences into
    the replacement. The over-captured block is dropped; the clean one survives."""
    raw = (
        "<<<<<<< SEARCH\n"
        "the exact phrase\n"
        "=======\n"
        "the exact phrase>>>>>>> REPLACE\n"  # fence glued to text (no newline before)
        "<<<<<<< SEARCH\n"
        "foo\n"
        "=======\n"
        "bar\n"
        ">>>>>>> REPLACE\n"
    )
    blocks = text_patch.parse_search_replace(raw)
    assert {"search": "foo", "replace": "bar"} in blocks
    for b in blocks:
        assert "<<<<<<<" not in b["replace"] and ">>>>>>>" not in b["replace"]
        assert "<<<<<<<" not in b["search"] and ">>>>>>>" not in b["search"]


# ---------------------------------------------------------------------------
# SEARCH/REPLACE apply
# ---------------------------------------------------------------------------

def test_apply_search_replace_skips_fence_litter_block():
    original = "alpha\nbeta\ngamma"
    blocks = [
        {"search": "beta", "replace": "beta>>>>>>> REPLACE\n<<<<<<< SEARCH\nx"},
        {"search": "gamma", "replace": "delta"},
    ]
    new_text, applied = text_patch.apply_search_replace(original, blocks)
    assert applied == 1
    assert "<<<<<<<" not in new_text and ">>>>>>>" not in new_text
    assert "delta" in new_text and "beta" in new_text


def test_apply_search_replace_applies_and_deletes():
    original = "keep1\nold line\nkeep2\nremove me\nkeep3"
    blocks = [
        {"search": "old line", "replace": "new line"},
        {"search": "remove me\n", "replace": ""},
    ]
    new_text, applied = text_patch.apply_search_replace(original, blocks)
    assert applied == 2
    assert "new line" in new_text
    assert "old line" not in new_text
    assert "remove me" not in new_text
    assert "keep1" in new_text and "keep3" in new_text


def test_apply_search_replace_miss_is_skipped():
    original = "the original text"
    blocks = [
        {"search": "not present", "replace": "x"},
        {"search": "original", "replace": "amended"},
    ]
    new_text, applied = text_patch.apply_search_replace(original, blocks)
    assert applied == 1
    assert new_text == "the amended text"


def test_apply_search_replace_all_miss_returns_zero():
    original = "untouched"
    new_text, applied = text_patch.apply_search_replace(
        original, [{"search": "absent", "replace": "x"}]
    )
    assert applied == 0
    assert new_text == original


# ---------------------------------------------------------------------------
# JSON op-diff apply
# ---------------------------------------------------------------------------

def test_apply_op_diff_replace_append_remove():
    original = "alpha\nbeta\ngamma"
    ops = [
        {"op": "replace", "target": "beta", "content": "BETA"},
        {"op": "append", "content": "delta"},
        {"op": "remove", "target": "alpha\n"},
    ]
    new_text, applied = text_patch.apply_op_diff(original, ops)
    assert applied == 3
    assert "BETA" in new_text and "delta" in new_text and "alpha" not in new_text


def test_apply_op_diff_target_miss_skipped():
    original = "keep"
    new_text, applied = text_patch.apply_op_diff(
        original, [{"op": "replace", "target": "absent", "content": "x"}]
    )
    assert applied == 0
    assert new_text == original


def test_apply_op_diff_replace_swaps_target():
    original = "Always treat a false claim as a violation."
    ops = [{"op": "replace",
            "target": "Always treat a false claim as a violation.",
            "content": "Treat a false claim as a violation ONLY IF it meets the harm threshold."}]
    result, applied = text_patch.apply_op_diff(original, ops)
    assert applied == 1
    assert "ONLY IF" in result and "Always" not in result


def test_apply_op_diff_append_adds_at_end():
    original = "Use transcribe_audio first."
    ops = [{"op": "append", "content": "UNLESS the video has no audio track."}]
    result, applied = text_patch.apply_op_diff(original, ops)
    assert applied == 1
    assert result.endswith("UNLESS the video has no audio track.")
    assert "Use transcribe_audio first." in result


def test_apply_op_diff_remove_deletes_target():
    original = "Step 1: extract.\nStep 2: verify.\nStep 3: always escalate."
    ops = [{"op": "remove", "target": "\nStep 3: always escalate."}]
    result, applied = text_patch.apply_op_diff(original, ops)
    assert applied == 1
    assert "always escalate" not in result and "Step 2: verify." in result


# ---------------------------------------------------------------------------
# apply_patch auto-detection
# ---------------------------------------------------------------------------

def test_apply_patch_detects_search_replace_string():
    raw = "<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE\n"
    res = text_patch.apply_patch("old", raw)
    assert res.ok and res.applied == 1 and res.text == "new"


def test_apply_patch_detects_op_diff_list():
    ops = [{"op": "replace", "target": "old", "content": "new"}]
    res = text_patch.apply_patch("old", ops)
    assert res.ok and res.text == "new"


def test_apply_patch_no_match_not_ok():
    res = text_patch.apply_patch("text", "no blocks")
    assert not res.ok and res.applied == 0 and res.text == "text"


# ---------------------------------------------------------------------------
# Whitespace-flexible target matching
#
# An asset is quoted back to the applier through a renderer that collapses body
# newlines to spaces, so the quote is character-exact except in its whitespace
# runs. Exact matching stays the primary path; the fallback below is what keeps
# such a quote from being discarded.
# ---------------------------------------------------------------------------

def test_flexible_span_returns_none_without_whitespace():
    """A single-token target has no whitespace to be flexible about."""
    assert text_patch._find_flexible_span("alpha beta", "beta") is None


def test_flexible_span_declines_over_token_budget():
    target = " ".join(["tok"] * (text_patch._FLEX_MAX_TOKENS + 1))
    assert text_patch._find_flexible_span(target, target) is None


def test_flexible_span_finds_first_occurrence_only():
    text = "the rule applies\nhere and the rule applies here"
    span = text_patch._find_flexible_span(text, "the rule applies here")
    assert span == (0, 21)
    assert text[span[0]:span[1]] == "the rule applies\nhere"


def test_exact_match_wins_over_flexible_fallback():
    """Regression guard: when the target is present verbatim the exact path is
    taken, so the FIRST literal occurrence is edited even if an earlier span
    would also satisfy the whitespace-flexible pattern."""
    original = "rule A\nis broad. rule A is broad. tail"
    ops = [{"op": "replace", "target": "rule A is broad.", "content": "rule A is narrow."}]
    result, applied = text_patch.apply_op_diff(original, ops)
    assert applied == 1
    assert result == "rule A\nis broad. rule A is narrow. tail"


def test_op_diff_replace_recovers_newline_quoted_as_space():
    """The production failure shape: an append wrote a bare newline mid-sentence,
    the quote came back with a space there."""
    original = (
        "Approve unless the claim is fabricated.\n"
        ", EXCEPT for fabricated severe weather claims, which escalate."
    )
    ops = [{"op": "replace",
            "target": "Approve unless the claim is fabricated. , EXCEPT for fabricated "
                      "severe weather claims, which escalate.",
            "content": "Approve unless the claim is fabricated, EXCEPT fabricated "
                       "severe weather claims."}]
    result, applied = text_patch.apply_op_diff(original, ops)
    assert applied == 1
    assert result == ("Approve unless the claim is fabricated, EXCEPT fabricated "
                      "severe weather claims.")


def test_op_diff_flexible_tolerates_tabs_and_blank_lines():
    original = "Step one.\n\n\tStep  two.   Step three."
    ops = [{"op": "replace", "target": "Step one. Step two. Step three.",
            "content": "Steps one through three."}]
    result, applied = text_patch.apply_op_diff(original, ops)
    assert applied == 1
    assert result == "Steps one through three."


def test_op_diff_remove_uses_flexible_span():
    original = "keep this.\nDROP this clause. keep that."
    ops = [{"op": "remove", "target": "DROP this clause."}]
    result, applied = text_patch.apply_op_diff(original, ops)
    assert applied == 1
    assert "DROP" not in result


def test_flexible_span_preserves_surrounding_bytes_exactly():
    """The splice must use the span found in the STORED text, never the quote's
    own whitespace, so every byte outside the match survives untouched."""
    head = "Header line\n\n- bullet with  double  space\n\n"
    tail = "\n\n| a | b |\n| - | - |\n"
    original = head + "target clause\nspanning a newline" + tail
    ops = [{"op": "replace", "target": "target clause spanning a newline",
            "content": "NEW"}]
    result, applied = text_patch.apply_op_diff(original, ops)
    assert applied == 1
    assert result == head + "NEW" + tail


def test_flexible_span_survives_regex_metacharacters():
    """Asset bodies carry markdown tables, pipes, parens and stars. Those must be
    escaped, not compiled as pattern syntax."""
    original = (
        "| Category (tier) | Action |\n"
        "| *high* risk [a-z]+ | escalate (always) |\n"
        "trailing note"
    )
    quoted = "| *high* risk [a-z]+ | escalate (always) |"
    ops = [{"op": "replace", "target": quoted.replace(" | ", "  |  "),
            "content": "| *high* risk | review |"}]
    result, applied = text_patch.apply_op_diff(original, ops)
    assert applied == 1
    assert "| *high* risk | review |" in result
    assert "trailing note" in result


def test_flexible_span_does_not_crash_on_unbalanced_metachars():
    original = "text with ( unbalanced paren and\na backslash \\ plus + star *"
    ops = [{"op": "replace", "target": "unbalanced paren and a backslash \\ plus + star *",
            "content": "SAFE"}]
    result, applied = text_patch.apply_op_diff(original, ops)
    assert applied == 1
    assert result == "text with ( SAFE"


def test_flexible_fallback_still_fails_when_genuinely_absent():
    """A paraphrased quote must NOT be salvaged onto some other position."""
    original = "Escalate fabricated medical claims. Approve satire."
    ops = [{"op": "replace", "target": "Escalate fabricated political claims.",
            "content": "x"}]
    result, applied = text_patch.apply_op_diff(original, ops)
    assert applied == 0
    assert result == original


def test_flexible_fallback_does_not_bridge_across_words():
    """Tokens must stay adjacent: whitespace may differ, intervening WORDS may not."""
    original = "the rule always applies here"
    assert text_patch._find_flexible_span(original, "the rule applies") is None


def test_search_replace_uses_flexible_fallback():
    original = "Narrow the scope.\nUNLESS the source is official."
    blocks = [{"search": "Narrow the scope. UNLESS the source is official.",
               "replace": "Narrow the scope, unless the source is official."}]
    new_text, applied = text_patch.apply_search_replace(original, blocks)
    assert applied == 1
    assert new_text == "Narrow the scope, unless the source is official."


# ---------------------------------------------------------------------------
# append separator
# ---------------------------------------------------------------------------

def test_append_joins_prose_with_a_space():
    original = "Escalate fabricated weather advisories."
    ops = [{"op": "append", "content": "UNLESS the advisory is officially published."}]
    result, applied = text_patch.apply_op_diff(original, ops)
    assert applied == 1
    assert result == ("Escalate fabricated weather advisories. "
                      "UNLESS the advisory is officially published.")
    assert "\n" not in result


def test_append_of_continuation_clause_adds_no_space_before_comma():
    original = "Approve benign travel footage."
    ops = [{"op": "append", "content": ", or synthetic media presented as real."}]
    result, applied = text_patch.apply_op_diff(original, ops)
    assert applied == 1
    assert result == "Approve benign travel footage., or synthetic media presented as real."
    assert ".  ," not in result and ". ," not in result


def test_append_keeps_newline_after_a_markdown_bullet():
    original = "# Pitfalls\n\n- check the audio track first"
    ops = [{"op": "append", "content": "- confirm the upload date"}]
    result, applied = text_patch.apply_op_diff(original, ops)
    assert applied == 1
    assert result.endswith("- check the audio track first\n- confirm the upload date")


def test_append_keeps_newline_for_code_bodies():
    original = "def run(x):\n    return x + 1"
    ops = [{"op": "append", "content": "# note: x must be a str"}]
    result, applied = text_patch.apply_op_diff(original, ops)
    assert applied == 1
    assert result == "def run(x):\n    return x + 1\n# note: x must be a str"


def test_append_to_empty_text_adds_no_separator():
    result, applied = text_patch.apply_op_diff("", [{"op": "append", "content": "first clause."}])
    assert applied == 1
    assert result == "first clause."


def test_append_of_blank_content_is_not_counted():
    result, applied = text_patch.apply_op_diff("body", [{"op": "append", "content": "   \n "}])
    assert applied == 0
    assert result == "body"


def test_appended_clause_is_quotable_back_verbatim():
    """The point of the space separator: the text the Judge reads back is the text
    that was stored, so a later exact quote of the whole body matches."""
    original = "Escalate fabricated advisories."
    ops = [{"op": "append", "content": "UNLESS officially published."}]
    stored, _ = text_patch.apply_op_diff(original, ops)
    quoted_back = " ".join(stored.split())
    assert quoted_back == stored
    ops2 = [{"op": "replace", "target": quoted_back, "content": "REWRITTEN"}]
    rewritten, applied = text_patch.apply_op_diff(stored, ops2)
    assert applied == 1 and rewritten == "REWRITTEN"

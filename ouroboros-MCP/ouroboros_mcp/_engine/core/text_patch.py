"""Shared text-patch seam: SEARCH/REPLACE blocks and JSON op-diffs.

Two LLM-driven edit formats live behind one interface:

* SEARCH/REPLACE blocks (the aider / Cursor / Claude Code format) used by
  governance promote / scope-amend and the skill-compaction sweep.
* Structured JSON op-diffs (``replace`` / ``append`` / ``remove``) used by the
  Judge's per-subtask amend verdict.

Callers use :func:`apply_patch` and never handle the "parse, apply, fall back to
keep when ``applied == 0``" sequence themselves; fence litter, target misses and
empty search blocks are all resolved here.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger("ouroboros.text_patch")

# Markers must own their line. A fence glued onto body text would make a lazy
# regex over-capture across the next block, so parsing is a line-based scan.
_RE_SEARCH_OPEN = re.compile(r"^<{3,}[ \t]*SEARCH[ \t]*$")
_RE_DIVIDER = re.compile(r"^={3,}[ \t]*$")
_RE_REPLACE_CLOSE = re.compile(r"^>{3,}[ \t]*REPLACE[ \t]*$")
# 7+ angle brackets are essentially never legitimate skill/markdown content,
# so their presence on a content line signals a glued/over-captured fence.
_FENCE_SIGNATURES = ("<<<<<<<", ">>>>>>>")
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
# A whole-body quote of the largest asset seen (132k chars) tokenizes to ~20k
# tokens; the regex build alone then dominates the apply. Quotes that long are
# whole-text rewrites rather than surgical edits, so the fallback declines them.
_FLEX_MAX_TOKENS = 4000
# Punctuation that opens a continuation of the preceding clause (", or ...",
# "; unless ...") rather than a new sentence, so no space belongs before it.
_CONTINUATION_OPENERS = (",", ";", ":")
# A line that carries markdown/code structure: its line break is load-bearing and
# an append must not be glued onto it. Prose bodies (the memory case) match none of
# these, so they join with a space instead — see :func:`_append_separator`.
_RE_STRUCTURAL_LINE = re.compile(
    r"^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|>\s|\||```|~~~|def\s|class\s|import\s|from\s|@)"
)


@dataclass
class PatchResult:
    """Outcome of applying a patch. ``ok`` mirrors ``applied > 0``."""

    text: str
    applied: int
    blocks: list[dict] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.applied > 0


def has_fence_litter(s: str) -> bool:
    """True if a snippet still carries raw SEARCH/REPLACE fence markers.

    A well-formed block's search/replace never contains the fence brackets;
    if it does, a glued/over-captured fence slipped in and the block must be
    dropped rather than written verbatim into an asset.
    """
    return any(sig in (s or "") for sig in _FENCE_SIGNATURES)


def _find_flexible_span(text: str, target: str) -> tuple[int, int] | None:
    """Locate ``target`` in ``text`` tolerating whitespace-run differences.

    An LLM quoting an asset back re-renders its whitespace: a body newline comes
    back as a space, a double space as one. The quote is then character-exact
    everywhere except in the whitespace runs, and a plain ``in`` test rejects it.
    This matches on the non-whitespace tokens with ``\\s+`` between them and
    returns the span of the FIRST hit in ``text`` — the caller splices using the
    real span, so the stored text keeps its own whitespace instead of inheriting
    the quote's.

    Returns ``None`` when ``target`` has no whitespace to be flexible about (an
    exact match already covers that case), when the token budget is exceeded, or
    when there is no match. Never raises.
    """
    if not text or not target:
        return None
    tokens = target.split()
    if len(tokens) < 2:
        return None
    if len(tokens) > _FLEX_MAX_TOKENS:
        return None
    try:
        pattern = r"\s+".join(re.escape(tok) for tok in tokens)
        match = re.search(pattern, text)
    except Exception:  # noqa: BLE001 — a fallback must never break an apply
        return None
    return match.span() if match else None


def _append_separator(base: str, content: str) -> str:
    """Pick the join between existing text and appended ``content`` (both stripped).

    A newline inside a prose body is invisible to whoever reads the asset back
    (renderers and LLM quotes alike collapse it to a space), so writing one makes
    the stored bytes disagree with every later quote of them. Prose therefore
    joins with a space. Structured text (markdown bullets/headings, code) keeps
    the newline, where the break carries meaning and is preserved on read.
    """
    if not base or not content:
        return ""
    last_line = base.rsplit("\n", 1)[-1]
    if _RE_STRUCTURAL_LINE.match(last_line) or _RE_STRUCTURAL_LINE.match(content):
        return "\n"
    # An append opening on ", " / "; " continues the previous clause, and no space
    # belongs before those marks.
    return "" if content[:1] in _CONTINUATION_OPENERS else " "


def parse_search_replace(raw: str) -> list[dict]:
    """Parse SEARCH/REPLACE blocks from an LLM reply into [{search, replace}].

    Block format::

        <<<<<<< SEARCH
        <exact snippet from the original text>
        =======
        <replacement text (empty => delete the snippet)>
        >>>>>>> REPLACE

    Line-based scan. Each marker must occupy its own line. An empty SEARCH is
    dropped (no anchor). An empty REPLACE is valid ("delete the snippet"). If a
    content line carries a glued/stray fence marker the current block is ABORTED
    (malformed) and scanning resumes from that line, so fence litter is never
    written into a shared asset. Returns [] on no match / parse failure. Never
    raises.
    """
    text = (raw or "").strip()
    if not text:
        return []
    try:
        text = _THINK_RE.sub("", text)
        lines = text.split("\n")
        blocks: list[dict] = []
        i, n = 0, len(lines)
        while i < n:
            if not _RE_SEARCH_OPEN.match(lines[i]):
                i += 1
                continue
            i += 1
            search_lines: list[str] = []
            aborted = False
            while i < n and not _RE_DIVIDER.match(lines[i]):
                if (_RE_SEARCH_OPEN.match(lines[i])
                        or _RE_REPLACE_CLOSE.match(lines[i])
                        or has_fence_litter(lines[i])):
                    aborted = True
                    break
                search_lines.append(lines[i])
                i += 1
            if aborted or i >= n:
                continue
            i += 1
            replace_lines: list[str] = []
            while i < n and not _RE_REPLACE_CLOSE.match(lines[i]):
                if (_RE_SEARCH_OPEN.match(lines[i])
                        or _RE_DIVIDER.match(lines[i])
                        or has_fence_litter(lines[i])):
                    aborted = True
                    break
                replace_lines.append(lines[i])
                i += 1
            if aborted or i >= n:
                continue
            i += 1
            search = "\n".join(search_lines)
            replace = "\n".join(replace_lines)
            if not search.strip():
                continue
            blocks.append({"search": search, "replace": replace})
        return blocks
    except Exception:  # noqa: BLE001 — parsing must never break a sweep
        return []


def apply_search_replace(original: str, blocks: list[dict]) -> tuple[str, int]:
    """Apply SEARCH/REPLACE blocks to text. Returns (new_text, applied_count).

    Each block's SEARCH snippet is located by exact substring match (first
    occurrence), else by :func:`_find_flexible_span`, and swapped for REPLACE
    (empty REPLACE deletes it). A block whose SEARCH is not found either way is
    SKIPPED (logged), non-fatally. If ALL blocks miss, callers fall back to keep
    (no change). Only matched snippets change; the rest of the text stays
    byte-for-byte intact.
    """
    text = original
    applied = 0
    for block in blocks:
        search = block.get("search", "")
        replace = block.get("replace", "")
        if not search:
            continue
        if has_fence_litter(search) or has_fence_litter(replace):
            logger.warning(
                "apply_search_replace: skipping block with residual fence "
                f"markers (search[:60]={search[:60]!r})"
            )
            continue
        if search in text:
            text = text.replace(search, replace, 1)
            applied += 1
            continue
        span = _find_flexible_span(text, search)
        if span is not None:
            logger.info(
                f"apply_search_replace: SEARCH matched on whitespace-flexible "
                f"fallback (len={len(search)}, first 60={search[:60]!r})"
            )
            text = text[:span[0]] + replace + text[span[1]:]
            applied += 1
        else:
            logger.warning(
                f"apply_search_replace: SEARCH not found "
                f"(len={len(search)}, first 60={search[:60]!r}); skipping"
            )
    return text, applied


def apply_op_diff(original: str, amendments: list[dict]) -> tuple[str, int]:
    """Apply structured diff ops (replace/append/remove) to asset text.

    Returns (new_content, applied_count). Operations are applied sequentially:
    - replace: find target in current text, swap for content (first occurrence)
    - append: add content at the end, joined per :func:`_append_separator`
    - remove: find target in current text, delete it (first occurrence)

    ``replace``/``remove`` locate their target by exact substring match, falling
    back to :func:`_find_flexible_span` when only whitespace runs differ. If an
    op's target is not found either way (LLM quote mismatch), that op is SKIPPED
    (logged), non-fatally. If ALL ops fail, callers fall back to keep.
    """
    text = original
    applied = 0
    for op in amendments:
        op_type = op.get("op", "")
        if op_type == "append":
            content = op.get("content", "")
            if content.strip():
                base, body = text.rstrip(), content.strip()
                text = base + _append_separator(base, body) + body
                applied += 1
        elif op_type in ("replace", "remove"):
            target = op.get("target", "")
            content = op.get("content", "") if op_type == "replace" else ""
            if not target:
                continue
            if target in text:
                text = text.replace(target, content, 1)
                applied += 1
                continue
            span = _find_flexible_span(text, target)
            if span is not None:
                logger.info(
                    f"apply_op_diff: {op_type} target matched on whitespace-flexible "
                    f"fallback (len={len(target)}, first 60={target[:60]!r})"
                )
                text = text[:span[0]] + content + text[span[1]:]
                applied += 1
            else:
                logger.warning(
                    f"apply_op_diff: {op_type} target not found "
                    f"(len={len(target)}, first 60={target[:60]!r}); skipping"
                )
    return text, applied


def apply_patch(original: str, patch) -> PatchResult:
    """Apply a patch to ``original``, auto-detecting the format.

    ``patch`` may be a SEARCH/REPLACE block string, or a list of JSON op-diff
    dicts (``{op, target, content}``), or a pre-parsed list of SEARCH/REPLACE
    block dicts (``{search, replace}``). Returns a :class:`PatchResult`.
    """
    if isinstance(patch, str):
        blocks = parse_search_replace(patch)
        text, applied = apply_search_replace(original, blocks)
        return PatchResult(text=text, applied=applied, blocks=blocks)
    if isinstance(patch, list):
        if patch and isinstance(patch[0], dict) and "op" in patch[0]:
            text, applied = apply_op_diff(original, patch)
            return PatchResult(text=text, applied=applied, blocks=list(patch))
        text, applied = apply_search_replace(original, patch)
        return PatchResult(text=text, applied=applied, blocks=list(patch))
    return PatchResult(text=original, applied=0, blocks=[])

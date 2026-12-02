"""Keyword pack: extra keyword-recall words attached to one memory.

A memory's keyword text is its content followed by its pack. A planner keyword
matches the memory when every word of the keyword occurs in that text, which is
how the store's full-text index (word tokenizer, lowercase, 2-30 chars) reads a
multi-word ``MatchText`` query. The pack is never embedded and never shown to a
model; it only widens what the keyword leg can match.

Pack order is oldest first. A word that arrives again moves to the end, and a
full pack drops words from the front, so the words that leave first are the
oldest ones no later writer of this memory mentioned again.
"""

from __future__ import annotations

import re
from typing import Iterable

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
MIN_WORD_LEN = 2
MAX_WORD_LEN = 30


def words(text: str | None) -> list[str]:
    """Lowercase index words of ``text`` in first-seen order, without repeats."""
    out: dict[str, None] = {}
    for raw in _WORD.findall(text or ""):
        w = raw.lower()
        if MIN_WORD_LEN <= len(w) <= MAX_WORD_LEN:
            out.setdefault(w, None)
    return list(out)


def word_set(text: str | None) -> set[str]:
    return set(words(text))


def keyword_query(keyword: str | None) -> str:
    """The keyword as the store indexes it: its words joined by spaces."""
    return " ".join(words(keyword))


def keyword_words(keywords: Iterable[str] | None) -> list[str]:
    """All words of a keyword list, first-seen order, without repeats."""
    out: dict[str, None] = {}
    for kw in keywords or []:
        if isinstance(kw, str):
            for w in words(kw):
                out.setdefault(w, None)
    return list(out)


def merge_pack(
    *packs: Iterable[str] | None, content: str | None = "", max_size: int = 0
) -> list[str]:
    """Union of ``packs`` in order; repeats move to the end, content words drop.

    ``max_size`` > 0 keeps only the last ``max_size`` words.
    """
    order: dict[str, None] = {}
    for pack in packs:
        for raw in pack or []:
            w = str(raw).lower()
            if not (MIN_WORD_LEN <= len(w) <= MAX_WORD_LEN) or _WORD.fullmatch(w) is None:
                continue
            order.pop(w, None)
            order[w] = None
    in_content = word_set(content)
    out = [w for w in order if w not in in_content]
    if max_size and len(out) > max_size:
        out = out[-max_size:]
    return out


def keyword_text(content: str | None, pack: Iterable[str] | None) -> str:
    """Text the keyword leg matches: content, then the pack words."""
    pack = list(pack or [])
    if not pack:
        return content or ""
    return f"{content or ''}\n{' '.join(pack)}"


def matches(keyword: str, text: str | None) -> bool:
    kw = word_set(keyword)
    return bool(kw) and kw <= word_set(text)

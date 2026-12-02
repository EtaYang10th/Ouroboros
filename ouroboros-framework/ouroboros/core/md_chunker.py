"""Header-aware markdown chunker for seed reference documents.

Long reference documents cannot be embedded whole: a single 30k-char policy or
handbook retrieves as one undifferentiated blob, so the recall that matters (one
clause) is drowned by the rest of the file. This splits such a document into
coherent, size-bounded chunks for the seed memory pool.

Three properties earn their complexity, all of them independent of any domain:
  - Header-aware: every chunk carries its header breadcrumb path, so it stays
    self-describing when retrieved in isolation.
  - Table-row aware: long markdown table rows are split at ``<br>`` boundaries
    rather than emitted as multi-thousand-char monoliths.
  - Short-chunk merging: fragments below MIN_CHARS (typically a bare section
    title) are merged forward, since they carry no retrieval value alone.

WHY THIS IS CORE, NOT A PATCH
-----------------------------
It was reached by path from a dataset patch's ``base_SOP/memory/`` directory
(``spec_from_file_location``), which made a core capability — chunking a seed
memory document — available only while that one dataset was active. The other
patches ship no such file, so :meth:`SeedRegistrar._register_memory` silently
skipped its work for them, by accident of a missing file rather than by design.
Nothing in the algorithm is domain-specific: it reads markdown structure only.
"""

from __future__ import annotations

import re

#: Target chunk size in characters. Not config: the value interacts with the
#: embedding model's window and with MIN_CHARS below, and a per-run override
#: would silently change the ids of already-stored chunks (they are derived from
#: the chunk INDEX, see SeedRegistrar).
TARGET_CHARS = 1800
#: Chunks shorter than this are merged forward into the next one.
MIN_CHARS = 300
#: Safety cap per source document. Chunks past it are dropped silently, so it
#: must sit above the longest real document: long policy-style seed documents chunk to
#: 70-80, and at the old cap of 60 lost their tail (most of the worked
#: examples). Raising it only appends chunks at
#: new indices; the ids of chunks 0..59 do not change.
MAX_CHUNKS_PER_FILE = 100


def chunk_markdown(text: str) -> list[str]:
    """Split a markdown document into coherent, size-bounded chunks.

    Strategy:
      1. Walk the document line-by-line, accumulating header context.
      2. On each new header, flush the accumulated body as one or more chunks.
      3. Oversized sections are split at paragraph (blank-line) boundaries.
      4. Oversized paragraphs (e.g. long table rows) are split at <br> tags
         first, then at line boundaries as a last resort.
      5. After all chunks are produced, merge any chunk shorter than MIN_CHARS
         into the following chunk to eliminate low-value fragments.
    """
    lines = text.splitlines()
    raw_chunks: list[str] = []

    header_stack: list[tuple[int, str]] = []  # (level, text)
    buf: list[str] = []

    def header_prefix() -> str:
        return " > ".join(h for _, h in header_stack)

    def flush() -> None:
        body = "\n".join(buf).strip()
        buf.clear()
        if not body:
            return
        prefix = header_prefix()
        full = f"{prefix}\n\n{body}" if prefix else body
        if len(full) <= TARGET_CHARS:
            raw_chunks.append(full)
            return
        # Body too long: split at paragraph (blank-line) boundaries.
        paras = re.split(r"\n\s*\n", body)
        cur: list[str] = []
        cur_len = 0

        def emit(segment: str) -> None:
            seg = segment.strip()
            if seg:
                raw_chunks.append(f"{prefix}\n\n{seg}" if prefix else seg)

        for para in paras:
            p = para.strip()
            if not p:
                continue
            # A single paragraph bigger than target — try <br> split first,
            # then fall back to line-boundary split.
            if len(p) > TARGET_CHARS:
                if cur:
                    emit("\n\n".join(cur))
                    cur, cur_len = [], 0
                _split_oversized_paragraph(p, prefix, raw_chunks)
                continue
            if cur_len + len(p) > TARGET_CHARS and cur:
                emit("\n\n".join(cur))
                cur, cur_len = [], 0
            cur.append(p)
            cur_len += len(p) + 2
        if cur:
            emit("\n\n".join(cur))

    # Main loop: walk lines, detect headers, accumulate body.
    for line in lines:
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            flush()
            level = len(m.group(1))
            htext = m.group(2).strip()
            while header_stack and header_stack[-1][0] >= level:
                header_stack.pop()
            header_stack.append((level, htext))
        else:
            buf.append(line)
    flush()

    # Drop empty/whitespace-only chunks.
    raw_chunks = [c for c in raw_chunks if c.strip()]

    # Merge short chunks forward.
    merged = _merge_short_chunks(raw_chunks)

    # Safety cap.
    return merged[:MAX_CHUNKS_PER_FILE]


def _split_oversized_paragraph(
    para: str, prefix: str, out: list[str]
) -> None:
    """Split an oversized paragraph (single block with no blank lines).

    Strategy:
      1. If the paragraph contains <br> tags (common in reference tables), split
         on <br> first and accumulate sub-segments up to TARGET_CHARS.
      2. Otherwise, fall back to splitting at line boundaries.
    """
    def emit(seg: str) -> None:
        s = seg.strip()
        if s:
            out.append(f"{prefix}\n\n{s}" if prefix else s)

    # Try <br> split for table rows.
    if "<br>" in para:
        segments = re.split(r"<br\s*/?>", para)
        cur_parts: list[str] = []
        cur_len = 0
        for seg in segments:
            seg = seg.strip()
            if not seg:
                continue
            if cur_len + len(seg) > TARGET_CHARS and cur_parts:
                emit("<br>".join(cur_parts))
                cur_parts, cur_len = [], 0
            cur_parts.append(seg)
            cur_len += len(seg) + 4  # +4 for <br> separator
        if cur_parts:
            emit("<br>".join(cur_parts))
        return

    # Fallback: split at line boundaries.
    line_buf: list[str] = []
    line_len = 0
    for ln in para.splitlines():
        if line_len + len(ln) > TARGET_CHARS and line_buf:
            emit("\n".join(line_buf))
            line_buf, line_len = [], 0
        line_buf.append(ln)
        line_len += len(ln) + 1
    if line_buf:
        emit("\n".join(line_buf))


def _merge_short_chunks(chunks: list[str]) -> list[str]:
    """Merge chunks shorter than MIN_CHARS into the following chunk.

    This eliminates tiny fragments like bare section titles (64-122 chars)
    that carry no retrieval value on their own.
    """
    if not chunks:
        return chunks

    merged: list[str] = []
    pending: str | None = None

    for chunk in chunks:
        if pending is not None:
            # Combine pending with current chunk.
            chunk = f"{pending}\n\n{chunk}"
            pending = None

        if len(chunk) < MIN_CHARS:
            # Too short — hold it for merging with the next.
            pending = chunk
        else:
            merged.append(chunk)

    # If the last chunk was short, append it anyway (nothing to merge into).
    if pending is not None:
        if merged:
            merged[-1] = f"{merged[-1]}\n\n{pending}"
        else:
            merged.append(pending)

    return merged

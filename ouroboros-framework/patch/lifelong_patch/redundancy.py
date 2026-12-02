"""Drop retrieved memory that only restates a MECHANICALLY ENFORCED contract.

The observation
---------------
On a 100-task LifelongAgentBench run, 147 memory injections carried entries like:

  "In tasks requiring a final bash script output, ensure the final response is a
   single, complete, self-contained fenced bash block and does not end with a tool
   call, raw tool outputs, JSON errors, or incomplete text."

The prompt receiving that already said it twice — in the loader's query ("output
your FINAL script as a single self-contained fenced block") and in the terminal
instruction ("the artifact itself, as a single self-contained fenced block") — and
the requirement is additionally enforced by CODE: ``check_delivery`` reports a
missing fence to the Judge. So the advice is not merely repeated, it is advice about
something the agent cannot get wrong without being corrected mechanically. 475
tokens/task of it.

Why not plain lexical overlap
-----------------------------
Measured against the real query + card, these entries reach only ~0.59 word
coverage: they say the same THING in different words ("grader", "replay", "JSON
errors" are all new vocabulary). Genuinely additive lessons sit at 0.54, i.e.
inside the noise. Any coverage threshold that catches the redundant ones also
deletes real knowledge, so coverage is the wrong instrument.

The criterion used instead
--------------------------
Strip the answer-FORMATTING vocabulary from the entry. If what remains contains no
task technique, the entry was purely about delivery form — already stated in the
prompt and already enforced in code — and is not rendered. If any technique
survives (paths, commands, permissions, ordering), the entry is kept, because then
it teaches something the contract does not.

Scope: this only decides what is RENDERED into a prompt. Nothing is deleted from
the vault, injection counts are unchanged, and the entries still appear in the
trajectory snapshot for scoring and the Judge's asset pass.

A second, unrelated reason to withhold an entry is handled through this same seam,
because the core invokes one filter per domain: an entry asserting a tool behaviour
the tool no longer has. See ``tool_contract`` for why that belongs on the retrieval
path rather than in a one-off cleanup of the pool.
"""

from __future__ import annotations

import re

from .tool_contract import contradicts_tool_contract

# Vocabulary describing the SHAPE of a final answer. Every term here is about
# delivery form, not about how to accomplish anything in an environment.
_DELIVERY_VOCAB = frozenset("""
answer answers response responses reply final finally output outputs outputting
block blocks fence fenced fencing markdown format formatted formatting
bash sql sh shell script scripts snippet code
single complete completely self contained selfcontained standalone
must should ensure ensuring always never avoid omit include including provide
providing emit emitting submit submitting return returning write writing wrap
wrapped end ends ending start starts beginning contain contains containing
grade graded grader grading grades evaluation evaluated evaluate scored score
scores fail fails failed failure invalid valid rejected reject correct incorrect
task tasks require required requires requiring requested request instead rather
raw text texts prose message messages last only just one exactly
tool tools call calls result results output json dict dictionary value values
incomplete partial truncated empty missing absent
agent model assistant its response
because otherwise so then when whose which where what that this these those there
""".split())

# Function words. They are neither delivery vocabulary nor technique, and counting
# them as technique is what made a first version of this check useless: "in", "of",
# "the" survived the delivery-vocabulary strip and made every entry look technical.
_STOPWORDS = frozenset("""
a an the and or but if is are was were be been being am do does did doing have has
had having will would can could may might shall to of in on at by for with from as
into onto over under after before during about against between through it it's its
they them their there here not no nor too very s t don't dont you your yours we our
i me my he she his her who whom while until unless upon per than also each any all
some such more most other others own same both few own via yet than
""".split())

_WORD_RE = re.compile(r"[a-z0-9_]+")

# Technique words that survive stripping do the discriminating, but a couple of
# SHAPES are decisive on their own: a filesystem path, a numeric permission mode,
# or a shell command name means the entry is talking about the environment.
_PATH_RE = re.compile(r"/[a-z0-9._-]+", re.IGNORECASE)
_MODE_RE = re.compile(r"\b[0-7]{3,4}\b")

#: How many non-delivery content words an entry needs before it counts as teaching
#: technique. 2 (not 1) because a single stray word — a verb the vocabulary list
#: happens to miss — should not rescue an otherwise pure formatting reminder.
MIN_TECHNIQUE_WORDS = 2


def _content_words(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall((text or "").casefold()) if len(w) > 1]


def technique_words(text: str) -> list[str]:
    """Words left after removing answer-formatting vocabulary and function words.

    These are what an entry teaches BEYOND "shape your answer like X".
    """
    return [
        w for w in _content_words(text)
        if w not in _DELIVERY_VOCAB and w not in _STOPWORDS
    ]


def is_contract_restatement(text: str, min_technique: int = MIN_TECHNIQUE_WORDS) -> bool:
    """True if ``text`` is only about the shape of the final answer.

    False for empty input, so a missing value degrades to "keep" rather than to
    silent filtering.
    """
    if not text or not text.strip():
        return False
    # A path or a permission mode is concrete environment content; keep outright.
    if _PATH_RE.search(text) or _MODE_RE.search(text):
        return False
    return len(set(technique_words(text))) < min_technique


def is_redundant_with(candidate: str, reference: str) -> bool:
    """True if ``candidate`` need not be rendered alongside ``reference``.

    This is the callable registered as this patch's ``memory_filter``. The core
    only invokes it for tasks whose contract is actually enforced, and never for a
    domain that registers no filter — so the "is the delivery form mechanically
    required here?" question is answered by REGISTRATION plus the core's contract
    check, not by inspecting text.

    That distinction is the whole reason this module now lives in the patch. The
    first implementation sat in ``ouroboros/core/`` and inferred "the prompt states
    the contract" from the presence of ``` markup. That fires on a SkillsBench
    ``task.md``, which routinely shows code as part of the PROBLEM (29 of 88 tasks
    measured) while declaring no delivery contract at all — so genuinely additive
    lessons were being deleted from those prompts. The vocabulary below is also
    unavoidably domain-specific (it lists the fence languages THIS benchmark
    grades), which is the second reason it does not belong in the core.

    ``reference`` is still required non-empty: with nothing rendered for the model
    to read, there is nothing for the candidate to be redundant WITH.

    Also drops entries that contradict what a seed tool does today (see
    ``tool_contract``). That check is unconditional on ``reference``: an expired
    claim about tool behaviour is wrong whether or not anything else was rendered,
    and unlike contract restatement it is not a redundancy judgement at all. It
    shares this seam because the seam is "what reaches the prompt", and the core
    invokes exactly one filter per domain.
    """
    if not candidate:
        return False
    if contradicts_tool_contract(candidate):
        return True
    if not reference:
        return False
    return is_contract_restatement(candidate)

"""Review only answers already submitted to AppWorld.

The default mode normalizes unambiguous scalar formatting without model calls.
The optional language-model extractor can handle longer submissions.
Neither mode reads grading feedback. A failed review keeps the original answer.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_TOOLS_DIR = _HERE / "base_SOP" / "tools"

EXTRACT_SYSTEM = """You normalize the answer an assistant submitted when it finished an errand in a simulated app environment. The grader compares the submitted answer with the expected one by exact match after lowercasing and whitespace normalization, so any prose around a correct value makes it wrong.

First decide whether the INSTRUCTION asks for information back (a number, amount, count, duration, name, title, date, yes/no, or a list of them) or only asks for actions to be performed in the apps. Sending, replying, messaging, playing, updating, creating, deleting, moving, renaming, paying, requesting, approving, liking, following, downloading and exporting are actions, even when the action carries content.

- Action-only instruction: the answer is null.
- Instruction that asks for information: return only the value the question asks for, copied from the SUBMITTED text. Numbers as plain numerals without currency symbols, units or thousands separators. Names and titles exactly as written, without descriptors such as counts or follower numbers. Several items as one comma-separated string, in the order the submitted text gives them. Never compute, correct or add a value; if the submitted text holds no definite value, return the submitted text unchanged.

Return only JSON: {"asks_for_answer": true or false, "answer": string, number or null}"""

_READ_ACTIVE_TASK = (
    "import json as _ouro_json\n"
    "print(_ouro_json.dumps(apis.supervisor.show_active_task()))"
)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


def build_messages(instruction: str, submitted: Any) -> list[dict[str, str]]:
    shown = submitted if isinstance(submitted, str) else json.dumps(submitted, ensure_ascii=False)
    return [
        {"role": "system", "content": EXTRACT_SYSTEM},
        {"role": "user", "content": f"INSTRUCTION:\n{instruction}\n\nSUBMITTED:\n{shown}"},
    ]


def _norm(text: Any) -> str:
    out = str(text).lower().replace("$", "")
    out = re.sub(r"(?<=\d),(?=\d)", "", out)
    return " ".join(out.split())


def _norm_item(text: str) -> str:
    out = _norm(text).strip(" .\"'")
    return re.sub(r"(?<=\d)\.0+$", "", out)


def grounded(extracted: Any, submitted: Any) -> bool:
    """Every extracted item must already appear in the submitted text."""
    haystack = _norm(submitted if isinstance(submitted, str) else json.dumps(submitted, ensure_ascii=False))
    items = [_norm_item(p) for p in str(extracted).split(",")]
    return bool(items) and all(item and item in haystack for item in items)


def parse_extraction(raw: str, submitted: Any) -> tuple[bool, Any]:
    """(changed, new_answer). Anything unparseable or ungrounded keeps the original."""
    from ouroboros.core.parsing import extract_json

    try:
        parsed = json.loads(extract_json(raw or ""))
    except (ValueError, TypeError):
        return False, submitted
    if not isinstance(parsed, dict) or not isinstance(parsed.get("asks_for_answer"), bool):
        return False, submitted
    if not parsed["asks_for_answer"]:
        return submitted is not None, None
    answer = parsed.get("answer")
    if isinstance(answer, bool) or not isinstance(answer, (str, int, float)):
        return False, submitted
    if isinstance(answer, str):
        answer = answer.strip()
        if not answer:
            return False, submitted
    if not grounded(answer, submitted):
        return False, submitted
    return answer != submitted, answer


def resubmit_code(answer: Any, status: Optional[str]) -> str:
    literal = json.dumps(json.dumps(answer, ensure_ascii=False))
    status_arg = f", status={json.dumps(status)}" if status else ""
    return (
        "import json as _ouro_json\n"
        f"apis.supervisor.complete_task(answer=_ouro_json.loads({literal}){status_arg})"
    )


class AnswerExtractor:
    """The patch's ``answer_reviewer``. Fails open: every error keeps the world as it was."""

    def __init__(self, llm_factory: Optional[Callable[[], Any]] = None, *,
                 numeric_only: bool = False) -> None:
        self._numeric_only = numeric_only
        self._pool = _load(_HERE / "env_pool.py", "_ouro_appworld_pool_ax")
        self._client = _load(_TOOLS_DIR / "_appworld_env.py", "_ouro_appworld_client_ax")
        self._llm_factory = llm_factory
        self._llm = None

    def _llm_client(self):
        if self._llm is None:
            if self._llm_factory is not None:
                self._llm = self._llm_factory()
            else:
                from ouroboros.core.llm import LLMClient

                self._llm = LLMClient()
        return self._llm

    @staticmethod
    def _instruction(task: Any) -> str:
        query = str(getattr(task, "query", "") or "")
        return query.split("\n\nYOU ARE ACTING ON BEHALF OF", 1)[0].strip()

    async def __call__(self, task: Any, answer: str, subtask_records: list) -> str:
        try:
            await self._normalize(task)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"appworld answer extraction skipped: {exc}")
        return answer

    async def _normalize(self, task: Any) -> None:
        ctx = getattr(task, "context", None) or {}
        item_id = str(ctx.get("item_id") or "").strip()
        if not item_id:
            return
        lease = self._pool.find_lease(item_id, str(ctx.get("run_id") or ""))
        url = str((lease or {}).get("url") or "")
        if not url:
            return
        reply = await asyncio.to_thread(self._client.execute, url, item_id, _READ_ACTIVE_TASK)
        if not reply.ok:
            return
        active = json.loads(reply.text.strip().splitlines()[-1])
        status = active.get("status")
        submitted = active.get("answer")
        if status != "success" or submitted is None:
            return
        if self._numeric_only:
            from .scalar_answers import normalize_scalar

            new_answer = normalize_scalar(self._instruction(task), submitted)
            changed = new_answer != submitted
        else:
            response = await self._llm_client().chat(
                build_messages(self._instruction(task), submitted),
                temperature=0.0,
                phase="appworld.answer_extract",
            )
            changed, new_answer = parse_extraction(getattr(response, "content", ""), submitted)
        if not changed:
            return
        done = await asyncio.to_thread(
            self._client.execute, url, item_id, resubmit_code(new_answer, status)
        )
        if done.ok:
            logger.info(f"appworld answer extraction {item_id}: {submitted!r:.120} -> {new_answer!r}")

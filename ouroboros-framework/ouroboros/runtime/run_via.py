"""Run an evolved tool inside the task environment through a seed tool.

A forged tool whose ``ToolEntry.run_via`` names a seed tool (``run_task_bash``,
``run_appworld_code``...) is not executed on the host. Its source and arguments
are packed into one Python program, the program is handed to that seed tool,
and the result line the program prints is parsed back.

How the program reaches the seed tool (a bash heredoc, a code cell) is the
dataset's business: a patch registers a :class:`RunVia` adapter per seed tool.
The tool code itself must be importable inside the environment, which is why
forging for these tools only checks it statically (see ToolForge).
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Optional

RESULT_MARK = "__OURO_TOOL_RESULT__:"
_RESULT_CHARS = 3000


def program(source: str, tool_input: dict[str, Any], *, extra_globals: str = "") -> str:
    """A self-contained Python program that runs ``source.run(**tool_input)``.

    It prints ``RESULT_MARK + json`` FIRST (the seed tool's own output limit
    would otherwise cut it off), then whatever the tool printed.
    ``extra_globals`` names variables of the calling namespace to expose to the
    tool (e.g. ``"apis"`` in an AppWorld shell).
    """
    src = base64.b64encode(source.encode("utf-8")).decode("ascii")
    args = base64.b64encode(json.dumps(tool_input).encode("utf-8")).decode("ascii")
    expose = ", ".join(f"{name!r}: {name}" for name in extra_globals.split(",") if name.strip())
    return (
        "import base64 as _b, contextlib as _c, io as _io, json as _j\n"
        f"_ns = {{'__name__': '__ouro_tool__', {expose}}}\n"
        "_buf = _io.StringIO()\n"
        "_out = {'ok': False, 'result': None, 'error': ''}\n"
        "try:\n"
        "    with _c.redirect_stdout(_buf):\n"
        f"        exec(compile(_b.b64decode('{src}').decode(), '<tool>', 'exec'), _ns)\n"
        f"        _r = _ns['run'](**_j.loads(_b.b64decode('{args}').decode()))\n"
        "    _out['result'] = _r\n"
        "    _e = _r.get('error') if isinstance(_r, dict) else None\n"
        "    _out['ok'] = not _e and not (isinstance(_r, dict) and _r.get('success') is False)\n"
        "    _out['error'] = str(_e or '')\n"
        "except BaseException as _x:\n"
        "    _out['error'] = type(_x).__name__ + ': ' + str(_x)\n"
        "def _dump(o):\n"
        "    return _j.dumps(o, default=str, ensure_ascii=False)\n"
        "try:\n"
        "    _s = _dump(_out)\n"
        "except BaseException as _x:\n"
        "    _out = {'ok': False, 'result': None,\n"
        "            'error': 'unserializable result: ' + type(_x).__name__ + ': ' + str(_x)}\n"
        "    _s = _dump(_out)\n"
        f"if len(_s) > {_RESULT_CHARS}:\n"
        "    _txt = _out['result'] if isinstance(_out['result'], str) else _dump(_out['result'])\n"
        f"    _s = _dump({{'ok': _out['ok'], 'error': str(_out['error'])[:500], "
        f"'truncated': True, 'result': _txt[:{_RESULT_CHARS} - 600]}})\n"
        f"print({RESULT_MARK!r} + _s)\n"
        "print(_buf.getvalue()[-2000:])\n"
    )


def parse(output: str) -> Optional[dict[str, Any]]:
    """The result record a :func:`program` printed, or None if it never ran."""
    # Split on "\n" only: the JSON is not ASCII-escaped, and splitlines() would
    # also break on U+2028 and friends inside a string value.
    text = output or ""
    idx = text.find(RESULT_MARK)
    if idx < 0:
        return None
    line = text[idx + len(RESULT_MARK):].split("\n", 1)[0].rstrip("\r")
    try:
        value = json.loads(line)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


@dataclass(frozen=True)
class RunVia:
    """How one seed tool runs a :func:`program`.

    ``wrap(program_text) -> tool_input`` builds the seed tool's input.
    ``extra_globals``: comma-separated names the seed tool's namespace provides.
    ``check(source) -> (ok, message)``: the environment's own code rules,
    applied to the tool source. The environment only sees :func:`program`,
    which hides the source behind ``exec``, so its checks never reach it.
    """

    wrap: Callable[[str], dict[str, Any]]
    extra_globals: str = ""
    check: Optional[Callable[[str], tuple[bool, str]]] = None

    def vet(self, source: str) -> tuple[bool, str]:
        if self.check is None:
            return True, ""
        try:
            return self.check(source)
        except Exception as exc:  # noqa: BLE001 - an unusable check refuses
            return False, f"code check failed: {type(exc).__name__}: {exc}"


def bash_heredoc(field: str = "script") -> RunVia:
    """Adapter for a seed tool that takes a bash script with python3 available."""

    def wrap(text: str) -> dict[str, Any]:
        return {field: "python3 - <<'OURO_TOOL_PY'\n" + text + "\nOURO_TOOL_PY"}

    return RunVia(wrap=wrap)


_HEREDOC_HEADER_RE = re.compile(
    r"^[^\n]*?<<-?[ \t]*(['\"]?)(\w+)\1[^\n]*(?:\n|$)", re.M
)


def _shell_tokens(text: str) -> list[str]:
    import shlex

    lexer = shlex.shlex(text, posix=True, punctuation_chars=";&|<>\n")
    lexer.whitespace = " \t\r"
    lexer.whitespace_split = True
    return list(lexer)


def _command_boundary(token: str) -> bool:
    return bool(token) and all(c in ";&|\n" for c in token)


def python_in_bash(script: str) -> list[str]:
    """Python programs embedded in a bash script (``python3 -c``, heredocs,
    a .py written by ``cat > x.py <<EOF``)."""
    script = script or ""
    found: list[str] = []
    command_text = list(script)
    consumed = 0
    for header in _HEREDOC_HEADER_RE.finditer(script):
        if header.start() < consumed:
            continue
        try:
            tokens = _shell_tokens(header.group(0))
        except ValueError:
            continue
        if "<<" not in tokens:
            continue
        delimiter = header.group(2)
        closing = re.search(
            rf"^\t*{re.escape(delimiter)}[ \t]*(?:\n|$)",
            script[header.end():], re.M,
        )
        consumed = header.end() + closing.end() if closing else len(script)
        for i in range(header.end(), consumed):
            if command_text[i] != "\n":
                command_text[i] = " "
        if closing is None:
            continue
        body = script[header.end():header.end() + closing.start()].rstrip("\n")
        parts: list[str] = []
        for token in tokens:
            if _command_boundary(token):
                if token.strip():
                    parts = []
            else:
                parts.append(token)
        if parts[:2] in (["python", "-"], ["python3", "-"]):
            found.append(body)
        elif parts and parts[0] == "cat":
            for i, token in enumerate(parts[:-1]):
                if token == ">" and parts[i + 1].endswith(".py"):
                    found.append(body)
                    break
    try:
        tokens = _shell_tokens("".join(command_text))
    except ValueError:
        tokens = []
    for i, token in enumerate(tokens[:-2]):
        if token not in ("python", "python3") or tokens[i + 1] != "-c":
            continue
        if i and not _command_boundary(tokens[i - 1]):
            continue
        if not _command_boundary(tokens[i + 2]):
            found.append(tokens[i + 2])
    return [code for code in found if code.strip()]


def bash_forge_source(seed_tool: str, field: str = "script"):
    """Forge-source extractor for a dataset whose agents work through a shell."""

    def source(step) -> list[tuple[str, str]]:
        if getattr(step, "tool_name", None) != seed_tool:
            return []
        tool_input = getattr(step, "tool_input", None) or {}
        script = tool_input.get(field, "") if isinstance(tool_input, dict) else ""
        return [(code, seed_tool) for code in python_in_bash(script)]

    return source

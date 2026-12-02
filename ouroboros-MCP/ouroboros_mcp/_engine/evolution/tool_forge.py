"""ToolForge - Layer 1: Tool synthesis with LLM + sandbox verification.

Minimal working implementation:
1. Analyze task to determine if a new tool is needed
2. Generate Python function with __TOOL_META__ via LLM
3. Test in sandbox (subprocess)
4. On pass: register in ToolRegistry
5. On fail: auto-repair once, then give up
"""

from __future__ import annotations

import logging
import re
import subprocess
import sys
import uuid
from typing import Any, Optional

from ouroboros_mcp._engine.core.config import get_settings
from ouroboros_mcp._engine.core.llm import LLMClient
from ouroboros_mcp._engine.core.prompts import (
    TOOLFORGE_FROM_CODE_SYSTEM,
    TOOLFORGE_REPAIR_SYSTEM,
    TOOLFORGE_TASK_ENV_RULES,
)
from ouroboros_mcp._engine.evolution.tool_registry import (
    PreparedTool,
    ToolEntry,
    ToolRegistry,
    ToolSource,
)

logger = logging.getLogger(__name__)

# A tool name becomes a FILE NAME (`<name>.py` under the registry's code dir) and
# a call-site identifier, and it arrives from __TOOL_META__ in LLM-authored code.
# Both writers join it onto a directory, where pathlib is unforgiving: `d / ".."`
# walks up, and `d / "/etc/passwd"` DISCARDS d entirely. Restricting the name to
# a Python identifier removes the whole class rather than escaping one shape of
# it, and costs nothing: a tool name has to be an identifier to be callable.
_TOOL_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Commands that mutate HOST identity/permission state. A synthesized tool runs as
# the framework's own user (no user namespace), so these take effect on the machine
# running the eval rather than inside the task environment being graded — the tool
# "succeeds", the grader sees nothing, and the host accumulates real users/groups.
# Such work belongs to a patch's sandboxed shell tool. Word-boundary matched so a
# tool merely mentioning the word in prose or a filename is not refused.
_HOST_MUTATING_RE = re.compile(
    r"\b(useradd|userdel|usermod|groupadd|groupdel|groupmod|adduser|deluser"
    r"|addgroup|delgroup|chpasswd|visudo)\b"
)
# `sudo` alone is not the signal: `sudo -n -l` only READS the current user's
# privileges, which legitimate tools do. What must be refused is sudo running a
# COMMAND. Flags that only query are listed here; anything else means escalation.
_SUDO_QUERY_FLAGS = {"-l", "--list", "-v", "--validate", "-V", "--version", "-h", "--help"}
_PRIV_LAUNCHERS = ("sudo", "doas", "pkexec")
# Commands with no side effects, used purely to test whether sudo works.
_SUDO_PROBE_COMMANDS = {"true", "false", "id", "whoami", "-l", "-v"}


def _sudo_runs_a_command(tokens: list[str]) -> bool:
    """True if a token sequence is a privilege launcher followed by a command.

    ``["sudo", "-n", "-l"]`` -> False (query only).
    ``["sudo", "useradd", ...]`` / ``["sudo", "-n", "rm", ...]`` -> True.
    """
    for i, tok in enumerate(tokens):
        if tok not in _PRIV_LAUNCHERS:
            continue
        for nxt in tokens[i + 1:]:
            if nxt in _SUDO_QUERY_FLAGS or nxt in _SUDO_PROBE_COMMANDS:
                return False        # a capability probe; nothing is changed
            if nxt.startswith("-"):
                continue            # -n / -u root / -S ... keep looking
            return True             # a bare word after sudo = the command it runs
    return False
# Bare `passwd` is NOT in the list above: reading /etc/passwd and `getent passwd`
# are legitimate and common, so the word alone must not refuse a tool. Only the
# mutating command form is matched, and only outside a path or a getent lookup.
_PASSWD_CMD_RE = re.compile(
    r"(?<![\w/.])passwd(?=\s*[\"']?\s*[,\]]|\s+[-\w])"
)
_GETENT_PASSWD_RE = re.compile(r"getent[\s\"',\[]+passwd")


def host_mutating_commands(code: str) -> list[str]:
    """Distinct host-identity-mutating command names appearing in ``code``."""
    if not isinstance(code, str):
        return []
    found = {m.group(1) for m in _HOST_MUTATING_RE.finditer(code)}
    stripped = _GETENT_PASSWD_RE.sub(" ", code)
    if _PASSWD_CMD_RE.search(stripped):
        found.add("passwd")
    if _escalates_privilege(code):
        found.add("sudo")
    return sorted(found)


def _escalates_privilege(code: str) -> bool:
    """True if ``code`` runs a command under sudo/doas/pkexec (not just queries it).

    Comments and identifiers are ignored: the check walks string literals, which is
    where a shell command actually lives. A tool that merely names a variable
    ``check_sudo`` is not escalating anything.

    Known limit: a launcher assembled at RUNTIME is invisible here, e.g.
    ``prefix = "sudo " if use_sudo else ""`` then ``f"... | {prefix}tee out"``. Static
    inspection cannot see it, which is why this is only the first of two layers —
    SynthToolRunner also puts a refusing ``sudo`` shim ahead of the worker's PATH, so
    such a call fails at execution time instead of reaching the host.
    """
    import ast

    try:
        tree = ast.parse(code)
    except SyntaxError:
        # Unparseable code cannot be vetted; be conservative only about the shell
        # form, which is what a real escalation looks like.
        return any(
            _sudo_runs_a_command(line.split())
            for line in code.splitlines()
        )
    # Only literals that are plausibly a shell command are inspected. A tool's
    # own docstring/description routinely contains prose like "checks sudo
    # privileges", and treating that as an escalation would refuse honest tools.
    def _looks_like_shell(s: str) -> bool:
        head = s.lstrip()[:400]
        if not head:
            return False
        for launcher in _PRIV_LAUNCHERS:
            idx = head.find(launcher)
            while idx != -1:
                before = head[:idx].rstrip()
                # a command starts the string, or follows a shell separator
                if not before or before[-1] in ";|&\n({":
                    return True
                idx = head.find(launcher, idx + 1)
        return False

    literals: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _looks_like_shell(node.value):
                literals.append(node.value)
        elif isinstance(node, ast.JoinedStr):  # f-string
            joined = "".join(
                v.value if isinstance(v, ast.Constant) and isinstance(v.value, str)
                else " X "
                for v in node.values
            )
            if _looks_like_shell(joined):
                literals.append(joined)
    # argv lists: ["sudo", "-n", "rm", path]
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple)):
            toks = [
                e.value if isinstance(e, ast.Constant) and isinstance(e.value, str)
                else "X"
                for e in node.elts
            ]
            if _sudo_runs_a_command(toks):
                return True
    # shell strings: "sudo rm -rf ..." possibly spanning one literal
    return any(_sudo_runs_a_command(s.split()) for s in literals)


# String literals that pin a tool to one task's files. Paths must be parameters.
_HARDCODED_PATH_RE = re.compile(
    r"^/(root|app|home|tmp|mnt|data|workspace|opt|srv|var/tmp|outputs?|inputs?|tests?|logs?)(/|$)"
)


def hardcoded_paths(code: str) -> list[str]:
    """Absolute task paths written into the code (docstrings excluded)."""
    import ast

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(
                getattr(body[0], "value", None), ast.Constant
            ):
                docstrings.add(id(body[0].value))
    found = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                and id(node) not in docstrings and _HARDCODED_PATH_RE.match(node.value.strip())):
            found.append(node.value.strip())
    return sorted(set(found))


def literal_meta(code: str) -> Optional[dict[str, Any]]:
    """``__TOOL_META__`` read without executing the code (must be a literal)."""
    import ast

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__TOOL_META__" for t in node.targets
        ):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                return None
            return value if isinstance(value, dict) else None
    return None


def static_check(code: str) -> tuple[bool, str]:
    """Checks for code that will run in the task environment, not on the host."""
    import ast

    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"
    if not any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body):
        return False, "Missing run() function"
    meta = literal_meta(code)
    if not meta:
        return False, "Missing literal __TOOL_META__ dict"
    if "name" not in meta or "description" not in meta:
        return False, "__TOOL_META__ needs name and description"
    return True, ""


def _task_env_check(seed: str):
    """static_check plus the seed environment's own code rules."""
    from ouroboros_mcp._engine.core import patch as _patch

    adapter = _patch.tool_runner(seed)

    def check(code: str) -> tuple[bool, str]:
        ok, error = static_check(code)
        if ok and adapter is not None:
            ok, error = adapter.vet(code)
        return ok, error

    return check


def valid_tool_name(name: Any) -> bool:
    """True if `name` is safe to use as a tool identifier and a file name."""
    return isinstance(name, str) and bool(_TOOL_NAME_RE.match(name))


class ToolForge:
    """Forges, tests, and registers tools from working code (post-hoc)."""

    def __init__(
        self,
        registry: Optional[ToolRegistry] = None,
        llm_client: Optional[LLMClient] = None,
    ):
        self._registry = registry or ToolRegistry()
        self._llm = llm_client or LLMClient()
        # Max self-repair cycles when a forged tool fails its sandbox test.
        self._max_repair_attempts = get_settings().manager.evolution.tool_forge.max_repair_attempts

    async def prepare_from_code(
        self,
        working_code: str,
        context: str = "",
        run_via: str = "",
    ) -> Optional[PreparedTool]:
        """Generate, repair, test, and inspect a tool without persisting it.

        Takes code the Worker already ran successfully and asks the LLM to
        abstract it into a parametrized, registrable tool (hardcoded paths ->
        inputs, add __TOOL_META__). Tests + repairs + registers. Returns the
        ToolEntry, or None on failure.
        """
        if not (working_code or "").strip():
            return None
        logger.info("Forging tool from working code (post-hoc consolidation)")
        user_prompt = (
            f"Working code that succeeded in a subtask:\n```python\n{working_code}\n```\n\n"
            f"Subtask context: {context or '(none)'}\n\n"
            "Abstract this into a reusable tool per the system instructions."
        )
        from ouroboros_mcp._engine.core import patch as _patch

        system = (
            TOOLFORGE_FROM_CODE_SYSTEM
            + (TOOLFORGE_TASK_ENV_RULES if run_via else "")
            + (_patch.get("toolforge_rules") or "")
        )
        try:
            response = await self._llm.generate(
                system_prompt=system,
                user_prompt=user_prompt,
                phase="toolforge.forge_from_code",
            )
        except Exception as e:
            logger.warning(f"forge_from_code generation failed: {e}")
            return None
        code = self._clean_code(response.content)

        check = (lambda candidate: self.check_code(candidate, run_via)) if run_via else self._test_code
        success, error = check(code)
        if not success and self._max_repair_attempts > 0:
            logger.info(f"Forged tool test failed, attempting repair: {error[:100]}")
            code = await self._repair(code, error)
            success, error = check(code)
        if not success:
            logger.warning(f"forge_from_code failed after repair: {error[:200]}")
            return None
        paths = hardcoded_paths(code)
        if paths:
            logger.info(f"Rejecting forged tool: hardcoded task paths {paths[:3]}")
            return None

        prepared = self._prepare_tool(
            code,
            fallback_description="tool forged from working subtask code",
            tags=["forged", "from-code"],
        )
        if prepared is None:
            return None
        existing = self._registry.get(prepared.entry.name)
        if existing is not None and getattr(existing, "provenance", "evolved") == "base":
            logger.info(f"Rejecting forged tool '{prepared.entry.name}': name of a seed tool")
            return None
        if run_via:
            prepared = PreparedTool(
                code=prepared.code,
                entry=prepared.entry.model_copy(update={"run_via": run_via}),
                target_revision=prepared.target_revision,
            )
        return prepared

    async def forge_from_code(
        self,
        working_code: str,
        context: str = "",
    ) -> Optional[ToolEntry]:
        """Backward-compatible prepare-and-apply forge wrapper."""
        prepared = await self.prepare_from_code(working_code, context)
        if prepared is None:
            return None
        result = await self._registry.apply_prepared_tool(prepared)
        return result.value

    def register_from_code(
        self, code: str, fallback_description: str, tags: list[str]
    ) -> Optional[ToolEntry]:
        """Public seam: extract __TOOL_META__, persist code, register the tool.

        Lets asset-lifecycle callers register amended/forged code without
        reaching into the private ``_register_from_code``. Returns None if
        metadata extraction fails.
        """
        return self._register_from_code(code, fallback_description, tags)

    def prepare_amended_code(
        self,
        code: str,
        source: ToolEntry,
        tags: list[str],
    ) -> Optional[PreparedTool]:
        """Inspect already-sandboxed amended code without persisting it."""
        from ouroboros_mcp._engine.runtime.asset_writes import PreparedRevision

        prepared = self._prepare_tool(code, source.description, tags)
        if prepared is None:
            return None
        requested_name = prepared.entry.name
        if requested_name == source.name or self._registry.get(requested_name) is not None:
            stem = f"{source.name}_evolved"
            target_name = stem
            suffix = 2
            while self._registry.get(target_name) is not None:
                target_name = f"{stem}_{suffix}"
                suffix += 1
            entry = prepared.entry.model_copy(update={"name": target_name})
        else:
            entry = prepared.entry
        entry = entry.model_copy(update={"run_via": source.run_via})
        target = self._registry.get(entry.name)
        return PreparedTool(
            code=prepared.code,
            entry=entry,
            target_revision=PreparedRevision.capture(self._registry.content_view(target)),
            source_name=source.name,
            source_revision=PreparedRevision.capture(self._registry.content_view(source)),
            source_disposition="preserve",
        )

    def test_code(self, code: str) -> tuple[bool, str]:
        """Public seam: test tool code in an isolated subprocess.

        Lets asset-lifecycle callers validate amended/forged code without
        reaching into the private ``_test_code``. Returns (success, error).
        """
        return self._test_code(code)

    def check_code(self, code: str, run_via: str = "") -> tuple[bool, str]:
        """Validate imports/metadata locally, or syntax and the task adapter."""
        if run_via:
            from ouroboros_mcp._engine.core import patch as _patch
            if _patch.tool_runner(run_via) is None:
                return False, f"No code validation adapter for {run_via}"
            return _task_env_check(run_via)(code)
        return self._test_code(code)

    def _register_from_code(
        self, code: str, fallback_description: str, tags: list[str]
    ) -> Optional[ToolEntry]:
        """Extract __TOOL_META__, persist the code file, and register the tool.

        Used by forge_from_code(). Returns None if metadata extraction fails.
        """
        prepared = self._prepare_tool(code, fallback_description, tags)
        if prepared is None:
            return None
        code_path = self._registry.get_code_dir() / f"{prepared.entry.name}.py"
        code_path.write_text(code)
        entry = prepared.entry.model_copy(update={"code_path": str(code_path)})
        self._registry.register(entry)
        logger.info(f"Registered tool: {entry.name} (tags={tags})")
        return entry

    def _prepare_tool(
        self, code: str, fallback_description: str, tags: list[str]
    ) -> Optional[PreparedTool]:
        """Extract metadata and construct a prepared tool without file writes."""
        from ouroboros_mcp._engine.runtime.asset_writes import PreparedRevision

        meta = self._extract_meta(code)
        if not meta:
            logger.warning("Failed to extract __TOOL_META__ from generated code")
            return None
        tool_id = str(uuid.uuid4())[:8]
        tool_name = meta.get("name", f"tool_{tool_id}")
        # ONE gate for both writers: tool_registry.apply_prepared_tool and
        # _register_from_code below each build `<code_dir>/<name>.py` from this
        # name. Rejecting here, rather than sanitising, keeps the registered name
        # identical to the one the generated code declares — a silently rewritten
        # name would not match how the tool refers to itself.
        if not valid_tool_name(tool_name):
            logger.warning(
                "Rejecting forged tool: __TOOL_META__['name']=%r is not a valid "
                "tool name (must match %s). The name becomes a file path, so "
                "traversal and absolute-path forms are refused.",
                tool_name, _TOOL_NAME_RE.pattern,
            )
            return None
        offenders = host_mutating_commands(code)
        if offenders:
            logger.warning(
                "Rejecting forged tool %r: its code runs host-mutating command(s) %s. "
                "Synthesized tools execute as this process's user with no user "
                "namespace, so these change the HOST rather than the graded task "
                "environment. Route system-state changes through the dataset's "
                "sandboxed shell tool instead.",
                tool_name, offenders,
            )
            return None
        current = self._registry.get(tool_name)
        entry = ToolEntry(
            id=tool_id,
            name=tool_name,
            description=meta.get("description", fallback_description),
            source=ToolSource.SYNTHESIZED,
            provenance="evolved",
            input_schema=meta.get("input_schema", {}),
            output_schema=meta.get("output_schema", {}),
            dependencies=meta.get("dependencies", []),
            tags=tags,
        )
        return PreparedTool(
            code=code,
            entry=entry,
            target_revision=PreparedRevision.capture(self._registry.content_view(current)),
        )

    async def _repair(self, code: str, error: str) -> str:
        """Attempt to repair broken tool code."""
        prompt = TOOLFORGE_REPAIR_SYSTEM.format(code=code, error=error)
        response = await self._llm.generate(
            system_prompt="Fix the Python code.",
            user_prompt=prompt,
            phase="toolforge.repair",
        )
        return self._clean_code(response.content)

    def _test_code(self, code: str) -> tuple[bool, str]:
        """Test tool code in an isolated subprocess.

        Returns (success, error_message).
        """
        # Write to temp file and try to import it. The triple-quote escaping must
        # be computed OUTSIDE the f-string expression (Python 3.11 forbids
        # backslashes inside f-string expression parts).
        escaped_code = code.replace("'''", "\\'\\'\\'")
        test_script = f"""
import sys
import importlib.util

# Write the tool code to a temp module
code = '''{escaped_code}'''

import tempfile, os
tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False)
tmp.write(code)
tmp.close()

try:
    spec = importlib.util.spec_from_file_location("test_tool", tmp.name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Check required attributes
    assert hasattr(mod, '__TOOL_META__'), "Missing __TOOL_META__"
    assert hasattr(mod, 'run'), "Missing run() function"
    meta = mod.__TOOL_META__
    assert 'name' in meta, "Missing 'name' in __TOOL_META__"
    assert 'description' in meta, "Missing 'description' in __TOOL_META__"
    print("OK")
except Exception as e:
    print(f"FAIL: {{e}}")
    sys.exit(1)
finally:
    os.unlink(tmp.name)
"""
        try:
            result = subprocess.run(
                [sys.executable, "-c", test_script],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode == 0 and "OK" in result.stdout:
                return True, ""
            error = result.stderr or result.stdout
            return False, error.strip()
        except subprocess.TimeoutExpired:
            return False, "Timeout: tool code took too long to load"
        except Exception as e:
            return False, str(e)

    def _extract_meta(self, code: str) -> Optional[dict[str, Any]]:
        """Extract __TOOL_META__ (literal first; exec only as a host-tool fallback)."""
        meta = literal_meta(code)
        if meta is not None:
            return meta
        try:
            # Use exec in isolated namespace
            namespace: dict[str, Any] = {}
            exec(code, namespace)
            return namespace.get("__TOOL_META__")
        except Exception as e:
            logger.warning(f"Failed to exec code for meta extraction: {e}")
            return None

    def _clean_code(self, raw: str) -> str:
        """Remove markdown fences and leading/trailing whitespace."""
        code = raw.strip()
        if code.startswith("```python"):
            code = code[len("```python"):]
        elif code.startswith("```"):
            code = code[3:]
        if code.endswith("```"):
            code = code[:-3]
        return code.strip()

"""BuiltinTools — the engine-native tool implementations, behind one seam.

The Executor owns the LLM tool-call *loop*; this module owns the *bodies* of the
builtin tools (python_executor, web_search, web_fetch, pip_install, file_read,
file_write, view_images, search_memory). Splitting them out lets the loop be
tested without live HTTP / subprocess / filesystem, and concentrates all builtin
tool I/O in one module.

Interface (small):
    tools = BuiltinTools(sandbox, web_search_count=..., ...)
    tools.set_work_dir(path)              # confines file ops + temp to one dir
    tools.handles(name) -> bool           # is this a builtin?
    await tools.execute(name, tool_input, search_memory=cb) -> ToolResult

`execute` never raises for a known builtin — failures come back as a ToolResult
with success=False and a human-readable message, exactly as before.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

from ouroboros.core.sandbox import Sandbox
from ouroboros.core.schemas import ToolResult

logger = logging.getLogger(__name__)


class BuiltinTools:
    """Engine-native tool bodies, dispatched by name."""

    NAMES = frozenset(
        {
            "python_executor",
            "web_search",
            "web_fetch",
            "pip_install",
            "file_read",
            "file_write",
            "view_images",
            "search_memory",
        }
    )

    def __init__(
        self,
        sandbox: Sandbox,
        *,
        work_dir: Optional[Path] = None,
        web_search_count: int = 5,
        web_search_timeout: int = 10,
        web_fetch_timeout: int = 15,
        web_fetch_chars: int = 8000,
        file_read_chars: int = 20000,
        pip_install_timeout: int = 120,
    ) -> None:
        self._sandbox = sandbox
        self._work_dir: Path = Path(work_dir) if work_dir is not None else sandbox.work_dir
        self._web_search_count = web_search_count
        self._web_search_timeout = web_search_timeout
        self._web_fetch_timeout = web_fetch_timeout
        self._web_fetch_chars = web_fetch_chars
        self._file_read_chars = file_read_chars
        self._pip_install_timeout = pip_install_timeout

    def handles(self, name: str) -> bool:
        """True if `name` is a builtin this module can execute."""
        return name in self.NAMES

    def set_work_dir(self, work_dir: str | Path) -> Path:
        """Pin the working directory for file ops and tool temp."""
        self._work_dir = Path(work_dir).expanduser()
        return self._work_dir

    def _write_roots(self) -> list[Path]:
        """Directories `file_write` may write into.

        The per-task work_dir, the sandbox cache root (work_dir's parent, plus
        pkg_dir and the rootfs caches), and /tmp — which is also what the sandbox
        itself uses for scratch, so this is not narrower than what the agent's own
        python_executor code can reach.
        """
        roots = [self._work_dir]
        cache_root = getattr(self._sandbox, "cache_root", None)
        if cache_root is not None:
            roots.append(Path(cache_root))
        roots.append(Path(tempfile.gettempdir()))
        out: list[Path] = []
        for r in roots:
            try:
                out.append(Path(r).expanduser().resolve())
            except OSError:
                continue
        return out

    @staticmethod
    def _within(path: Path, root: Path) -> bool:
        return path == root or str(path).startswith(str(root) + os.sep)

    def _resolve_path(self, path: str) -> Path:
        """Resolve a possibly-relative path against the work_dir.

        Absolute paths are returned as given; relative paths land inside the
        per-task cache. Containment is NOT decided here, because read and write
        answer it differently — see _resolve_read_path / _resolve_write_path.
        """
        p = Path(path).expanduser()
        if p.is_absolute():
            return p
        return self._work_dir / p

    def _resolve_read_path(self, path: str) -> Path:
        """Resolve a path for reading, warning when it leaves the sandbox roots.

        Warn rather than refuse. Absolute reads outside those roots have
        legitimate uses that a run depends on — the configured dataset roots
        (measured: 5 dataset reads plus 104k dataset image paths through
        view_images), task packages, and the injected /skills tree — and their
        locations are deployment-specific, so a whitelist here would break real
        runs. The warning exists so an out-of-bounds read is visible in the log
        instead of silent; tighten it only once the read roots are declared.
        """
        p = self._resolve_path(path)
        try:
            resolved = p.resolve()
        except OSError:
            return p
        if not any(self._within(resolved, r) for r in self._write_roots()):
            logger.warning(
                "file_read outside the sandbox roots: %s (work_dir=%s). Allowed "
                "for now because dataset/task paths legitimately live outside.",
                resolved, self._work_dir,
            )
        return p

    def _resolve_write_path(self, path: str) -> Path:
        """Resolve a path for writing, refusing anything outside the write roots.

        Unlike reads, an absolute WRITE outside the sandbox had no legitimate
        caller: across 8501 recorded trajectories every absolute file_write that
        succeeded outside the work_dir wrote to the HOST rather than the sandbox
        the agent believed it was in (measured: /reports/report*.txt,
        /config_status.txt, /validator.sh, /root/output/*). Those are
        os_interaction tasks whose ground truth inspects the SANDBOX, so the write
        both polluted the host and could not score — and the same door reaches
        framework source, .env and the evolved assets under .sea/.

        Raises ValueError; the caller turns it into a failed ToolResult.
        """
        p = self._resolve_path(path)
        try:
            resolved = p.resolve()
        except OSError:
            resolved = p
        roots = self._write_roots()
        if not any(self._within(resolved, r) for r in roots):
            logger.warning(
                "Refusing file_write outside the sandbox: %s (allowed roots: %s)",
                resolved, [str(r) for r in roots],
            )
            raise ValueError(
                f"path is outside the sandbox working area: {path}. Write to a "
                f"relative path (lands in {self._work_dir}) or under "
                f"{self._work_dir}. To change files inside a task environment, "
                f"use that environment's own shell tool."
            )
        return p

    async def execute(
        self,
        name: str,
        tool_input: dict[str, Any],
        search_memory: Optional[Callable[[str, list], Any]] = None,
    ) -> ToolResult:
        """Dispatch a builtin by name. Assumes handles(name) is True."""
        if name == "python_executor":
            return await self._exec_python(tool_input)
        elif name == "web_search":
            return await self._exec_web_search(tool_input)
        elif name == "web_fetch":
            return await self._exec_web_fetch(tool_input)
        elif name == "pip_install":
            return await self._exec_pip_install(tool_input)
        elif name == "file_read":
            return await self._exec_file_read(tool_input)
        elif name == "file_write":
            return await self._exec_file_write(tool_input)
        elif name == "view_images":
            return await self._exec_view_images(tool_input)
        elif name == "search_memory":
            return await self._exec_search_memory(tool_input, search_memory)
        return ToolResult(output=f"Error: '{name}' is not a builtin tool", success=False)

    # -------------------------------------------------------------------------
    # Builtin tool implementations
    # -------------------------------------------------------------------------

    async def _exec_python(self, tool_input: dict[str, Any]) -> ToolResult:
        """Execute Python code in sandbox."""
        code = tool_input.get("code", "")
        result = await self._sandbox.execute(code)
        return ToolResult(
            output=result.output if hasattr(result, "output") else str(result),
            success=result.success if hasattr(result, "success") else True,
        )

    async def _exec_web_search(self, tool_input: dict[str, Any]) -> ToolResult:
        """Execute web search: Brave (primary) → SerpAPI → DuckDuckGo (keyless fallback).

        All HTTP calls are offloaded to a thread via asyncio.to_thread so they
        never block the event loop (critical when max_parallel_tasks > 1).
        """
        import os
        query = tool_input.get("query", "")
        if not query:
            return ToolResult(output="Error: 'query' is required", success=False)

        # --- Tier 1: Brave Search ---
        brave_key = os.environ.get("BRAVE_SEARCH_KEY", "")
        if brave_key:
            try:
                result = await asyncio.to_thread(
                    self._sync_brave_search, query, brave_key
                )
                if result is not None:
                    return result
                logger.warning("Brave Search returned no usable result, trying fallbacks")
            except Exception as e:
                logger.warning(f"Brave Search failed: {e}, trying fallbacks")

        # --- Tier 2: SerpAPI ---
        serp_key = os.environ.get("SERP_API_KEY", "")
        if serp_key:
            try:
                result = await asyncio.to_thread(
                    self._sync_serp_search, query, serp_key
                )
                if result is not None:
                    return result
                logger.warning("SerpAPI returned no usable result, trying DuckDuckGo fallback")
            except Exception as e:
                logger.warning(f"SerpAPI failed: {e}, trying DuckDuckGo fallback")

        # --- Tier 3: DuckDuckGo HTML scrape (keyless, last resort) ---
        return await self._exec_web_search_duckduckgo(query)

    def _sync_brave_search(self, query: str, api_key: str) -> Optional[ToolResult]:
        """Synchronous Brave Search call (run inside asyncio.to_thread)."""
        import requests
        resp = requests.get(
            "https://api.search.brave.com/res/v1/web/search",
            params={"q": query, "count": self._web_search_count},
            headers={"X-Subscription-Token": api_key, "Accept": "application/json"},
            timeout=self._web_search_timeout,
        )
        if resp.status_code == 200:
            data = resp.json()
            results = data.get("web", {}).get("results", [])
            lines = []
            for r in results[:self._web_search_count]:
                lines.append(f"{r.get('title', '')}\n  {r.get('description', '')}\n  URL: {r.get('url', '')}")
            output = "\n\n".join(lines) if lines else "No results found."
            return ToolResult(output=output, success=True)
        return None

    def _sync_serp_search(self, query: str, api_key: str) -> Optional[ToolResult]:
        """Synchronous SerpAPI call (run inside asyncio.to_thread)."""
        import requests
        resp = requests.get(
            "https://serpapi.com/search",
            params={"q": query, "api_key": api_key, "num": self._web_search_count},
            timeout=self._web_search_timeout,
        )
        if resp.status_code == 200:
            data = resp.json()
            results = data.get("organic_results", [])
            lines = []
            for r in results[:self._web_search_count]:
                lines.append(f"{r.get('title', '')}\n  {r.get('snippet', '')}\n  URL: {r.get('link', '')}")
            output = "\n\n".join(lines) if lines else "No results found."
            return ToolResult(output=output, success=True)
        return None

    async def _exec_web_search_duckduckgo(self, query: str) -> ToolResult:
        """DuckDuckGo HTML fallback — no API key needed.

        Offloaded to a thread so the synchronous requests + BeautifulSoup
        parsing never blocks the event loop.
        """
        try:
            import requests  # noqa: F401
            from bs4 import BeautifulSoup  # noqa: F401
        except ImportError:
            return ToolResult(
                output="Error: All search backends failed (Brave/SerpAPI unavailable, "
                       "and bs4 not installed for DuckDuckGo fallback).",
                success=False,
            )
        try:
            return await asyncio.to_thread(self._sync_duckduckgo_search, query)
        except Exception as e:
            return ToolResult(
                output=f"Error: DuckDuckGo fallback failed: {e}",
                success=False,
            )

    def _sync_duckduckgo_search(self, query: str) -> ToolResult:
        """Synchronous DuckDuckGo HTML scrape (run inside asyncio.to_thread)."""
        import urllib.parse

        import requests
        from bs4 import BeautifulSoup

        encoded = urllib.parse.quote_plus(query)
        resp = requests.get(
            f"https://duckduckgo.com/html/?q={encoded}",
            headers={"User-Agent": "Ouroboros-Agent/1.0"},
            timeout=self._web_search_timeout,
        )
        if resp.status_code != 200:
            return ToolResult(
                output=f"Error: DuckDuckGo returned HTTP {resp.status_code}",
                success=False,
            )
        soup = BeautifulSoup(resp.text, "html.parser")
        results = []
        for a_tag in soup.select("a.result__a")[:self._web_search_count]:
            title = a_tag.get_text(strip=True)
            href = a_tag.get("href", "")
            snippet_el = a_tag.find_parent("div")
            snippet = ""
            if snippet_el:
                sn = snippet_el.select_one(".result__snippet")
                if sn:
                    snippet = sn.get_text(strip=True)
            results.append(f"{title}\n  {snippet}\n  URL: {href}")
        if not results:
            return ToolResult(output="No results found.", success=True)
        return ToolResult(
            output="\n\n".join(results), success=True
        )

    async def _exec_web_fetch(self, tool_input: dict[str, Any]) -> ToolResult:
        """Fetch content from a URL (offloaded to a thread, no event-loop block)."""
        url = tool_input.get("url", "")
        if not url:
            return ToolResult(output="Error: 'url' is required", success=False)

        try:
            output = await asyncio.to_thread(
                self._sync_web_fetch, url, self._web_fetch_chars, self._web_fetch_timeout
            )
            return ToolResult(output=output, success=bool(output and "Error" not in output))
        except Exception as e:
            return ToolResult(output=f"Error fetching URL: {e}", success=False)

    @staticmethod
    def _sync_web_fetch(url: str, limit: int, timeout: int) -> str:
        """Synchronous URL fetch (run inside asyncio.to_thread)."""
        import requests
        resp = requests.get(url, timeout=timeout, headers={"User-Agent": "Ouroboros-Agent/1.0"})
        resp.raise_for_status()
        return resp.text[:limit]

    async def _exec_pip_install(self, tool_input: dict[str, Any]) -> ToolResult:
        """Install a Python package into the sandbox's isolated pkg dir.

        Installs go to Sandbox.pkg_dir (via PIP_TARGET), NOT the base env, so the
        agent can never downgrade the framework's core deps. That dir is on the
        sandbox subprocess PYTHONPATH but never the main process path.
        """
        package = tool_input.get("package", "")
        if not package:
            return ToolResult(output="Error: 'package' is required", success=False)

        try:
            import os
            env = os.environ.copy()
            self._sandbox._apply_pip_isolation(env)
            result = subprocess.run(
                [sys.executable, "-m", "pip", "install", package, "-q"],
                capture_output=True,
                text=True,
                timeout=self._pip_install_timeout,
                env=env,
            )
            if result.returncode == 0:
                return ToolResult(output=f"Successfully installed {package}", success=True)
            return ToolResult(output=f"Failed to install {package}: {result.stderr}", success=False)
        except Exception as e:
            return ToolResult(output=f"Error: {e}", success=False)

    async def _exec_file_read(self, tool_input: dict[str, Any]) -> ToolResult:
        """Read a file."""
        path = tool_input.get("path", "")
        if not path:
            return ToolResult(output="Error: 'path' is required", success=False)

        try:
            content = self._resolve_read_path(path).read_text()
            if len(content) > self._file_read_chars:
                content = content[:self._file_read_chars] + "\n... [truncated]"
            return ToolResult(output=content, success=True)
        except Exception as e:
            return ToolResult(output=f"Error reading file: {e}", success=False)

    async def _exec_file_write(self, tool_input: dict[str, Any]) -> ToolResult:
        """Write content to a file."""
        path = tool_input.get("path", "")
        content = tool_input.get("content", "")
        if not path:
            return ToolResult(output="Error: 'path' is required", success=False)

        try:
            p = self._resolve_write_path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content)
            return ToolResult(output=f"Written {len(content)} bytes to {p}", success=True)
        except Exception as e:
            return ToolResult(output=f"Error writing file: {e}", success=False)

    async def _exec_view_images(self, tool_input: dict[str, Any]) -> ToolResult:
        """Stitch the given images into one sheet and surface it TO THE MODEL.

        Composes the requested images into a single contact sheet, base64-encodes
        it, and returns it on ToolResult.image_data_urls so the Executor loop can
        inject it as an image_url block (the message channel is text-only by
        default). Agent only supplies paths.
        """
        paths = tool_input.get("paths", [])
        # Some local models (Qwen3.5 via the qwen3_coder tool parser) serialize an
        # array argument as a STRING LITERAL, e.g. paths="['/a.jpg', '/b.jpg']",
        # instead of a real JSON list. Without this, the whole literal is treated
        # as ONE path, gets joined onto work_dir, and always 404s ("none of the
        # given image paths exist"). Recover the intended list here.
        if isinstance(paths, str):
            s = paths.strip()
            if s[:1] in ("[", "("):
                import ast
                try:
                    parsed = ast.literal_eval(s)
                    paths = list(parsed) if isinstance(parsed, (list, tuple)) else [s]
                except (ValueError, SyntaxError):
                    paths = [s]
            else:
                paths = [paths]
        # Flatten one level in case an element is itself a stringified list.
        if isinstance(paths, list):
            paths = [str(p) for p in paths]
        if not paths or not isinstance(paths, list):
            return ToolResult(output="Error: 'paths' must be a non-empty list of image paths", success=False)
        existing = []
        missing = []
        for path in paths:
            try:
                resolved = self._resolve_path(str(path))
                if resolved.exists():
                    existing.append(resolved)
                else:
                    missing.append(str(resolved))
            except OSError as exc:
                missing.append(f"{path}: {exc}")
        if not existing:
            return ToolResult(
                output=f"Error: no accessible images at the given paths: {missing}", success=False
            )
        try:
            data_url, used = self._compose_image_sheet(existing)
        except Exception as e:
            return ToolResult(output=f"Error composing image sheet: {e}", success=False)
        note = f"Presented {used} image(s) for you to view directly below."
        if missing:
            note += f" Skipped {len(missing)} missing or inaccessible path(s)."
        return ToolResult(output=note, success=True, image_data_urls=[data_url])

    async def _exec_search_memory(
        self,
        tool_input: dict[str, Any],
        search_memory: Optional[Callable[[str, list], Any]],
    ) -> ToolResult:
        """Search the agent's own accumulated lessons (memory) on demand.

        Routes to the Manager's hybrid recall + relevance gate via the
        `search_memory` callback. The returned text comes STRICTLY from stored
        memories. Never raises: a missing callback or any failure returns a benign
        "no relevant lessons" result.
        """
        if search_memory is None:
            return ToolResult(
                output="No memory search available in this context.", success=True
            )
        query = str(tool_input.get("query", "") or "").strip()
        keywords = tool_input.get("keywords", []) or []
        if isinstance(keywords, str):
            keywords = [keywords]
        if not isinstance(keywords, list):
            keywords = []
        keywords = [str(k).strip() for k in keywords if str(k).strip()]
        if not query and not keywords:
            return ToolResult(
                output="Error: provide a 'query' and/or 'keywords' to search memory.",
                success=False,
            )
        try:
            result_text = await search_memory(query, keywords)
        except Exception as e:
            logger.warning(f"search_memory callback failed: {e}")
            return ToolResult(
                output="No relevant lessons found (memory search unavailable).",
                success=True,
            )
        text = (result_text or "").strip()
        if not text:
            text = "No relevant lessons found for this query."
        return ToolResult(output=text, success=True)

    def _compose_image_sheet(self, paths: list[Path]) -> tuple[str, int]:
        """Compose images into one JPEG contact sheet -> (data_url, count).

        Single image: re-encoded as-is (bounded). Multiple: a labelled grid so
        the model gets one coherent view. Bounds the longest side so the base64
        payload stays reasonable for the API.
        """
        import base64
        import io
        import math
        from PIL import Image, ImageDraw

        max_side = 1400          # cap final sheet's longest side (token/payload guard)
        thumb_w = 360            # per-cell thumbnail width
        label_h = 18
        pad = 6
        imgs = []
        for p in paths:
            try:
                im = Image.open(p).convert("RGB")
                imgs.append((p.name, im))
            except Exception:
                continue
        if not imgs:
            raise RuntimeError("no readable images among given paths")

        if len(imgs) == 1:
            im = imgs[0][1]
            w, h = im.size
            scale = min(1.0, max_side / max(w, h))
            if scale < 1.0:
                im = im.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
            sheet = im
        else:
            cols = min(len(imgs), 3)
            rows = math.ceil(len(imgs) / cols)
            thumbs = []
            for name, im in imgs:
                w, h = im.size
                th = max(1, int(h * thumb_w / w))
                thumbs.append((name, im.resize((thumb_w, th), Image.LANCZOS)))
            cell_h = max(t.height for _, t in thumbs) + label_h
            sheet_w = cols * thumb_w + (cols + 1) * pad
            sheet_h = rows * cell_h + (rows + 1) * pad
            sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
            draw = ImageDraw.Draw(sheet)
            for idx, (name, t) in enumerate(thumbs):
                r, c = divmod(idx, cols)
                x = pad + c * (thumb_w + pad)
                y = pad + r * (cell_h + pad)
                sheet.paste(t, (x, y))
                draw.text((x + 2, y + t.height + 3), name, fill="black")
            sw, sh = sheet.size
            scale = min(1.0, max_side / max(sw, sh))
            if scale < 1.0:
                sheet = sheet.resize((int(sw * scale), int(sh * scale)), Image.LANCZOS)

        buf = io.BytesIO()
        sheet.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}", len(imgs)

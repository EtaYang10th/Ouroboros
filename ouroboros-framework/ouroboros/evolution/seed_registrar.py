"""SeedRegistrar - pre-register human-provided seed assets (cold-start priors).

Before any task runs, it registers seed tools / skills / memory from the
``base_SOP/`` directory into the live ToolRegistry / SkillPacker / MemoryVault.
Seeds coexist with runtime-evolved assets and are tagged ``provenance=base``.

- General mechanism, not a per-task patch: loads reusable seed
  capabilities/knowledge; never injects task-specific fallbacks or prompts.
- Seeds are subject to the same Judge-driven lifecycle as evolved assets.
- Idempotent: a marker file records that seeds were loaded; ``--reset`` wipes
  the state dir so a fresh pool reloads seeds.

Long memory documents are split by :mod:`ouroboros.core.md_chunker` into coherent
sections and embedded per section (chunked RAG, not whole-file vectors). Chunk ids
are derived from the chunk INDEX, so the chunker must stay deterministic: a change
that re-numbers chunks orphans the ones already in the pool.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import uuid
from pathlib import Path
from typing import Any, Optional

from ouroboros.core.clock import now_iso
from ouroboros.core.config import get_settings
from ouroboros.core.md_chunker import chunk_markdown
from ouroboros.core.schemas import Memory, MemoryType, MemoryUsageMode, Provenance
from ouroboros.evolution.memory_vault import MemoryVault
from ouroboros.evolution.skill_packer import SkillPacker
from ouroboros.evolution.tool_registry import ToolEntry, ToolRegistry, ToolSource

logger = logging.getLogger(__name__)

# Stable namespace so deterministic seed IDs (uuid5) are reproducible across
# runs — re-registering a seed memory upserts the same point instead of dupes.
_SEED_NS = uuid.UUID("5ea5eed0-0000-4000-8000-000000000000")

MARKER_FILENAME = "seed_registered.json"
SUPPRESSED_FILENAME = "suppressed.json"

# Builtin native tools are structural engine capabilities dispatched directly by
# the engine; most cannot be suppressed. web_search is the exception (a
# google_search seed tool supersedes it), so a human may retire it via the
# suppression manifest.
_UNSUPPRESSIBLE_TOOLS = frozenset({
    "python_executor", "web_fetch",
    "pip_install", "file_read", "file_write", "view_images",
})


class SeedRegistrar:
    """Loads seed tools / skills / memory from base_SOP/ into the live pools."""

    def __init__(
        self,
        tool_registry: ToolRegistry,
        skill_packer: Optional[SkillPacker] = None,
        memory_vault: Optional[MemoryVault] = None,
        base_dir: Optional[str] = None,
        state_dir: Optional[str] = None,
    ):
        settings = get_settings()
        self._cfg = settings.base_sop
        self._registry = tool_registry
        self._skill_packer = skill_packer
        self._memory_vault = memory_vault

        # Resolve base_SOP dir (relative to framework root when not absolute).
        raw = base_dir or self._cfg.dir
        base_path = Path(raw).expanduser()
        if not base_path.is_absolute():
            # config.py lives at <root>/ouroboros/core/config.py; framework root is parents[2].
            framework_root = Path(__file__).resolve().parents[2]
            base_path = framework_root / raw
        self._base_dir = base_path

        # Marker lives in the runtime state dir so it is wiped on --reset. It is
        # keyed to the specific base_dir: the core base_SOP/ and a domain patch's
        # seed dir are registered by SEPARATE SeedRegistrar instances and must
        # each get their OWN marker, or the second would be skipped as "already
        # registered". A short stable hash of the resolved base_dir disambiguates
        # them; the default (core) dir keeps the historical bare filename so
        # existing pools/markers remain valid.
        state = Path(state_dir).expanduser() if state_dir else (self._base_dir.parent / ".sea")
        state.mkdir(parents=True, exist_ok=True)
        default_dir = (Path(__file__).resolve().parents[2] / self._cfg.dir).resolve()
        if self._base_dir.resolve() == default_dir:
            self._marker_path = state / MARKER_FILENAME
        else:
            import hashlib
            slug = hashlib.sha1(str(self._base_dir.resolve()).encode()).hexdigest()[:8]
            self._marker_path = state / f"seed_registered_{slug}.json"

        # Suppression manifest (base_SOP/suppressed.json): names of base assets
        # to NOT register and to actively remove from a warm pool. Loaded once.
        self._suppressed = self._load_suppression_manifest()
        # Publish to the process-wide set so sibling registrars (core + patch)
        # honour each other's suppressions instead of resurrecting them.
        SeedRegistrar._globally_suppressed_tools |= self._suppressed["tools"]

    def _load_suppression_manifest(self) -> dict[str, set[str]]:
        """Load base_SOP/suppressed.json -> {tools, skills, memory} name sets.

        Missing/invalid file => empty suppression (no-op). Builtin native tools
        are stripped from the tool set (they cannot be suppressed). Never raises.
        """
        empty = {"tools": set(), "skills": set(), "memory": set()}
        manifest_path = self._base_dir / SUPPRESSED_FILENAME
        if not manifest_path.is_file():
            return empty
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            logger.warning(f"SeedRegistrar: bad {SUPPRESSED_FILENAME}: {e}; no suppression")
            return empty
        if not isinstance(data, dict):
            return empty

        def _names(key: str) -> set[str]:
            vals = data.get(key, [])
            return {str(v).strip() for v in vals if str(v).strip()} if isinstance(vals, list) else set()

        tools = _names("tools")
        blocked_builtins = tools & _UNSUPPRESSIBLE_TOOLS
        if blocked_builtins:
            logger.warning(
                f"SeedRegistrar: ignoring suppression of builtin native tool(s) "
                f"{sorted(blocked_builtins)} (structural engine capabilities)"
            )
        result = {
            "tools": tools - _UNSUPPRESSIBLE_TOOLS,
            "skills": _names("skills"),
            "memory": _names("memory"),
        }
        if any(result.values()):
            logger.info(
                f"SeedRegistrar: suppression manifest active — "
                f"tools={sorted(result['tools'])}, skills={sorted(result['skills'])}, "
                f"memory={sorted(result['memory'])}"
            )
        return result

    # ------------------------------------------------------------------
    # Public entrypoint
    # ------------------------------------------------------------------
    async def register_all(self, force: bool = False) -> dict[str, Any]:
        """Register all seed assets. Idempotent unless ``force=True``.

        Returns a small report dict for logging/snapshotting.
        """
        if not self._cfg.enabled:
            logger.info("SeedRegistrar: base_sop disabled in config; skipping.")
            return {"skipped": "disabled"}

        if not self._base_dir.is_dir():
            logger.warning(f"SeedRegistrar: base_SOP dir not found: {self._base_dir}")
            return {"skipped": "no_base_dir", "path": str(self._base_dir)}

        # Always enforce the suppression manifest, even when registration is
        # skipped via the marker (a warm pool may still hold now-suppressed assets).
        suppression_report = await self._enforce_suppression()

        # Always heal stale code_paths too: a warm pool may hold a seed tool whose
        # spec file moved since it was registered. This runs even on the marker
        # short-circuit below, so a moved tool recovers without a full --reset.
        healed_paths = self._heal_tool_code_paths()

        if not force and self._marker_path.exists():
            logger.info("SeedRegistrar: seeds already registered (marker present); skipping.")
            # The marker says "registered once", NOT "still present". A seed tool
            # can disappear from the warm pool entirely (see core/store_file.py for
            # how a concurrent full-table overwrite does it), and neither
            # _heal_tool_code_paths (fixes a stale path on an EXISTING entry) nor
            # prune_dead_seed_tools (removes a dead entry) covers that. Re-register
            # anything this base_dir ships that is no longer in the pool.
            restored = self._restore_missing_seed_tools()
            try:
                return {
                    "skipped": "already_registered",
                    "suppressed": suppression_report,
                    "healed_code_paths": healed_paths,
                    "restored_missing_tools": restored,
                    **json.loads(self._marker_path.read_text()),
                }
            except Exception:  # noqa: BLE001
                return {
                    "skipped": "already_registered",
                    "suppressed": suppression_report,
                    "healed_code_paths": healed_paths,
                    "restored_missing_tools": restored,
                }

        report = {
            "tools": self._register_tools(),
            "skills": self._register_skills(),
            "memory": await self._register_memory(),
            "suppressed": suppression_report,
        }
        self._write_marker(report)
        logger.info(
            "SeedRegistrar: registered seeds — "
            f"tools={report['tools']['registered']}, "
            f"skills={report['skills']['registered']}, "
            f"memory_chunks={report['memory']['chunks']}"
        )
        return report

    async def sync_tools_skills(self) -> dict[str, Any]:
        """Synchronize non-memory seed assets regardless of the marker.

        Used by dashboard/check paths that refresh the Tool/Skill pool from
        base_SOP without loading embeddings or touching Qdrant. Memory is
        deliberately not registered here.
        """
        if not self._cfg.enabled:
            return {"skipped": "disabled"}
        if not self._base_dir.is_dir():
            return {"skipped": "no_base_dir", "path": str(self._base_dir)}
        suppression_report = await self._enforce_suppression()
        healed_paths = self._heal_tool_code_paths()
        return {
            "tools": self._register_tools(),
            "skills": self._register_skills(),
            "suppressed": suppression_report,
            "healed_code_paths": healed_paths,
        }

    # ------------------------------------------------------------------
    # Code-path self-healing (stale warm-pool paths)
    # ------------------------------------------------------------------
    def _heal_tool_code_paths(self) -> list[str]:
        """Re-point warm-pool seed tools whose code_path no longer exists.

        A seed tool registered from an EARLIER base_dir layout keeps its old
        absolute code_path in the persisted registry. If that file later moves
        (e.g. a tool migrated from the core base_SOP into a patch's base_SOP),
        the marker makes ``register_all`` skip re-registration, so the registry
        keeps a dead path and the tool fails at exec time with
        "tool code not found at ...". This heals that WITHOUT a full --reset:
        for every non-native seed spec in THIS base_dir's tools/, if a
        registered tool of the same name has a missing code_path, re-point it
        at the spec that actually exists here. Scoped to base (seed) tools;
        evolved tools are never touched. Never raises.
        """
        tools_dir = self._base_dir / "tools"
        if not tools_dir.is_dir():
            return []
        healed: list[str] = []
        for spec_file in sorted(tools_dir.glob("*.py")):
            if spec_file.name.startswith("_"):
                continue
            try:
                meta = self._extract_tool_meta(spec_file)
                if not meta or "name" not in meta:
                    continue
                name = meta["name"]
                if name in self._suppressed["tools"]:
                    continue
                if bool(meta.get("native", False)):
                    continue  # native tools carry no code_path
                entry = self._registry.get(name)
                if entry is None or not entry.code_path:
                    continue  # not in warm pool (fresh register handles it)
                if getattr(entry, "provenance", "evolved") != "base":
                    continue  # evolved tool with same name — not ours to touch
                if Path(entry.code_path).exists():
                    continue  # path still valid — nothing to heal
                new_path = str(spec_file)
                entry.code_path = new_path
                entry.updated_at = now_iso()
                self._registry.register(entry)
                healed.append(name)
                logger.warning(
                    f"SeedRegistrar: healed stale code_path for seed tool "
                    f"'{name}' -> {new_path}"
                )
            except Exception as e:  # noqa: BLE001
                logger.warning(f"SeedRegistrar: failed to heal code_path for {spec_file.name}: {e}")
        return healed

    # Tool names suppressed by ANY registrar in this process. Suppression is
    # effectively global: once a patch's manifest removes a tool, it is gone from
    # the shared pool regardless of which base_SOP shipped it. Without this the
    # CORE registrar (whose own manifest is empty) would keep "restoring" a tool
    # the ACTIVE PATCH deliberately retired, and every startup would fight the
    # patch. Class-level because core and patch are separate instances sharing one
    # registry, and the patch's manifest is loaded AFTER the core's.
    #
    # Process-global state, so ``reset_suppression_scope()`` exists for tests that
    # exercise several independent base_SOP trees in one interpreter.
    _globally_suppressed_tools: set[str] = set()

    @classmethod
    def reset_suppression_scope(cls) -> None:
        """Forget cross-registrar suppressions (test isolation)."""
        cls._globally_suppressed_tools = set()

    def _restore_missing_seed_tools(self) -> list[str]:
        """Re-register seed tools this base_dir ships that are GONE from the pool.

        Third member of the seed-healing family, covering the case the other two
        structurally cannot:
          - ``_heal_tool_code_paths``  : entry present, code_path stale  -> repoint
          - ``prune_dead_seed_tools``  : entry present, code_path dead   -> remove
          - here                       : entry ABSENT entirely           -> restore

        Without this, the marker short-circuit makes the loss permanent: the pool
        never regains the tool, no error is raised, and the agent just gets
        "Unknown tool" for the rest of the run. Adopts entries a sibling process
        wrote first so a concurrent registration is not duplicated. Never raises.
        """
        tools_dir = self._base_dir / "tools"
        if not tools_dir.is_dir():
            return []
        restored: list[str] = []
        # A sibling process may have registered these since our pool was loaded.
        try:
            if hasattr(self._registry, "refresh_from_disk"):
                self._registry.refresh_from_disk()
        except Exception as e:  # noqa: BLE001
            logger.warning(f"SeedRegistrar: registry refresh before restore failed: {e}")
        for spec_file in sorted(tools_dir.glob("*.py")):
            if spec_file.name.startswith("_"):
                continue
            try:
                meta = self._extract_tool_meta(spec_file)
                if not meta or "name" not in meta:
                    continue
                name = meta["name"]
                if name in self._suppressed["tools"] or name in self._globally_suppressed_tools:
                    continue  # intentionally absent — not a loss
                if self._registry.get(name) is not None:
                    continue  # still present
                stone = getattr(self._registry, "_tombstones", {}).get(name)
                if stone is not None and stone.get("reason") != "suppressed":
                    continue  # deliberately removed — not a loss
                self._registry.register(
                    self._build_tool_entry(meta, spec_file), reason="restore missing seed"
                )
                restored.append(name)
                logger.warning(
                    f"SeedRegistrar: seed tool '{name}' was MISSING from the warm "
                    f"pool despite the registration marker — restored from "
                    f"{spec_file}. This indicates the pool lost an entry (e.g. a "
                    f"concurrent overwrite); see ouroboros/core/store_file.py."
                )
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    f"SeedRegistrar: failed to restore seed tool from {spec_file.name}: {e}"
                )
        return restored

    def expected_tool_names(self) -> set[str]:
        """Names of the non-suppressed seed tools this base_dir ships.

        The preflight contract: every one of these MUST be in the registry when a
        run starts. Exposed so run_eval can assert it without re-implementing the
        meta extraction.
        """
        tools_dir = self._base_dir / "tools"
        if not tools_dir.is_dir():
            return set()
        names: set[str] = set()
        for spec_file in sorted(tools_dir.glob("*.py")):
            if spec_file.name.startswith("_"):
                continue
            try:
                meta = self._extract_tool_meta(spec_file)
            except Exception:  # noqa: BLE001
                continue
            if not meta or "name" not in meta:
                continue
            name = meta["name"]
            if name in self._suppressed["tools"] or name in self._globally_suppressed_tools:
                continue
            names.add(name)
        return names

    @staticmethod
    def prune_dead_seed_tools(tool_registry: "ToolRegistry") -> list[str]:
        """Remove BASE seed tools whose code_path no longer resolves anywhere.

        Companion to per-base_dir healing: a tool that MOVED into a base_SOP that
        this dataset loads gets re-pointed by ``_heal_tool_code_paths``; a tool
        that moved into a DIFFERENT patch's base_SOP (so no base_dir this dataset
        loads still ships it) cannot be healed and would otherwise sit in the warm
        pool as a dead entry that fails at exec time with "tool code not found".

        Call this ONCE, AFTER every SeedRegistrar (core + active patch) has run
        register_all — so any tool that COULD be healed already was, and only
        genuinely orphaned entries remain. Scope is strict:
        - only ``provenance == "base"`` seed tools (evolved tools are the Judge's
          lifecycle, never touched here),
        - only entries WITH a code_path that does NOT exist on disk (native
          builtins carry no code_path and are skipped, so web_search etc. stay).
        Returns the names pruned. Never raises.
        """
        pruned: list[str] = []
        try:
            for entry in list(tool_registry.list_all()):
                code_path = getattr(entry, "code_path", None)
                if not code_path:
                    continue  # native/builtin — no file to resolve
                if getattr(entry, "provenance", "evolved") != "base":
                    continue  # evolved tool — not ours to prune
                if Path(code_path).exists():
                    continue  # resolves fine (possibly just healed)
                # No skill store here: skills naming this tool are filtered at
                # delivery (asset_lifecycle.deliverable_skill) until it heals.
                if tool_registry.unregister(
                    entry.name, reason=f"seed code missing: {code_path}"
                ):
                    pruned.append(entry.name)
                    logger.warning(
                        f"SeedRegistrar: pruned orphaned seed tool '{entry.name}' "
                        f"(code_path missing everywhere: {code_path})"
                    )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"SeedRegistrar: prune_dead_seed_tools failed: {e}")
        return pruned

    # ------------------------------------------------------------------
    # Suppression enforcement (warm-pool removal)
    # ------------------------------------------------------------------
    async def _enforce_suppression(self) -> dict[str, Any]:
        """Actively remove suppressed BASE assets from a warm pool.

        Strictly scoped to BASE (seed) assets: an evolved asset sharing a
        suppressed name is left to the Judge lifecycle. Builtin native tools are
        never removed. Never raises.
        """
        removed = {"tools": [], "skills": [], "memory": 0}

        # Tools: remove only base (seed) tools, never builtin native ones.
        for name in self._suppressed["tools"]:
            if name in _UNSUPPRESSIBLE_TOOLS:
                continue
            try:
                entry = self._registry.get(name)
                if entry is None:
                    continue
                if getattr(entry, "provenance", "evolved") != "base":
                    continue  # evolved tool with same name — not ours to remove
                from ouroboros.evolution.asset_lifecycle import retire_tool

                outcome = await retire_tool(
                    self._registry, self._skill_packer, name,
                    reason="suppressed", vault=self._memory_vault, allow_base=True,
                )
                if outcome["status"] == "retired":
                    removed["tools"].append(name)
                    logger.info(f"SeedRegistrar: removed suppressed base tool '{name}' from warm pool")
            except Exception as e:  # noqa: BLE001
                logger.warning(f"SeedRegistrar: failed to remove suppressed tool '{name}': {e}")

        # Skills: remove only base (seed) skills.
        if self._skill_packer is not None:
            for name in self._suppressed["skills"]:
                try:
                    skill = self._skill_packer.get_skill(name)
                    if skill is None:
                        continue
                    if getattr(skill, "provenance", "evolved") != "base":
                        continue
                    from ouroboros.evolution.asset_lifecycle import retire_skill

                    outcome = await retire_skill(
                        self._skill_packer, self._memory_vault, name,
                        reason="suppressed", allow_base=True,
                    )
                    if outcome["status"] == "retired":
                        removed["skills"].append(name)
                        logger.info(f"SeedRegistrar: removed suppressed base skill '{name}' from warm pool")
                except Exception as e:  # noqa: BLE001
                    logger.warning(f"SeedRegistrar: failed to remove suppressed skill '{name}': {e}")

        # Memory: chunk ids are deterministic (uuid5(_SEED_NS, "<rel>::<i>")),
        # so re-chunk the suppressed doc to reconstruct its ids and delete them.
        if self._memory_vault is not None and self._suppressed["memory"]:
            removed["memory"] = await self._remove_suppressed_memory()

        return removed

    async def _remove_suppressed_memory(self) -> int:
        """Delete warm-pool chunks for each suppressed memory doc. Never raises."""
        mem_dir = self._base_dir / "memory"
        if not mem_dir.is_dir():
            return 0
        deleted = 0
        for doc in sorted(mem_dir.glob("policies/*.md")):
            if doc.stem not in self._suppressed["memory"]:
                continue
            rel = doc.relative_to(mem_dir).as_posix()
            try:
                chunks = chunk_markdown(doc.read_text(encoding="utf-8"))
            except Exception as e:  # noqa: BLE001
                logger.warning(f"SeedRegistrar: cannot re-chunk '{doc.name}' for suppression: {e}")
                continue
            for i in range(len(chunks)):
                mid = str(uuid.uuid5(_SEED_NS, f"{rel}::{i}"))
                try:
                    if await self._memory_vault.delete(mid):
                        deleted += 1
                except Exception as e:  # noqa: BLE001
                    logger.warning(f"SeedRegistrar: failed to delete suppressed memory {mid}: {e}")
            if deleted:
                logger.info(f"SeedRegistrar: removed suppressed base memory doc '{doc.stem}' ({deleted} chunks)")
        return deleted

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------
    def _register_tools(self) -> dict[str, Any]:
        tools_dir = self._base_dir / "tools"
        registered: list[str] = []
        failed: list[dict[str, str]] = []
        if not tools_dir.is_dir():
            return {"registered": 0, "names": [], "failed": []}

        for spec_file in sorted(tools_dir.glob("*.py")):
            if spec_file.name.startswith("_"):
                continue
            try:
                meta = self._extract_tool_meta(spec_file)
                if not meta or "name" not in meta:
                    failed.append({"file": spec_file.name, "error": "missing __TOOL_META__/name"})
                    continue
                if meta["name"] in self._suppressed["tools"]:
                    logger.info(f"SeedRegistrar: skipping suppressed tool '{meta['name']}'")
                    continue
                entry = self._build_tool_entry(meta, spec_file)
                prior = self._registry.get(entry.name)
                if prior is not None:
                    # Re-registration refreshes the spec; the track record stays.
                    entry = entry.model_copy(update={
                        k: getattr(prior, k) for k in (
                            "usage_count", "success_count", "failure_count",
                            "useful_count", "harmful_count", "frozen_useful_count",
                            "frozen_harmful_count", "injected_count", "created_at",
                        )
                    })
                self._registry.register(entry, reason="seed registration")
                registered.append(entry.name)
            except Exception as e:  # noqa: BLE001 - one bad seed must not abort the rest
                logger.warning(f"SeedRegistrar: failed to register tool {spec_file.name}: {e}")
                failed.append({"file": spec_file.name, "error": str(e)[:160]})

        return {"registered": len(registered), "names": registered, "failed": failed}

    @staticmethod
    def _extract_tool_meta(spec_file: Path) -> Optional[dict[str, Any]]:
        """Import the spec module and pull __TOOL_META__ (no run() needed here)."""
        mod_name = f"ouro_seed_tool_{spec_file.stem}"
        spec = importlib.util.spec_from_file_location(mod_name, spec_file)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return getattr(mod, "__TOOL_META__", None)

    def _build_tool_entry(self, meta: dict[str, Any], spec_file: Path) -> ToolEntry:
        name = meta["name"]
        source_str = str(meta.get("source", "user")).lower()
        try:
            source = ToolSource(source_str)
        except ValueError:
            source = ToolSource.USER
        native = bool(meta.get("native", False))
        # Native tools are dispatched by the engine (no run()); non-native tools
        # are executed via Executor._exec_synthesized using their spec file's
        # run(), so we point code_path at the spec file itself.
        code_path = None if native else str(spec_file)
        return ToolEntry(
            id=f"seed_{name}",
            name=name,
            description=meta.get("description", name),
            source=source,
            provenance=str(meta.get("provenance", "base")),
            input_schema=meta.get("input_schema", {}),
            output_schema=meta.get("output_schema", {}),
            code_path=code_path,
            dependencies=list(meta.get("dependencies", [])),
            workspace_scoped=bool(meta.get("workspace_scoped", False)),
            tags=list(meta.get("tags", ["base"])),
        )

    # ------------------------------------------------------------------
    # Skills
    # ------------------------------------------------------------------
    def _register_skills(self) -> dict[str, Any]:
        skills_dir = self._base_dir / "skills"
        registered: list[str] = []
        if not skills_dir.is_dir() or self._skill_packer is None:
            return {"registered": 0, "names": []}

        for entry in sorted(skills_dir.iterdir()):
            try:
                # Determine the skill name early so a suppressed skill is skipped
                # regardless of its on-disk shape.
                cand_name = entry.name[:-3] if entry.suffix.lower() == ".md" else entry.name
                if entry.is_dir():
                    meta_file = entry / "meta.json"
                    if meta_file.exists():
                        try:
                            cand_name = json.loads(meta_file.read_text()).get("name", cand_name)
                        except Exception:  # noqa: BLE001
                            pass
                if cand_name in self._suppressed["skills"]:
                    logger.info(f"SeedRegistrar: skipping suppressed skill '{cand_name}'")
                    continue
                if entry.is_dir():
                    name = self._register_skill_dir(entry)
                elif entry.suffix.lower() == ".md":
                    # A bare .md file dropped into skills/ becomes a seed skill.
                    name = self._register_skill_bare_md(entry)
                else:
                    name = None
                if name:
                    registered.append(name)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"SeedRegistrar: failed to register skill {entry.name}: {e}")

        return {"registered": len(registered), "names": registered}

    def _register_skill_dir(self, skill_dir: Path) -> Optional[str]:
        """Register a skill directory, tolerating a missing meta.json.

        Preferred shape is meta.json + instructions.md. Without meta.json we
        still register: read instructions.md (or the first .md in this subfolder)
        as the body, derive name from the directory, tools default to empty.

        SCOPE (intentional, do not widen): the .md lookup is non-recursive
        ``glob("*.md")``, confined to this single skill subfolder.
        """
        meta_file = skill_dir / "meta.json"
        instr_file = skill_dir / "instructions.md"
        meta: dict[str, Any] = {}
        if meta_file.exists():
            meta = json.loads(meta_file.read_text())

        if instr_file.exists():
            instructions = instr_file.read_text()
        else:
            # Non-recursive: only direct .md children of THIS skill subfolder.
            md_files = sorted(skill_dir.glob("*.md"))
            instructions = md_files[0].read_text() if md_files else meta.get("instructions", "")

        # Nothing usable to register (no meta, no markdown body) -> skip quietly.
        if not meta and not instructions.strip():
            return None

        name = meta.get("name", skill_dir.name)
        self._skill_packer.register_seed(
            name=name,
            tools=list(meta.get("tools", [])),
            instructions=instructions,
            description=meta.get("description", ""),
            skill_id=meta.get("id", ""),
            abstract=meta.get("abstract", ""),
        )
        return name

    def _register_skill_bare_md(self, md_file: Path) -> Optional[str]:
        """Register a top-level bare .md file as a seed skill.

        Only direct .md children of base_SOP/skills/ reach here.
        """
        instructions = md_file.read_text()
        if not instructions.strip():
            return None
        name = md_file.stem
        self._skill_packer.register_seed(
            name=name,
            tools=[],
            instructions=instructions,
        )
        return name

    # ------------------------------------------------------------------
    # Memory
    # ------------------------------------------------------------------
    async def _register_memory(self) -> dict[str, Any]:
        mem_dir = self._base_dir / "memory"
        if not mem_dir.is_dir() or self._memory_vault is None:
            return {"chunks": 0, "files": 0}

        n_chunks = 0
        n_files = 0

        # 1. Long reference documents under memory/policies/ -> header-aware chunks.
        for doc in sorted(mem_dir.glob("policies/*.md")):
            # Suppression: a memory name in the manifest matching this doc's stem
            # blocks all of its chunks.
            if doc.stem in self._suppressed["memory"]:
                logger.info(f"SeedRegistrar: skipping suppressed memory doc '{doc.stem}'")
                continue
            n_files += 1
            rel = doc.relative_to(mem_dir).as_posix()
            chunks = chunk_markdown(doc.read_text(encoding="utf-8"))
            for i, chunk in enumerate(chunks):
                mem = Memory(
                    id=str(uuid.uuid5(_SEED_NS, f"{rel}::{i}")),
                    type=MemoryType.PROCEDURAL,
                    content=chunk,
                    provenance=Provenance.BASE,
                    usage_mode=MemoryUsageMode.ON_DEMAND,
                )
                await self._memory_vault.store(mem)
                n_chunks += 1

        # 2. Short hand-written principles in memory/*.json
        #    (array of {type, content}) stored verbatim.
        for jf in sorted(mem_dir.glob("*.json")):
            try:
                items = json.loads(jf.read_text(encoding="utf-8"))
            except Exception as e:  # noqa: BLE001
                logger.warning(f"SeedRegistrar: bad memory json {jf.name}: {e}")
                continue
            if not isinstance(items, list):
                continue
            n_files += 1
            rel = jf.relative_to(mem_dir).as_posix()
            for i, item in enumerate(items):
                content = str(item.get("content", "")).strip()
                if not content:
                    continue
                try:
                    mtype = MemoryType(str(item.get("type", "strategic")).lower())
                except ValueError:
                    mtype = MemoryType.STRATEGIC
                mem = Memory(
                    id=str(uuid.uuid5(_SEED_NS, f"{rel}::{i}")),
                    type=mtype,
                    content=content,
                    provenance=Provenance.BASE,
                    usage_mode=MemoryUsageMode.ON_DEMAND,
                )
                await self._memory_vault.store(mem)
                n_chunks += 1

        return {"chunks": n_chunks, "files": n_files}

    # ------------------------------------------------------------------
    # Marker
    # ------------------------------------------------------------------
    def _write_marker(self, report: dict[str, Any]) -> None:
        try:
            self._marker_path.write_text(
                json.dumps(
                    {
                        "registered_at": now_iso(),
                        "base_dir": str(self._base_dir),
                        "tools": report["tools"]["names"],
                        "skills": report["skills"]["names"],
                        "memory_chunks": report["memory"]["chunks"],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"SeedRegistrar: failed to write marker: {e}")

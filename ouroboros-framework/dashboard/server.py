#!/usr/bin/env python3
"""Dashboard API server — FastAPI backend for asset management.

Replaces `python -m http.server` with a proper app server that:
1. Serves static files (dashboard HTML, results JSON) — same URLs as before.
2. Exposes /api/ endpoints for Memory/Tool/Skill CRUD operations.

Usage (from project root, same cwd as the old http.server):
    python code/ouroboros-framework/dashboard/server.py [--port 8899]

The server binds to 0.0.0.0 on the configured port (default 8899).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

# --- path setup (same as run_eval.py) ---
_FRAMEWORK_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_FRAMEWORK_DIR))

from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("dashboard.server")

# ──────────────────────────────────────────────────────────────────────────────
# Lazy singletons (initialized on first request to avoid slow startup)
# ──────────────────────────────────────────────────────────────────────────────
_qdrant_client = None
_embedding_client = None


def _active_dataset() -> Optional[str]:
    """Which dataset's asset pool the dashboard currently reflects.

    Assets are isolated per dataset (.sea/<dataset>/ + per-dataset Qdrant
    collections), so the dashboard must know which one to show. Resolution order:
      1. ``OURO_DASHBOARD_DATASET`` env var — the AUTHORITATIVE source, set by
         start_qdrant.sh from ``--dataset``. Robust to ``--refresh`` (which
         deletes ouroboros_state.json), so the dashboard keeps pointing at the right
         per-dataset pool across refreshes.
      2. the ``dataset`` field of results/log/ouroboros_state.json — fallback for when
         the server was launched without the env var (e.g. run by hand); follows
         whatever was most recently run/checked. NOTE: --refresh deletes this
         file, which is why the env var above is preferred.
    Returns None only when neither is available (fresh tree, no run yet); callers
    then fall back to the un-namespaced legacy names.
    """
    import os
    from ouroboros.core.config import get_data_root
    ds = os.environ.get("OURO_DASHBOARD_DATASET", "").strip()
    if ds:
        return ds
    try:
        state_path = get_data_root() / "results" / "log" / "ouroboros_state.json"
        if state_path.is_file():
            state = json.loads(state_path.read_text())
            ds = str(state.get("dataset", "") or "").strip()
            return ds or None
    except Exception:  # noqa: BLE001 — view-only resolver, never fatal
        pass
    return None


def _collection() -> str:
    """Active dataset's memory collection name (e.g. sea_memories_lifelong)."""
    from ouroboros.core.config import get_settings, get_qdrant_collection
    base = get_settings().vector_store.collection_memories
    return get_qdrant_collection(base, _active_dataset())


def _sea_dir() -> Path:
    """Active dataset's .sea/<dataset>/ file-asset root (or .sea/ if unknown)."""
    from ouroboros.core.config import get_sea_dir
    return get_sea_dir(_active_dataset())


def _registry_path() -> Path:
    return _sea_dir() / "tools" / "registry.json"


def _skills_dir() -> Path:
    return _sea_dir() / "skills"


def _stores():
    """Fresh ToolRegistry + SkillPacker over the active dataset's files."""
    from ouroboros.evolution.skill_packer import SkillPacker
    from ouroboros.evolution.tool_registry import ToolRegistry

    registry = ToolRegistry(data_dir=str(_sea_dir() / "tools"))
    packer = SkillPacker(data_dir=str(_skills_dir()), llm_client=object())
    return registry, packer


def _events():
    from ouroboros.evolution.asset_events import log_for
    return log_for(_sea_dir())


class _DashboardVault:
    """The one MemoryVault seam asset_lifecycle needs, over the raw Qdrant client."""

    async def clear_promotions(self, skill_name: str) -> list[str]:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        client = _get_qdrant()
        flt = Filter(must=[FieldCondition(key="promoted_into", match=MatchValue(value=skill_name))])
        ids: list[str] = []
        offset = None
        while True:
            points, offset = await asyncio.to_thread(
                client.scroll, collection_name=_collection(), scroll_filter=flt,
                limit=256, offset=offset, with_payload=False,
            )
            ids += [str(p.id) for p in points]
            if offset is None:
                break
        if ids:
            await asyncio.to_thread(
                client.set_payload, collection_name=_collection(),
                payload={"promoted_to_skill": False, "promoted_into": ""}, points=ids,
            )
        for mid in ids:
            _events().emit("memory", mid, "restore", reason=f"skill '{skill_name}' retired")
        return ids


def _get_qdrant():
    global _qdrant_client
    if _qdrant_client is None:
        from qdrant_client import QdrantClient
        from ouroboros.core.config import get_settings
        vs = get_settings().vector_store
        # Server mode (path empty) lets the dashboard share the store with a
        # running eval process — local file mode would deadlock on the
        # single-process lock. Fall back to local file mode only if a path is
        # explicitly configured.
        if vs.path:
            _qdrant_client = QdrantClient(path=vs.path)
        else:
            _qdrant_client = QdrantClient(host=vs.host, port=vs.port)
    return _qdrant_client


def _get_embedding():
    global _embedding_client
    if _embedding_client is None:
        from ouroboros.core.config import get_settings
        from ouroboros.core.embeddings import EmbeddingClient
        settings = get_settings()
        _embedding_client = EmbeddingClient(settings.embedding)
    return _embedding_client


# ──────────────────────────────────────────────────────────────────────────────
# FastAPI app
# ──────────────────────────────────────────────────────────────────────────────
app = FastAPI(title="Ouroboros Dashboard API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
async def _warmup_chat_runtime() -> None:
    """Kick off the ChatRunner build in the background at server startup.

    The heavy runtime (embedding model + seed registration) is otherwise built
    lazily on the FIRST chat, which makes that first submission block for the
    full cold-start. Warming up here moves that one-off cost off the user's
    critical path. Non-blocking and best-effort: warmup() dispatches onto the
    ChatRunner's own worker loop and returns immediately; a failure is logged
    and simply retried when the first chat arrives.
    """
    try:
        from chat_runner import ChatRunner

        ChatRunner.instance().warmup()
        logger.info("Dashboard: ChatRunner warmup kicked off in background.")
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Dashboard: ChatRunner warmup could not start: {e}")


# ──────────────────────────────────────────────────────────────────────────────
# Request/Response models
# ──────────────────────────────────────────────────────────────────────────────
class MemoryDeleteRequest(BaseModel):
    ids: list[str]

class MemoryEditRequest(BaseModel):
    content: Optional[str] = None
    type: Optional[str] = None  # strategic / procedural / tool

class ToolDeleteRequest(BaseModel):
    names: list[str]

class ToolEditRequest(BaseModel):
    description: Optional[str] = None

class SkillDeleteRequest(BaseModel):
    names: list[str]

class SkillEditRequest(BaseModel):
    instructions: Optional[str] = None
    abstract: Optional[str] = None

class PromptEditRequest(BaseModel):
    content: str


class ConfigEditRequest(BaseModel):
    # Raw value as typed by the user (string) OR an already-typed JSON scalar.
    # A string is parsed through yaml.safe_load so it lands with the same type
    # YAML itself would infer ("3"->int, "0.2"->float, "true"->bool, "null"->None,
    # "python"->str). Pydantic then validates it against the config schema.
    value: Any


class FreezeToggleRequest(BaseModel):
    # Toggle one evolved-asset freeze switch live. kind in {tools,skills,memory};
    # frozen=True stops creating NEW evolved assets of that kind.
    kind: str
    frozen: bool


class ChatRequest(BaseModel):
    # The user's task/instruction. Optional media is referenced by the ids
    # returned from /api/upload (kept separate so the JSON body stays small).
    message: str
    media_ids: list[str] = []


class MemoryTagsSaveRequest(BaseModel):
    # The FULL memory_tags document to persist (whole-doc replace). The frontend
    # builds this from its structured editor (add/remove axes & tag values, edit
    # descriptions/definitions). Validated through MemoryTagsConfig before write.
    data: dict[str, Any]


class TrajectoryRef(BaseModel):
    # One task-grid row to remove. item_id is the trajectory file STEM
    # (e.g. "7559..." for a final, or "7559....attempt1" for a failed attempt);
    # dataset selects which results/<dataset>/trajectories dir it lives in.
    dataset: str
    item_id: str


class TrajectoryDeleteRequest(BaseModel):
    items: list[TrajectoryRef]
    # When true (default), deleting a FINAL (non-attempt) trajectory also removes
    # its sibling failed-attempt snapshots so the task is fully gone and reruns
    # clean on the next --resume. Selecting an attempt cell only removes that one.
    cascade_attempts: bool = True


# ──────────────────────────────────────────────────────────────────────────────
# Prompt registry path (single source of truth = ouroboros/core/prompts.py)
# ──────────────────────────────────────────────────────────────────────────────
_PROMPTS_PATH = _FRAMEWORK_DIR / "ouroboros" / "core" / "prompts.py"

# Tunable-parameter registry path (single source of truth = configs/default.yaml).
# The architecture page reads/writes here the same way it does prompts: GET the
# whole tree, PATCH one leaf in place (comments + formatting preserved), then the
# WHOLE settings tree is re-validated through Pydantic and rolled back on failure.
_DEFAULT_CONFIG_PATH = _FRAMEWORK_DIR / "configs" / "default.yaml"


@app.get("/api/model")
async def get_model():
    """Return active LLM model configs for the dashboard header.

    Authoritative source is the loaded settings (configs/models.yaml). Read-only;
    lets the UI show which model drives each agent role. Never raises — returns
    nulls on error so the header just shows a dash.
    """
    try:
        from ouroboros.core.config import get_settings
        settings = get_settings()

        def _render_llm(cfg):
            return {
                "model": cfg.default_model,
                "provider": cfg.provider,
                "thinking": cfg.thinking,  # null => model-default budget (uncapped)
                "api_key_env": cfg.api_key_env,
                "base_url_env": cfg.base_url_env,
                "api_key_present": bool(cfg.api_key),
                "base_url_present": bool(cfg.base_url),
            }

        default_llm = _render_llm(settings.llm)
        roles = {
            role: _render_llm(settings.role_llm.get(role, settings.llm))
            for role in ("worker", "manager", "judge")
        }
        return {
            **default_llm,  # Backward-compatible single-model fields.
            "default": default_llm,
            "roles": roles,
        }
    except Exception as e:  # noqa: BLE001
        return {
            "model": None,
            "provider": None,
            "thinking": None,
            "default": None,
            "roles": {},
            "error": str(e),
        }


@app.get("/api/dataset")
async def get_dataset():
    """Which dataset this dashboard instance is scoped to.

    The task grid + replay snapshots are now PER-DATASET
    (results/log/<dataset>/), so the frontend must fetch the right dataset's
    index/tasks. This exposes the server-side ``_active_dataset()`` (env
    OURO_DASHBOARD_DATASET, else the global ouroboros_state.json pointer) so the
    UI can point its INDEX_URL/TASKS_DIR at ``../results/log/<dataset>/``.
    Returns ``dataset: null`` when nothing has run yet (fresh tree).
    """
    return {"dataset": _active_dataset()}


def _read_suppressed_manifest(path: Path) -> dict:
    """Read one base_SOP/suppressed.json -> {tools, skills, memory} lists.

    Missing/invalid file => empty lists (no-op). Never raises: this is a
    view-only observability read, a bad manifest must not break the dashboard.
    """
    empty = {"tools": [], "skills": [], "memory": []}
    try:
        if not path.is_file():
            return empty
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return empty
        out = {}
        for key in ("tools", "skills", "memory"):
            vals = data.get(key, [])
            out[key] = [str(v).strip() for v in vals if str(v).strip()] if isinstance(vals, list) else []
        return out
    except Exception:  # noqa: BLE001 — view-only, never fatal
        return empty


@app.get("/api/suppressed")
async def get_suppressed():
    """Which base (seed) assets are suppressed for the active dataset.

    Suppression is layered: the CORE base_SOP/suppressed.json applies to every
    run, and the ACTIVE dataset's patch base_SOP/suppressed.json adds per-dataset
    retirements on top (a patch may retire e.g. web_search; lifelong/skills do
    not). This surfaces BOTH layers so the dashboard can show exactly which seed
    assets are retired and by which layer — the per-dataset visibility the user
    asked for. Read-only; reads the on-disk manifests, never mutates.
    """
    dataset = _active_dataset()
    core_path = _FRAMEWORK_DIR / "base_SOP" / "suppressed.json"
    core = _read_suppressed_manifest(core_path)

    patch_name = ""
    patch = {"tools": [], "skills": [], "memory": []}
    try:
        from ouroboros.core.config import get_settings
        cfg = get_settings().datasets.get(dataset) if dataset else None
        patch_name = getattr(cfg, "patch", "") if cfg is not None else ""
        if patch_name:
            patch_path = (
                _FRAMEWORK_DIR / "patch" / f"{patch_name}_patch"
                / "base_SOP" / "suppressed.json"
            )
            patch = _read_suppressed_manifest(patch_path)
    except Exception:  # noqa: BLE001 — view-only resolver, never fatal
        pass

    # Effective = union per kind (what a run actually retires this dataset).
    effective = {
        kind: sorted(set(core[kind]) | set(patch[kind]))
        for kind in ("tools", "skills", "memory")
    }
    return {
        "dataset": dataset,
        "patch": patch_name,
        "core": core,
        "patch_suppressed": patch,
        "effective": effective,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Memory endpoints
# ──────────────────────────────────────────────────────────────────────────────
@app.get("/api/memories")
async def list_memories(
    q: str = Query(default="", description="Search query (empty = list all)"),
    type: Optional[str] = Query(default=None, description="Filter: strategic|procedural|tool"),
    provenance: Optional[str] = Query(default=None, description="Filter: base|evolved"),
    limit: int = Query(default=10000, ge=1, le=100000),
    offset: int = Query(default=0, ge=0),
):
    """List or search memories."""
    client = _get_qdrant()
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    # Build filter
    conditions = []
    if type:
        conditions.append(FieldCondition(key="type", match=MatchValue(value=type)))
    if provenance:
        conditions.append(FieldCondition(key="provenance", match=MatchValue(value=provenance)))

    filt = Filter(must=conditions) if conditions else None

    if q.strip():
        # Semantic search
        embed = _get_embedding()
        vector = await embed.embed_single(q)
        results = await asyncio.to_thread(
            client.search,
            collection_name=_collection(),
            query_vector=vector,
            query_filter=filt,
            limit=limit,
            offset=offset,
            with_payload=True,
        )
        memories = []
        for r in results:
            payload = r.payload or {}
            payload["_score"] = r.score
            payload["id"] = str(r.id)
            memories.append(payload)
    else:
        # Scroll all (paginated)
        results, _next = await asyncio.to_thread(
            client.scroll,
            collection_name=_collection(),
            scroll_filter=filt,
            limit=limit,
            offset=offset if offset else None,
            with_payload=True,
        )
        memories = []
        for r in results:
            payload = r.payload or {}
            payload["id"] = str(r.id)
            memories.append(payload)

    # Get total count
    info = await asyncio.to_thread(client.get_collection, _collection())
    return {"memories": memories, "total": info.points_count}


@app.get("/api/memories/count")
async def count_memories():
    """Cheap authoritative memory count (no payload scroll).

    Returns just the Qdrant collection point count so the dashboard can keep the
    Memory Vault count card real-time on every poll without pulling payloads.
    """
    client = _get_qdrant()
    try:
        info = await asyncio.to_thread(client.get_collection, _collection())
        return {"total": info.points_count}
    except Exception as e:
        return {"total": None, "error": str(e)}


@app.delete("/api/memories")
async def delete_memories(req: MemoryDeleteRequest):
    """Batch delete memories by ID."""
    if not req.ids:
        raise HTTPException(400, "No IDs provided")

    client = _get_qdrant()
    from qdrant_client.models import PointIdsList

    # Check base protection
    protected = []
    for mid in req.ids:
        try:
            points = await asyncio.to_thread(
                client.retrieve, collection_name=_collection(), ids=[mid], with_payload=True
            )
            if points and points[0].payload.get("provenance") == "base":
                protected.append(mid)
        except Exception:
            pass

    if protected:
        raise HTTPException(
            403,
            f"Cannot delete base provenance memories (protected): {protected}"
        )

    await asyncio.to_thread(
        client.delete,
        collection_name=_collection(),
        points_selector=PointIdsList(points=req.ids),
    )
    for mid in req.ids:
        _events().emit("memory", mid, "retire", reason="dashboard delete")
    return {"deleted": len(req.ids), "ids": req.ids}


@app.patch("/api/memories/{memory_id}")
async def edit_memory(memory_id: str, req: MemoryEditRequest):
    """Edit a single memory's content/type. Re-embeds if content changes."""
    client = _get_qdrant()

    # Retrieve existing
    points = await asyncio.to_thread(
        client.retrieve, collection_name=_collection(), ids=[memory_id], with_payload=True
    )
    if not points:
        raise HTTPException(404, f"Memory {memory_id} not found")

    point = points[0]
    payload = dict(point.payload or {})

    if payload.get("provenance") == "base":
        raise HTTPException(403, "Cannot edit base provenance memories")

    updated_fields = {}
    if req.content is not None and req.content != payload.get("content"):
        updated_fields["content"] = req.content
        # Re-embed
        embed = _get_embedding()
        new_vector = await embed.embed_single(req.content)
        updated_fields["embedding"] = new_vector
    if req.type is not None:
        updated_fields["type"] = req.type

    if not updated_fields:
        return {"changed": False, "id": memory_id}

    # Apply
    new_payload = {**payload, **{k: v for k, v in updated_fields.items() if k != "embedding"}}
    vector = updated_fields.get("embedding")

    if vector:
        # Must upsert with new vector
        from qdrant_client.models import PointStruct
        await asyncio.to_thread(
            client.upsert,
            collection_name=_collection(),
            points=[PointStruct(id=memory_id, vector=vector, payload=new_payload)],
        )
    else:
        # Payload-only update
        await asyncio.to_thread(
            client.set_payload,
            collection_name=_collection(),
            payload=new_payload,
            points=[memory_id],
        )
    _events().emit("memory", memory_id, "amend", reason="dashboard edit",
                   fields=list(updated_fields.keys()))
    return {"changed": True, "id": memory_id, "updated_fields": list(updated_fields.keys())}


# ──────────────────────────────────────────────────────────────────────────────
# Tool endpoints
# ──────────────────────────────────────────────────────────────────────────────
def _load_registry() -> dict:
    if not _registry_path().exists():
        return {"tools": []}
    return json.loads(_registry_path().read_text())


@app.get("/api/tools")
async def list_tools():
    """List all registered tools."""
    reg = _load_registry()
    tools = reg.get("tools", [])
    return {"tools": tools, "total": len(tools)}


@app.delete("/api/tools")
async def delete_tools(req: ToolDeleteRequest):
    """Batch delete tools by name. Base provenance tools are protected.

    For synthesized/evolved tools, also remove their persisted code file when
    it lives under .sea/tools/code/. The registry is the source of truth for
    tool availability, but leaving orphan .py files behind is confusing in the
    dashboard/IDE and can make deleted tools look like they still exist.
    """
    if not req.names:
        raise HTTPException(400, "No names provided")

    reg = _load_registry()
    tools = reg.get("tools", [])

    protected = [t["name"] for t in tools if t["name"] in req.names and t.get("provenance") == "base"]
    if protected:
        raise HTTPException(403, f"Cannot delete base provenance tools: {protected}")

    to_delete = [t for t in tools if t["name"] in req.names]
    removed_code_paths: list[str] = []
    code_root = (_sea_dir() / "tools" / "code").resolve()
    for tool in to_delete:
        code_path = tool.get("code_path")
        if not code_path:
            continue
        try:
            p = Path(code_path).expanduser().resolve()
            # Only remove generated code under the tool code dir. Never follow a
            # registry entry into base_SOP/ or any arbitrary filesystem path.
            if code_root in p.parents and p.is_file():
                p.unlink()
                removed_code_paths.append(str(p))
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Failed to remove code file for tool {tool.get('name')}: {e}")

    from ouroboros.evolution.asset_lifecycle import retire_tool

    registry, packer = _stores()
    cascade = []
    for tool in to_delete:
        outcome = await retire_tool(registry, packer, tool["name"], reason="dashboard delete",
                                    vault=_DashboardVault(), allow_base=True)
        cascade.extend(outcome["cascade"])
    deleted = len(to_delete)

    return {"deleted": deleted, "names": req.names, "removed_code_paths": removed_code_paths,
            "cascade": cascade}


@app.patch("/api/tools/{tool_name}")
async def edit_tool(tool_name: str, req: ToolEditRequest):
    """Edit a tool's description."""
    reg = _load_registry()
    tools = reg.get("tools", [])

    target = None
    for t in tools:
        if t["name"] == tool_name:
            target = t
            break

    if target is None:
        raise HTTPException(404, f"Tool '{tool_name}' not found")

    changed = False
    if req.description is not None and req.description != target.get("description"):
        target["description"] = req.description
        changed = True

    if changed:
        from ouroboros.evolution.tool_registry import ToolEntry

        registry, _ = _stores()
        registry.register(ToolEntry(**target), reason="dashboard edit")

    return {"changed": changed, "name": tool_name}


# ──────────────────────────────────────────────────────────────────────────────
# Skill endpoints
# ──────────────────────────────────────────────────────────────────────────────
def _load_skills() -> list[dict]:
    """Load all skills from their on-disk directories (.sea/<ds>/skills/<name>/meta.json)."""
    skills: list[dict] = []
    if not _skills_dir().is_dir():
        return skills
    for skill_dir in sorted(_skills_dir().iterdir()):
        if not skill_dir.is_dir():
            continue
        meta_file = skill_dir / "meta.json"
        if not meta_file.exists():
            continue
        try:
            skills.append(json.loads(meta_file.read_text()))
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Skipping unreadable skill meta {meta_file}: {e}")
    return skills


@app.get("/api/skills")
async def list_skills():
    """List all registered skills."""
    skills = _load_skills()
    return {"skills": skills, "total": len(skills)}


@app.delete("/api/skills")
async def delete_skills(req: SkillDeleteRequest):
    """Batch delete skills by name. Removes from state + on-disk directory."""
    if not req.names:
        raise HTTPException(400, "No names provided")

    skills = _load_skills()

    # Check base protection
    protected = [s["name"] for s in skills if s["name"] in req.names and s.get("provenance") == "base"]
    if protected:
        raise HTTPException(403, f"Cannot delete base provenance skills: {protected}")

    from ouroboros.evolution.asset_lifecycle import retire_skill

    _, packer = _stores()
    deleted = 0
    for name in req.names:
        outcome = await retire_skill(packer, _DashboardVault(), name, reason="dashboard delete")
        deleted += outcome["status"] == "retired"
    return {"deleted": deleted, "names": req.names}


@app.patch("/api/skills/{skill_name}")
async def edit_skill(skill_name: str, req: SkillEditRequest):
    """Edit a skill's instructions or abstract."""
    skills = _load_skills()

    target = None
    for s in skills:
        if s["name"] == skill_name:
            target = s
            break

    if target is None:
        raise HTTPException(404, f"Skill '{skill_name}' not found")

    if target.get("provenance") == "base":
        raise HTTPException(403, "Cannot edit base provenance skills")

    _, packer = _stores()
    changed = False
    if req.abstract is not None or req.instructions is not None:
        prepared = await packer.prepare_amend(
            skill_name,
            req.instructions if req.instructions is not None else target.get("instructions", ""),
            abstract=req.abstract or "",
        )
        if prepared is not None:
            result = await packer.apply_prepared_amend(prepared, reason="dashboard edit")
            changed = result.value is not None

    return {"changed": changed, "name": skill_name}


# ──────────────────────────────────────────────────────────────────────────────
# Prompt endpoints — read/write module-level string constants in prompts.py.
# prompts.py is the SINGLE SOURCE OF TRUTH for every LLM prompt; the architecture
# page reads from here (no hardcoded copies) and edits flow straight back to the
# file via AST-targeted, validated rewrites.
# ──────────────────────────────────────────────────────────────────────────────
import ast
import re


def _parse_prompt_constants(source: str) -> dict[str, dict]:
    """Return {name: {value, lineno, end_lineno, leading_comment}} for every
    module-level assignment whose value is a single string literal.

    We only surface ``NAME = "..."`` / ``NAME = ('' '')`` style string constants
    (the prompt registry). Non-string assignments (e.g. PROMPTS = {}) are skipped.
    """
    tree = ast.parse(source)
    lines = source.splitlines()
    out: dict[str, dict] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        val = node.value
        # Accept a bare string literal, or an implicitly-concatenated/parenthesized
        # string that constant-folds to a str (e.g. a multi-line prompt constant).
        try:
            folded = ast.literal_eval(val)
        except Exception:
            continue
        if not isinstance(folded, str):
            continue
        # Collect contiguous leading "# ..." comment lines as human context.
        comment_lines: list[str] = []
        i = node.lineno - 2  # 0-based line just above the assignment
        while i >= 0 and lines[i].lstrip().startswith("#"):
            comment_lines.append(lines[i].lstrip()[1:].strip())
            i -= 1
        comment_lines.reverse()
        out[target.id] = {
            "value": folded,
            "lineno": node.lineno,
            "end_lineno": getattr(node, "end_lineno", node.lineno),
            "comment": "\n".join(comment_lines).strip(),
        }
    return out


def _render_prompt_assignment(name: str, content: str) -> str:
    """Render a ``NAME = \"\"\"...\"\"\"`` assignment for the given content.

    Uses a triple-quoted literal to match the file's existing style. Any
    triple-double-quote inside the content is escaped so the literal stays valid;
    a trailing double-quote is padded to avoid closing-delimiter ambiguity.
    """
    body = content.replace('"""', '\\"\\"\\"')
    if body.endswith('"'):
        body = body[:-1] + '\\"'
    return f'{name} = """{body}"""'


@app.get("/api/prompts")
async def list_prompts():
    """List every prompt constant defined in prompts.py (the source of truth)."""
    if not _PROMPTS_PATH.exists():
        raise HTTPException(404, f"prompts.py not found at {_PROMPTS_PATH}")
    source = _PROMPTS_PATH.read_text()
    consts = _parse_prompt_constants(source)
    prompts = [
        {"name": name, "content": info["value"], "comment": info["comment"]}
        for name, info in consts.items()
    ]
    return {"prompts": prompts, "total": len(prompts), "path": str(_PROMPTS_PATH)}


@app.patch("/api/prompts/{name}")
async def edit_prompt(name: str, req: PromptEditRequest):
    """Overwrite one prompt constant's text in prompts.py, in place.

    Safety: the target must already exist as a string constant; after the
    in-place rewrite the whole module is re-parsed AND re-compiled, and the
    edited constant is confirmed to equal the requested content. If any check
    fails the original file is restored, so a bad edit can never leave prompts.py
    syntactically broken (which would break the whole framework on next import).
    """
    if not _PROMPTS_PATH.exists():
        raise HTTPException(404, f"prompts.py not found at {_PROMPTS_PATH}")
    original = _PROMPTS_PATH.read_text()
    consts = _parse_prompt_constants(original)
    if name not in consts:
        raise HTTPException(404, f"Prompt constant '{name}' not found in prompts.py")

    info = consts[name]
    lines = original.splitlines(keepends=True)
    # Replace the assignment's source span [lineno, end_lineno] (1-based inclusive).
    start = info["lineno"] - 1
    end = info["end_lineno"]
    new_assignment = _render_prompt_assignment(name, req.content) + "\n"
    new_source = "".join(lines[:start]) + new_assignment + "".join(lines[end:])

    # Validate: must parse, must compile, and the constant must round-trip.
    try:
        reparsed = _parse_prompt_constants(new_source)
        compile(new_source, str(_PROMPTS_PATH), "exec")
    except SyntaxError as e:
        raise HTTPException(400, f"Edit would break prompts.py syntax: {e}")
    if name not in reparsed or reparsed[name]["value"] != req.content:
        raise HTTPException(
            400,
            "Edit did not round-trip cleanly (content mismatch after rewrite); aborted.",
        )

    _PROMPTS_PATH.write_text(new_source)
    return {"changed": True, "name": name, "path": str(_PROMPTS_PATH)}


# ──────────────────────────────────────────────────────────────────────────────
# Config endpoints — read/write tunable parameters in configs/default.yaml.
# default.yaml is the SINGLE SOURCE OF TRUTH for every runtime knob. Mirrors the
# prompt flow exactly: GET surfaces every leaf (value + type + inline/leading
# comment), PATCH rewrites ONE leaf in place (comments + indentation preserved),
# then the WHOLE settings tree is re-validated through Pydantic and the file is
# rolled back on any failure — so a bad edit can never leave the framework
# unloadable on next run. No magic numbers move into code: the yaml stays the
# source, the dashboard is just an editor over it.
# ──────────────────────────────────────────────────────────────────────────────
import yaml as _yaml

# Top-level sections deliberately left read-only in the dashboard. vector_store
# wiring (host/port/path/collections) changes the live store binding and would
# desync a running eval + dashboard; base_sop (seed asset dir + enable flag) is
# a startup-time wiring choice, not a runtime knob.
# They are still surfaced (so the page is complete) but flagged read_only so the
# UI blocks edits — and the PATCH endpoint refuses them as a hard backstop.
_CONFIG_READONLY_SECTIONS = {"vector_store", "base_sop"}


def _split_value_comment(rest: str) -> tuple[str, str]:
    """Split ``rest`` (everything after ``key:``) into (value_text, inline_comment).

    Honors single/double quotes so a ``#`` inside a quoted scalar is not mistaken
    for a comment. YAML requires whitespace before an inline ``#``, so we only
    treat ``#`` as a comment start when it follows whitespace (or is at col 0).
    The returned comment keeps its leading ``#``; value_text is stripped.
    """
    in_s = in_d = False
    for i, ch in enumerate(rest):
        if ch == "'" and not in_d:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
        elif ch == "#" and not in_s and not in_d and (i == 0 or rest[i - 1] in " \t"):
            return rest[:i].strip(), rest[i:].rstrip()
    return rest.strip(), ""


def _yaml_type_name(value: Any) -> str:
    """Map a parsed scalar to a UI-friendly type tag."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    return "str"


def _render_yaml_scalar(value: Any) -> str:
    """Render a Python scalar back to a YAML inline scalar string.

    Quotes strings only when a bare token would be re-parsed as a non-string
    (e.g. "3", "true", "null", "") or starts with a YAML-significant char. The
    final whole-file yaml.safe_load + Pydantic validation is the real guard, so
    this only needs to be correct, not exhaustive.
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    s = str(value)
    if s == "":
        return '""'
    try:
        reparsed = _yaml.safe_load(s)
    except Exception:
        reparsed = object()
    needs_quote = (
        reparsed != s                       # bare token would change type/value
        or s != s.strip()                   # leading/trailing whitespace
        or s[0] in "[]{}#&*!|>'\"%@`,"      # YAML-significant first char
    )
    return json.dumps(s, ensure_ascii=False) if needs_quote else s


def _parse_yaml_leaves(source: str) -> list[dict]:
    """Return one entry per scalar leaf in ``source`` (a mapping-only YAML file).

    Each entry: {path (dotted), key, section (top-level key), value, type,
    comment (inline), lead_comment (contiguous # block above), lineno}. Mapping
    parents (value continues on indented lines) are not leaves. Sequences are not
    expected in default.yaml and are skipped defensively.
    """
    leaves: list[dict] = []
    stack: list[tuple[int, str]] = []   # (indent, key)
    pending: list[str] = []             # contiguous leading comment lines
    key_re = re.compile(r"^(\s*)([^:\s#][^:]*):(.*)$")
    for idx, raw_line in enumerate(source.splitlines()):
        if not raw_line.strip():
            pending = []
            continue
        if raw_line.lstrip().startswith("#"):
            pending.append(raw_line.lstrip()[1:].strip())
            continue
        if raw_line.lstrip().startswith("-"):
            pending = []
            continue
        m = key_re.match(raw_line)
        if not m:
            pending = []
            continue
        indent = len(m.group(1))
        key = m.group(2).strip()
        rest = m.group(3)
        while stack and stack[-1][0] >= indent:
            stack.pop()
        path_parts = [k for _, k in stack] + [key]
        value_text, inline = _split_value_comment(rest)
        is_leaf = value_text != ""
        if is_leaf:
            try:
                parsed = _yaml.safe_load(value_text)
            except Exception:
                parsed = value_text
            leaves.append({
                "path": ".".join(path_parts),
                "key": key,
                "section": path_parts[0],
                "value": parsed,
                "type": _yaml_type_name(parsed),
                "comment": inline.lstrip("#").strip() if inline else "",
                "lead_comment": "\n".join(pending).strip(),
                "lineno": idx + 1,
            })
        else:
            stack.append((indent, key))
        pending = []
    return leaves


@app.get("/api/config")
async def list_config():
    """List every tunable leaf in default.yaml (the source of truth)."""
    if not _DEFAULT_CONFIG_PATH.exists():
        raise HTTPException(404, f"default.yaml not found at {_DEFAULT_CONFIG_PATH}")
    source = _DEFAULT_CONFIG_PATH.read_text()
    leaves = _parse_yaml_leaves(source)
    for leaf in leaves:
        leaf["read_only"] = leaf["section"] in _CONFIG_READONLY_SECTIONS
    return {"params": leaves, "total": len(leaves), "path": str(_DEFAULT_CONFIG_PATH)}


@app.patch("/api/config/{path:path}")
async def edit_config(path: str, req: ConfigEditRequest):
    """Overwrite one config leaf's value in default.yaml, in place.

    Safety mirrors the prompt editor: the target must already exist as a scalar
    leaf; the incoming value is coerced to the EXISTING leaf's type (so a string
    field stays a string, an int stays an int, a nullable field can go null or
    numeric); only that one line is rewritten (comment + indentation kept); then
    the WHOLE settings tree is re-loaded through Pydantic and the file is restored
    on any failure. A bad edit can never leave configs/default.yaml unloadable.
    """
    if not _DEFAULT_CONFIG_PATH.exists():
        raise HTTPException(404, f"default.yaml not found at {_DEFAULT_CONFIG_PATH}")
    original = _DEFAULT_CONFIG_PATH.read_text()
    leaves = _parse_yaml_leaves(original)
    target = next((l for l in leaves if l["path"] == path), None)
    if target is None:
        raise HTTPException(404, f"Config parameter '{path}' not found in default.yaml")
    if target["section"] in _CONFIG_READONLY_SECTIONS:
        raise HTTPException(
            403,
            f"Section '{target['section']}' is read-only in the dashboard "
            f"(changing it can desync a running store/process). Edit default.yaml directly.",
        )

    # Coerce the incoming value to the existing leaf's type. Strings from the UI
    # are interpreted; an already-typed JSON scalar is used as-is.
    raw = req.value
    existing_type = target["type"]
    try:
        coerced = _coerce_config_value(raw, existing_type)
    except (ValueError, TypeError) as e:
        raise HTTPException(400, f"Value '{raw}' is not a valid {existing_type}: {e}")

    # Rewrite ONLY the target line, preserving indentation and inline comment.
    lines = original.splitlines(keepends=True)
    li = target["lineno"] - 1
    orig_line = lines[li]
    indent = orig_line[: len(orig_line) - len(orig_line.lstrip())]
    inline = target["comment"]
    rendered = _render_yaml_scalar(coerced)
    new_line = f"{indent}{target['key']}: {rendered}"
    if inline:
        new_line += f"  # {inline}"
    new_line += "\n"
    new_source = "".join(lines[:li]) + new_line + "".join(lines[li + 1:])

    # Validate stage 1: the candidate must still parse as YAML and the leaf must
    # round-trip to exactly the coerced value (no silent corruption of the line).
    try:
        reparsed_tree = _yaml.safe_load(new_source)
    except Exception as e:
        raise HTTPException(400, f"Edit would break default.yaml syntax: {e}")
    if _yaml_lookup(reparsed_tree, path) != coerced:
        raise HTTPException(
            400, "Edit did not round-trip cleanly (value mismatch after rewrite); aborted."
        )

    # Validate stage 2: write the candidate, then re-load the WHOLE settings tree
    # through Pydantic (the same path the framework uses at startup). On ANY
    # failure restore the original file so the framework stays loadable.
    from ouroboros.core import config as _cfg
    _DEFAULT_CONFIG_PATH.write_text(new_source)
    try:
        _cfg.OuroborosSettings.from_yaml()
    except Exception as e:
        _DEFAULT_CONFIG_PATH.write_text(original)
        raise HTTPException(400, f"Edit rejected by config schema validation: {e}")

    # Reset the cached singleton so subsequent dashboard reads see the new value.
    _cfg._settings = None
    return {"changed": True, "path": path, "value": coerced, "file": str(_DEFAULT_CONFIG_PATH)}


def _coerce_config_value(raw: Any, existing_type: str) -> Any:
    """Coerce a UI-supplied value to the leaf's existing YAML type.

    - str fields keep the raw string verbatim (so "" stays "", "python" stays
      "python") — never yaml-interpreted, which would turn "" into None.
    - an explicit null / none / blank on a NON-string leaf means None; the
      whole-tree Pydantic validation rejects+rolls back if the field is really
      non-nullable. This lets a nullable knob (judge.max_tokens) flip number<->null.
    - bool/int/float parse from string or pass through a matching JSON scalar.
    - a leaf currently holding null lets YAML infer the new type.
    """
    if existing_type == "str":
        return "" if raw is None else str(raw)
    # For numeric / nullable leaves, an explicit null/none/blank means None. The
    # whole-tree Pydantic validation is the real guard: if the field is actually
    # non-nullable, None is rejected there and the file is rolled back. This is
    # what lets a nullable knob (e.g. judge.max_tokens) flip between a number and
    # null even though the inferred type follows its CURRENT value.
    if isinstance(raw, str) and raw.strip().lower() in ("null", "none", "~", ""):
        return None
    if existing_type == "bool":
        if isinstance(raw, bool):
            return raw
        s = str(raw).strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off"):
            return False
        raise ValueError("expected a boolean")
    if existing_type == "int":
        if isinstance(raw, bool):
            raise ValueError("expected an integer, got a boolean")
        return int(str(raw).strip())
    if existing_type == "float":
        return float(str(raw).strip())
    # existing_type == "null": let YAML infer (None / int / float / str).
    if isinstance(raw, str):
        return _yaml.safe_load(raw)
    return raw


def _yaml_lookup(tree: Any, dotted: str) -> Any:
    """Walk a parsed YAML tree by a dotted path; None if any segment is missing."""
    cur = tree
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


# ──────────────────────────────────────────────────────────────────────────────
# Chat endpoints — drive a Ouroboros task from a chat message, in-process.
# This is what lets the dashboard START tasks (not just observe). A chat message
# becomes a Task that runs through the UNCHANGED Worker.run() pipeline via the
# shared ChatRunner runtime. Progress streams into the SAME snapshot files
# index.html already polls (results/log/ouroboros_index.json + tasks/<slug>.json), so
# the existing dashboard renders chat-task trajectories with zero changes.
#
# SECURITY NOTE: a chat task runs an agent that executes sandboxed code, hits the
# network, and mutates evolution assets. These endpoints are UNAUTHENTICATED and
# CORS is wide-open — fine for a trusted internal demo, but add auth + upload
# limits before exposing this publicly.
# ──────────────────────────────────────────────────────────────────────────────
_UPLOAD_DIR = _FRAMEWORK_DIR / "results" / "log" / "uploads"
# Uploaded media, keyed by an id we hand back to the client. Process-local; the
# files persist on disk under _UPLOAD_DIR.
_UPLOADS: dict[str, dict] = {}
# Conservative media-type inference by extension (kept tiny on purpose).
_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
_AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac"}


def _media_type_for(suffix: str) -> str:
    s = suffix.lower()
    if s in _VIDEO_EXTS:
        return "video"
    if s in _IMAGE_EXTS:
        return "image"
    if s in _AUDIO_EXTS:
        return "audio"
    return "file"


@app.post("/api/upload")
async def upload_media(file: UploadFile = File(...)):
    """Accept one media file for a chat task; return a media_id + descriptor.

    Files land under results/log/uploads/<media_id><ext>. The id is referenced
    by /api/chat's media_ids so the JSON chat body stays small.
    """
    import uuid as _uuid

    _UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    media_id = _uuid.uuid4().hex[:16]
    suffix = Path(file.filename or "").suffix
    dest = _UPLOAD_DIR / f"{media_id}{suffix}"
    try:
        data = await file.read()
        await asyncio.to_thread(dest.write_bytes, data)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"Failed to store upload: {e}")
    descriptor = {
        "media_id": media_id,
        "type": _media_type_for(suffix),
        "path": str(dest),
        "filename": file.filename or dest.name,
        "size": len(data),
    }
    _UPLOADS[media_id] = descriptor
    return descriptor


@app.post("/api/chat")
async def start_chat(req: ChatRequest):
    """Start a Ouroboros task from a chat message. Returns identifiers immediately;
    the task runs in the background and streams into the dashboard snapshots."""
    msg = (req.message or "").strip()
    if not msg:
        raise HTTPException(400, "Empty message.")
    # Resolve any referenced uploads into media descriptors for the Task context.
    media: list[dict] = []
    for mid in req.media_ids or []:
        d = _UPLOADS.get(mid)
        if d is None:
            raise HTTPException(404, f"Unknown media_id '{mid}' (upload it first).")
        media.append(d)

    from chat_runner import ChatRunner

    runner = ChatRunner.instance()
    try:
        info = await runner.submit(msg, media=media)
    except Exception as e:  # noqa: BLE001
        # Surface build/health failures (e.g. embedding broken) to the client
        # instead of silently 500-ing with no context.
        raise HTTPException(500, f"Failed to start task: {e}")
    return info


@app.get("/api/chat/{task_id}")
async def get_chat(task_id: str):
    """Poll a chat task's terminal state (status/outcome/final_answer).

    Live progress (plan, steps, judge, evolution) is in the snapshot files the
    dashboard polls; this endpoint just reports the chat-level result so a chat
    UI can show the final answer when done.
    """
    from chat_runner import ChatRunner

    rec = ChatRunner.instance().status(task_id)
    if rec is None:
        raise HTTPException(404, f"Unknown chat task '{task_id}'.")
    return rec


_FREEZE_KINDS = ("tools", "skills", "memory")


@app.get("/api/freeze")
async def get_freeze():
    """Current freeze state of the three evolved-asset kinds (live singleton)."""
    from ouroboros.core.config import get_settings

    fa = get_settings().manager.evolution.freeze_assets
    return {"freeze_assets": {k: bool(getattr(fa, k)) for k in _FREEZE_KINDS}}


@app.patch("/api/freeze")
async def set_freeze(req: FreezeToggleRequest):
    """Flip one freeze switch and have it take effect on the NEXT chat task.

    Two writes, both needed:
      1) Mutate the LIVE settings singleton in place. The Manager holds a
         reference to settings.manager.evolution.freeze_assets (self._freeze), and the
         Worker reads get_settings() fresh each task — so an in-place flip is
         picked up by the next dashboard chat task with NO restart. (We must
         NOT reset the settings singleton here: that would rebind the object
         and desync the Manager's cached reference.)
      2) Persist the same value into default.yaml so it survives a restart and
         a separate `run_eval` process reads it. The YAML leaf is rewritten in
         place (comment/indent kept), then the whole tree is re-validated; on
         any failure the file is restored.
    """
    if req.kind not in _FREEZE_KINDS:
        raise HTTPException(400, f"kind must be one of {_FREEZE_KINDS}, got '{req.kind}'")

    # 1) live in-place flip (affects the next chat task immediately).
    from ouroboros.core.config import get_settings

    get_settings().manager.evolution.freeze_assets.__dict__[req.kind] = bool(req.frozen)

    # 2) persist to default.yaml (best-effort, validated + rolled back on error).
    path = f"manager.evolution.freeze_assets.{req.kind}"
    if _DEFAULT_CONFIG_PATH.exists():
        original = _DEFAULT_CONFIG_PATH.read_text()
        leaves = _parse_yaml_leaves(original)
        target = next((l for l in leaves if l["path"] == path), None)
        if target is not None:
            lines = original.splitlines(keepends=True)
            li = target["lineno"] - 1
            orig_line = lines[li]
            indent = orig_line[: len(orig_line) - len(orig_line.lstrip())]
            inline = target["comment"]
            new_line = f"{indent}{target['key']}: {'true' if req.frozen else 'false'}"
            if inline:
                new_line += f"  # {inline}"
            new_line += "\n"
            new_source = "".join(lines[:li]) + new_line + "".join(lines[li + 1:])
            _DEFAULT_CONFIG_PATH.write_text(new_source)
            try:
                _yaml.safe_load(new_source)
            except Exception:
                _DEFAULT_CONFIG_PATH.write_text(original)

    return {"changed": True, "kind": req.kind, "frozen": bool(req.frozen)}


# ──────────────────────────────────────────────────────────────────────────────
# Memory-tags endpoints — read/write configs/memory_tags.json (the OPTIONAL
# memory tagging taxonomy, see config.MemoryTagsConfig / technical_report 6.20).
# Whole-document replace (the doc is a small nested tree: axes -> {description,
# values{tag:def}}, plus apply_to / multi_value / lesson_format). The frontend's
# structured editor (add/remove axes & tags, edit keys+values) builds the full
# doc and PUTs it. Safety mirrors the prompt/config editors: the candidate is
# validated through MemoryTagsConfig IN MEMORY first; only on success is it
# written, and the original is restored on any failure — a bad edit can never
# leave the framework unable to load the taxonomy. An empty doc ({}) is allowed
# and disables tagging (identical to deleting the file), per the schema.
# ──────────────────────────────────────────────────────────────────────────────
_CORE_MEMORY_TAGS_PATH = _FRAMEWORK_DIR / "configs" / "memory_tags.json"


def _memory_tags_path() -> Path:
    """Resolve the displayed dataset's taxonomy without changing runtime patches."""
    try:
        from ouroboros.core.config import get_settings
        from ouroboros.core import patch as _patch

        ds = _active_dataset()
        if ds:
            ds_cfg = get_settings().datasets.get(ds)
            patch_name = getattr(ds_cfg, "patch", "") if ds_cfg is not None else ""
            if patch_name:
                info = _patch.active_patch()
                if info is not None and info.name == patch_name and info.memory_tags_path:
                    p = Path(info.memory_tags_path)
                    if not p.is_absolute():
                        p = _FRAMEWORK_DIR / info.memory_tags_path
                    return p
                p = _FRAMEWORK_DIR / "patch" / f"{patch_name}_patch" / "memory_tags.json"
                if p.is_file():
                    return p
    except Exception as e:  # noqa: BLE001 — resolver must never be fatal
        logger.warning(f"Could not resolve patch memory_tags path ({e}); using core configs/.")
    return _CORE_MEMORY_TAGS_PATH


@app.get("/api/memory_tags")
async def get_memory_tags():
    """Return the raw memory_tags.json document (or {} if absent)."""
    path = _memory_tags_path()
    if not path.exists():
        return {"data": {}, "path": str(path), "exists": False}
    try:
        data = json.loads(path.read_text())
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"memory_tags.json is unreadable: {e}")
    return {"data": data, "path": str(path), "exists": True}


@app.put("/api/memory_tags")
async def put_memory_tags(req: MemoryTagsSaveRequest):
    """Persist the full memory_tags document, validated + rolled back on failure.

    Mirrors the config editor's safety: the candidate doc must (1) be a JSON
    object, (2) construct a valid MemoryTagsConfig (dropping `_`-prefixed keys
    exactly like config.from_yaml does), and (3) re-load cleanly through the
    whole settings tree. On ANY failure the original file is restored.
    """
    data = req.data
    if not isinstance(data, dict):
        raise HTTPException(400, "memory_tags must be a JSON object.")

    # Validate the taxonomy in isolation first (cheap, precise error messages).
    from ouroboros.core import config as _cfg
    try:
        _cfg.MemoryTagsConfig(
            **{k: v for k, v in data.items() if not k.startswith("_")}
        )
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Invalid memory_tags taxonomy: {e}")

    # Write back to WHICHEVER file the GET read (the active patch's taxonomy, or
    # the core configs/ file when no patch supplies one) — so edits round-trip.
    path = _memory_tags_path()
    original = path.read_text() if path.exists() else None
    new_text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(new_text)
    # Full-tree reload (the path the framework uses at startup) as the real guard.
    try:
        _cfg.OuroborosSettings.from_yaml()
    except Exception as e:  # noqa: BLE001
        if original is not None:
            path.write_text(original)
        else:
            try:
                path.unlink()
            except Exception:
                pass
        raise HTTPException(400, f"Edit rejected by config validation: {e}")

    _cfg._settings = None  # reset cached singleton so later reads see new values
    return {"saved": True, "path": str(path)}


# ──────────────────────────────────────────────────────────────────────────────
# Trajectory endpoints — delete persisted task trajectories from disk.
#
# A "trajectory" is the on-disk record of one task run that the dashboard task
# grid lists and replays. Deleting it removes BOTH the source-of-truth file
# (results/<dataset>/trajectories/<stem>.json — what `check` rebuilds the grid
# from and what `--resume` skips) AND the derived dashboard artifacts (the
# tasks/<slug>.json replay snapshot + the ouroboros_index.json grid row), so a deleted
# task disappears from the grid immediately and is re-run on the next --resume.
#
# `item_id` here is the trajectory file STEM exactly as the grid carries it:
# a final is "<id>", a discarded replan attempt is "<id>.attemptN". For a final,
# cascade_attempts also sweeps its sibling "<id>.attemptN" snapshots so the task
# is fully cleared. base/seed assets are unaffected — this only touches run
# outputs under results/, never .sea/ or base_SOP/.
# ──────────────────────────────────────────────────────────────────────────────
def _results_root() -> Path:
    """results/ root, honoring OURO_DATA_ROOT exactly like run_eval/check do."""
    from ouroboros.core.config import get_data_root
    return get_data_root() / "results"


def _safe_stem(item_id: str) -> str:
    """Reject anything that isn't a bare file stem (no path traversal).

    The grid's item_id is a sanitized id (optionally with a ``.attemptN`` suffix);
    a separator or ``..`` means a malformed/hostile ref, so we refuse rather than
    risk escaping the trajectories dir.
    """
    s = (item_id or "").strip()
    if not s or "/" in s or "\\" in s or ".." in s:
        raise HTTPException(400, f"Invalid trajectory id: {item_id!r}")
    return s


def _slug_for(stem: str) -> str:
    """Filesystem-safe slug, mirroring run_eval's tasks/<slug>.json naming."""
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in stem) or "task"


@app.delete("/api/trajectories")
async def delete_trajectories(req: TrajectoryDeleteRequest):
    """Batch-delete task trajectories (file + replay snapshot + grid row).

    For each {dataset, item_id}: remove results/<dataset>/trajectories/<stem>.json,
    the tasks/<slug>.json replay snapshot, and the matching ouroboros_index.json row.
    Finals (no .attempt suffix) also sweep their sibling failed-attempt snapshots
    when cascade_attempts is true. Missing files are skipped (idempotent).
    """
    if not req.items:
        raise HTTPException(400, "No trajectories provided")

    from ouroboros.core.config import get_dataset_log_dir
    results_root = _results_root()

    removed_traj: list[str] = []
    removed_snaps: list[str] = []
    # Index rows are keyed by (dataset, stem); collect every stem we removed so we
    # can drop the corresponding grid rows in one rewrite at the end. The grid is
    # now per-dataset (results/log/<dataset>/), so track which datasets we touched.
    removed_keys: set[tuple[str, str]] = set()
    touched_datasets: set[str] = set()

    def _remove_one(dataset: str, stem: str) -> None:
        traj_dir = results_root / dataset / "trajectories"
        traj_file = traj_dir / f"{stem}.json"
        # Guard: the resolved file must stay inside this dataset's trajectories dir.
        try:
            if traj_dir.resolve() not in traj_file.resolve().parents:
                raise HTTPException(400, f"Refusing to delete outside trajectories dir: {stem!r}")
        except HTTPException:
            raise
        except Exception:
            pass
        if traj_file.is_file():
            traj_file.unlink()
            removed_traj.append(str(traj_file))
        # Per-dataset replay snapshot: results/log/<dataset>/tasks/<slug>.json.
        snap = get_dataset_log_dir(dataset) / "tasks" / f"{_slug_for(stem)}.json"
        if snap.is_file():
            snap.unlink()
            removed_snaps.append(str(snap))
        removed_keys.add((dataset, stem))
        touched_datasets.add(dataset)

    for ref in req.items:
        dataset = _safe_stem(ref.dataset)  # dataset name is also a bare token
        stem = _safe_stem(ref.item_id)
        _remove_one(dataset, stem)
        # Cascade: a final ("<id>") sweeps its discarded "<id>.attemptN" siblings.
        if req.cascade_attempts and ".attempt" not in stem:
            traj_dir = results_root / dataset / "trajectories"
            if traj_dir.is_dir():
                for sib in sorted(traj_dir.glob(f"{stem}.attempt*.json")):
                    _remove_one(dataset, sib.stem)

    # Rewrite each TOUCHED dataset's ouroboros_index.json: drop every removed
    # (dataset, item_id) row so the grid reflects the deletion immediately (don't
    # wait for a `check` rebuild). The index is per-dataset now, so a delete of a
    # skills task only rewrites skills' index, never lifelong's.
    dropped_rows = 0
    for ds in touched_datasets:
        index_path = get_dataset_log_dir(ds) / "ouroboros_index.json"
        if not index_path.is_file():
            continue
        try:
            index = json.loads(index_path.read_text())
        except Exception:
            index = None
        if isinstance(index, dict) and isinstance(index.get("tasks"), list):
            before = len(index["tasks"])
            index["tasks"] = [
                t for t in index["tasks"]
                if (str(t.get("dataset", "")), str(t.get("item_id", ""))) not in removed_keys
            ]
            dropped_rows += before - len(index["tasks"])
            try:
                index_path.write_text(json.dumps(index, indent=2, ensure_ascii=False))
            except OSError as e:
                # Trajectory files were already unlinked above, but the index
                # rewrite failed (commonly Errno 122 EDQUOT — disk quota full,
                # not whole-volume full). Surface a structured JSON error with a
                # readable hint instead of letting the raw OSError become a bare
                # text 500 (which the frontend's resp.json() then chokes on with
                # "Unexpected token I in JSON" = the "Internal Server Error" body).
                raise HTTPException(
                    507,
                    f"Deleted {len(removed_traj)} trajectory file(s) but failed to "
                    f"rewrite {index_path.name} (disk quota or permissions?): {e}. "
                    f"Grid rows may be stale until the index is rebuilt.",
                ) from e

    return {
        "deleted_trajectories": len(removed_traj),
        "deleted_snapshots": len(removed_snaps),
        "dropped_index_rows": dropped_rows,
        "trajectory_paths": removed_traj,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Static file mount (must be LAST so /api/ routes take priority)
# ──────────────────────────────────────────────────────────────────────────────
def _setup_static(app: FastAPI, static_root: str):
    """Mount the static file directory — same root as the old http.server."""
    app.mount("/", StaticFiles(directory=static_root, html=True), name="static")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Ouroboros Dashboard API Server")
    parser.add_argument("--port", type=int, default=8899)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument(
        "--static-root", type=str, default=None,
        help="Root directory for static files (default: project root, 2 levels up from code/ouroboros-framework/)"
    )
    args = parser.parse_args()

    # Static root: project root (<project>/code/ouroboros-framework -> <project>)
    # so URLs like /code/ouroboros-framework/dashboard/ and
    # /code/ouroboros-framework/results/ work, and media under <project>/dataset/
    # stays reachable.
    static_root = args.static_root or str(_FRAMEWORK_DIR.parents[1])
    _setup_static(app, static_root)

    logger.info(f"Starting dashboard server on {args.host}:{args.port}")
    logger.info(f"Static root: {static_root}")
    logger.info(f"Dashboard: http://localhost:{args.port}/code/ouroboros-framework/dashboard/")

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

"""Build the Manager / Judge / stores for one asset pool and run the MCP operations."""
from __future__ import annotations

import asyncio
import logging
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

logger = logging.getLogger("ouroboros_mcp")

MCP_ROOT = Path(__file__).resolve().parent.parent
RESOURCE_ROOT = Path(__file__).resolve().parent / "resources"
PACKAGED_CONFIG = RESOURCE_ROOT / "default_config.yaml"
DEFAULT_CONFIG = MCP_ROOT / "config.yaml"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def default_data_root() -> Path:
    root = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share").expanduser()
    return (root / "ouroboros-mcp").resolve()


@dataclass
class McpConfig:
    raw: dict
    base_dir: Path
    pool_name: str = "default"
    # The framework resolves file assets below ``<data_root>/.sea/<pool>``.
    # Keep the MCP fallback at its data root so omitted ``pool.dir`` cannot
    # create a second, MCP-specific ``.pool/.sea`` hierarchy.
    pool_dir: Path = field(default_factory=lambda: MCP_ROOT)

    def section(self, name: str) -> dict:
        return dict(self.raw.get(name) or {})

    def path(self, value: str) -> Path:
        p = Path(os.path.expanduser(value))
        return p if p.is_absolute() else (self.base_dir / p).resolve()


def load_config(path: Optional[str] = None, *, pool_name: Optional[str] = None,
                pool_dir: Optional[str] = None) -> McpConfig:
    explicit = path or os.environ.get("OURO_MCP_CONFIG")
    cfg_path = Path(explicit).expanduser().resolve() if explicit else (
        DEFAULT_CONFIG if DEFAULT_CONFIG.is_file() else PACKAGED_CONFIG
    )
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    cfg = McpConfig(raw=raw, base_dir=cfg_path.parent)
    pool = cfg.section("pool")
    cfg.pool_name = pool_name or os.environ.get("OURO_MCP_POOL") or pool.get("name") or "default"
    data_dir = pool_dir or os.environ.get("OURO_MCP_POOL_DIR")
    if data_dir:
        cfg.pool_dir = cfg.path(data_dir)
    elif cfg_path == PACKAGED_CONFIG:
        cfg.pool_dir = default_data_root()
    else:
        cfg.pool_dir = cfg.path(pool.get("dir") or "./")
    if (cfg.section("evolve").get("tools")):
        raise ValueError("evolve.tools is not supported yet; set it to false")
    return cfg


def load_env_file(path: Path) -> None:
    """Process env wins over the file, same as the framework's own .env loading."""
    if not path.exists():
        logger.warning(f"env file {path} not found; relying on the process environment")
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


def settings_overrides(cfg: McpConfig, sea_dir: Path) -> dict:
    llm, emb, evolve = cfg.section("llm"), cfg.section("embedding"), cfg.section("evolve")
    ret, gov = cfg.section("retrieval"), cfg.section("governance")
    out: dict[str, Any] = {}

    llm_leaves: dict[str, Any] = {}
    if llm.get("model"):
        llm_leaves["default_model"] = llm["model"]
    for key in ("api_key_env", "base_url_env"):
        if llm.get(key):
            llm_leaves[key] = llm[key]
    if "api_key_env" in llm_leaves:
        llm_leaves["api_key"] = os.environ.get(llm_leaves["api_key_env"], "")
    if "base_url_env" in llm_leaves:
        llm_leaves["base_url"] = os.environ.get(llm_leaves["base_url_env"], "")
    if llm_leaves:
        out["llm"] = llm_leaves
    roles = {role: {**llm_leaves, "default_model": llm[f"{role}_model"]}
             for role in ("manager", "judge") if llm.get(f"{role}_model")}
    if roles:
        out["role_llm"] = roles

    out["embedding"] = {k: emb[k] for k in ("local_model", "dimensions", "backend") if k in emb}
    model = str(emb.get("local_model") or DEFAULT_EMBEDDING_MODEL)
    if model.startswith((".", "~", "/")) or (cfg.base_dir / model).exists():
        model = str(cfg.path(model))
    out["embedding"]["local_model"] = model

    qdrant = str(cfg.section("pool").get("qdrant") or "local")
    if qdrant == "local":
        out["vector_store"] = {"path": str(sea_dir / "qdrant")}
    else:
        host, _, port = qdrant.partition(":")
        out["vector_store"] = {"path": "", "host": host, "port": int(port or 6333)}

    # Keyword pack (on unless the config says false): keyword recall also matches each
    # memory's pack words and ranks its pool by keyword rarity; writes keep the packs.
    keyword_pack = bool(ret.get("keyword_pack", True))
    retrieval = {
        "candidate_budget_strategic": ret.get("memory_strategic"),
        "candidate_budget_procedural": ret.get("memory_procedural"),
        "candidate_budget_tool": ret.get("memory_tool"),
        "candidate_budget_base": ret.get("memory_base", 6),
        "skill_top_k": ret.get("skill_top_k"),
        "max_inject_memory": ret.get("max_inject_memory"),
        "memory_min_cosine": ret.get("memory_min_cosine"),
        "skill_min_cosine": ret.get("skill_min_cosine"),
        "skill_temperature": ret.get("skill_temperature"),
        "sampling": {**({"temperature": ret["temperature"]} if "temperature" in ret else {}),
                     "keyword_rank": "rarity" if keyword_pack else "store"},
    }
    evolution = {
        "asset_feedback_mode": "subtask",
        "freeze_assets": {"memory": not evolve.get("memory", True),
                          "skills": not evolve.get("skills", True), "tools": True},
        "memory_vault": {**({"merge_interval": gov["merge_interval"]} if "merge_interval" in gov else {}),
                         "keyword_pack": keyword_pack},
        "memory_governance": {k: gov[src] for k, src in (("interval", "governance_interval"),
                                                          ("bucket_sweep_interval", "bucket_interval"))
                              if src in gov},
        "skill_compaction": ({"interval": gov["compaction_interval"]} if "compaction_interval" in gov else None),
    }
    out["manager"] = {
        "retrieval": {k: v for k, v in retrieval.items() if v is not None},
        "evolution": {k: v for k, v in evolution.items() if v not in (None, {})},
    }
    return out


class Runtime:
    """One pool, one process. Every MCP tool is a method here."""

    def __init__(self, cfg: McpConfig):
        self.cfg = cfg
        self._sweep_lock = asyncio.Lock()
        self._counted_tasks: set[str] = set()

    async def start(self) -> "Runtime":
        cfg = self.cfg
        load_env_file(cfg.path(cfg.raw.get("env_file") or "./.env"))
        cfg.pool_dir.mkdir(parents=True, exist_ok=True)
        os.environ["OURO_DATA_ROOT"] = str(cfg.pool_dir)

        from ouroboros_mcp._engine.core import patch
        from ouroboros_mcp._engine.core.config import (
            apply_config_overrides, apply_environment_overrides, get_qdrant_collection,
            get_sea_dir, reset_settings,
        )
        from ouroboros_mcp._engine.core.embeddings import EmbeddingClient
        from ouroboros_mcp._engine.core.llm import LLMClient
        from ouroboros_mcp._engine.evolution.memory_vault import MemoryVault
        from ouroboros_mcp._engine.evolution.skill_packer import SkillPacker
        from ouroboros_mcp._engine.runtime.judge import Judge

        from ouroboros_mcp.deliveries import DeliveryLog
        from ouroboros_mcp.manager import McpManager, McpToolRegistry

        settings = reset_settings()
        patch.clear()
        self.sea_dir = get_sea_dir(cfg.pool_name)
        self.sea_dir.mkdir(parents=True, exist_ok=True)
        apply_config_overrides(settings_overrides(cfg, self.sea_dir), settings)
        apply_environment_overrides(settings)

        self.llm = LLMClient()
        self.embedding = EmbeddingClient()
        await self.embedding.health_check()
        self.registry = McpToolRegistry(data_dir=str(self.sea_dir / "tools"))
        self.packer = SkillPacker(data_dir=str(self.sea_dir / "skills"), llm_client=self.llm,
                                  embedding_client=self.embedding)
        self.vault = MemoryVault(
            llm_client=self.llm, embedding_client=self.embedding,
            collection_name=get_qdrant_collection(settings.vector_store.collection_memories, cfg.pool_name),
        )
        self.manager = McpManager(llm_client=self.llm, memory_vault=self.vault, skill_packer=self.packer,
                                  tool_registry=self.registry, tool_forge=None)
        self.judge = Judge(llm_client=self.llm)
        self.deliveries = DeliveryLog(self.sea_dir / "deliveries.jsonl")
        self.settings = settings
        logger.info(f"ouroboros-mcp ready: {self.describe()}")
        return self

    def close(self) -> None:
        """Close the pool's Qdrant client before Python starts shutting down."""
        vault = getattr(self, "vault", None)
        if vault is not None:
            vault._store._client.close()

    def describe(self) -> dict:
        s = self.settings
        roles = {r: c.default_model for r, c in s.role_llm.items()}
        frz = s.manager.evolution.freeze_assets
        return {
            "pool": self.cfg.pool_name, "pool_dir": str(self.sea_dir),
            "qdrant": s.vector_store.path or f"{s.vector_store.host}:{s.vector_store.port}",
            "llm": s.llm.default_model, "role_llm": roles,
            "api_key_set": bool(s.llm.api_key),
            "embedding": s.embedding.local_model,
            "evolve": {"memory": not frz.memory, "skills": not frz.skills, "tools": False},
        }

    # ------------------------------------------------------------------ push
    async def retrieve(self, query: str, *, scene: str = "", keywords: Optional[list[str]] = None,
                       tags: Optional[dict] = None, task: str = "") -> dict:
        from ouroboros_mcp._engine.core.schemas import Task
        from ouroboros_mcp.deliveries import memory_snapshot, skill_snapshot

        if not (query or "").strip():
            raise ValueError("query must be non-empty")
        self.manager.refresh_stores()
        keywords = [k for k in (keywords or []) if str(k).strip()]
        planned = False
        if not scene and not keywords:
            plan = await self.manager.deliver_for_plan(Task(query=task or query))
            scene, keywords, planned = plan.scene, list(plan.keywords or []), True
        ctx = await self.manager.deliver(query, task_query=task, scene=scene, keywords=keywords,
                                         tags=tags, already_stated=task)
        if ctx.memory_ids:
            await self.manager.record_memory_feedback(ctx.memory_ids, False, {}, record_outcome=False)
        skills = [s for s in (self.packer.get_skill(i["name"]) for i in ctx.skill_items) if s is not None]
        delivery_id = self.deliveries.record(
            kind="retrieve", query=query, scene=scene, keywords=keywords,
            memories=[memory_snapshot(m) for m in ctx.memory_items],
            skills=[skill_snapshot(s) for s in skills],
        )
        return {
            "delivery_id": delivery_id,
            "context": "\n\n".join(p for p in (ctx.memory_context, ctx.skill_context) if p),
            "memories": [{"id": m["id"], "type": m["type"], "content": m["content"]} for m in ctx.memory_items],
            "skills": [{"name": s["name"], "abstract": s["abstract"]} for s in ctx.skill_items],
            "scene": scene, "keywords": keywords, "scene_generated": planned,
            "curation_fallback": ctx.curation_fallback,
        }

    async def search_memory(self, query: str, keywords: Optional[list[str]] = None) -> dict:
        self.manager.refresh_stores()
        text, snapshots = await self.manager.search_memory_for_worker(query, keywords, return_snapshot=True)
        if snapshots:
            await self.manager.record_memory_feedback(
                list(dict.fromkeys(s["ref"] for s in snapshots)), False, {}, record_outcome=False)
        delivery_id = self.deliveries.record(kind="search_memory", query=query, keywords=keywords or [],
                                             memories=snapshots, skills=[])
        return {"delivery_id": delivery_id, "context": text,
                "memories": [{"id": s["ref"], "type": s["type"], "content": s["content"]} for s in snapshots]}

    # --------------------------------------------------------------- distill
    async def distill(self, task: str, trajectory: Any, *, outcome: Optional[str] = None,
                      final_answer: str = "", diagnosis: str = "",
                      delivery_ids: Optional[list[str]] = None, ground_truth: Optional[str] = None,
                      verifier_score: Optional[dict] = None, tools: Any = None,
                      task_id: Optional[str] = None) -> dict:
        from ouroboros_mcp import adapters
        from ouroboros_mcp.manager import external_tools, reset_external_tools

        mtask = adapters.make_task(task, ground_truth=ground_truth, task_id=task_id)
        steps = adapters.to_steps(trajectory)
        if not steps and not final_answer:
            raise ValueError("trajectory and final_answer are both empty; nothing to distill")
        parsed = adapters.parse_outcome(outcome)
        tip = ""
        graded = False
        if parsed is None:
            if mtask.ground_truth is None:
                raise ValueError("outcome is required when no ground_truth is given")
            verdict = await self.judge.grade_task(mtask, steps, final_answer or None)
            parsed, diagnosis, tip, graded = verdict.outcome, diagnosis or verdict.diagnosis, verdict.memory, True
        score = adapters.score_record(verifier_score)
        assets, unknown = self.deliveries.assets_in_play(delivery_ids or [])
        keywords = self.deliveries.keywords(delivery_ids or [])
        self.manager.refresh_stores()

        report: dict[str, Any] = {"task_id": mtask.id, "outcome": parsed.value, "graded_by_judge": graded,
                                  "unknown_delivery_ids": unknown}
        frz = self.settings.manager.evolution.freeze_assets
        if not frz.memory and steps:
            lessons = await self.manager.distill_subtask_lessons(mtask.query, steps, assets)
            report["subtask_lessons"] = await self.manager._write_distilled_lessons(
                mtask, lessons, keywords=keywords)

        exp = adapters.make_experience(mtask, steps, parsed, final_answer=final_answer,
                                       diagnosis=diagnosis, verifier_score=score)
        exp.keywords = keywords  # the task-end memory's keyword pack draws on these
        verdict = adapters.make_verdict(parsed, diagnosis, tip)
        described = _tool_descriptions(tools)
        token = external_tools([*adapters.tool_names_in(steps), *described], described)
        try:
            exp = await self.manager.commit(mtask, exp, verdict, assets)
        finally:
            reset_external_tools(token)
        report["task_memories"] = list(exp.distilled_principles)
        report["skills"] = exp.asset_production

        if not frz.memory:
            merge = await self.manager.merge_memory_pairs(scope_task_ids={mtask.id})
            report["merge"] = {k: merge.get(k, 0) for k in ("pairs_reviewed", "merged", "kept")}
        report["governance"] = await self._after_episode(mtask.id)
        return report

    # ----------------------------------------------------------------- label
    async def label(self, task: str, trajectory: Any, ground_truth: str, delivery_ids: list[str], *,
                    final_answer: str = "", task_id: Optional[str] = None) -> dict:
        from ouroboros_mcp import adapters

        if ground_truth is None or not str(ground_truth).strip():
            raise ValueError("label needs a ground_truth")
        if not delivery_ids:
            raise ValueError("label needs the delivery_ids of the assets to judge")
        mtask = adapters.make_task(task, ground_truth=ground_truth, task_id=task_id)
        steps = adapters.to_steps(trajectory)
        assets, unknown = self.deliveries.assets_in_play(delivery_ids)
        report: dict[str, Any] = {"task_id": mtask.id, "unknown_delivery_ids": unknown}
        if not any(assets.values()):
            report["status"] = "no_assets"
            return report
        verdict = await self.judge.grade_task(mtask, steps, final_answer or None)
        exp = adapters.make_experience(mtask, steps, verdict.outcome, final_answer=final_answer,
                                       diagnosis=verdict.diagnosis)
        review = await self.manager.review_task_assets(mtask, exp, verdict, self.judge, assets)
        report.update(
            outcome=verdict.outcome.value, diagnosis=verdict.diagnosis, status=review["status"],
            labels=[{"kind": av["kind"], "ref": av["ref"], "contribution": av.get("contribution", "neutral"),
                     "action": av.get("action", "keep"), "evidence": av.get("evidence", "")}
                    for av in review["asset_verdicts"]],
            amendments=review["executed_actions"], stale_assets=review["stale_assets"],
        )
        report["governance"] = await self._after_episode(mtask.id)
        return report

    # ------------------------------------------------------------ governance
    def _intervals(self) -> dict[str, int]:
        evo = self.settings.manager.evolution
        gov = evo.memory_governance
        return {
            "merge": 0 if evo.freeze_assets.memory else max(0, evo.memory_vault.merge_interval),
            "governance": max(0, gov.interval),
            "compaction": max(0, evo.skill_compaction.interval),
            "bucket": max(0, gov.bucket_sweep_interval) if gov.bucket_sweep_buckets else 0,
        }

    async def _after_episode(self, task_id: str) -> dict:
        """One count per task_id, sweeps fire on the same cadence as run_eval."""
        from ouroboros_mcp._engine.core import sharding

        async with self._sweep_lock:
            if task_id in self._counted_tasks:
                return {"counted": False}
            claims = sharding.bump_completed(self.sea_dir / "sweep_state.json", self._intervals())
            self._counted_tasks.add(task_id)
        out: dict[str, Any] = {"counted": True, "episodes": claims.count}
        if claims.any:
            out["sweeps"] = await self.govern(sorted(claims.claimed))
        return out

    async def govern(self, sweeps: Optional[list[str]] = None) -> dict:
        """Run the stage-11 sweeps in run_eval's order: merge, governance, bucket, compaction."""
        wanted = set(sweeps or ["merge", "governance", "bucket", "compaction"])
        unknown = wanted - {"merge", "governance", "bucket", "compaction"}
        if unknown:
            raise ValueError(f"unknown sweeps {sorted(unknown)}")
        self.manager.refresh_stores()
        out: dict[str, Any] = {}
        steps = [
            ("merge", "merge", self.manager.merge_memory_pairs),
            ("governance", "memory_governance", self.manager.govern_memory_assets),
            ("governance", "skill_governance", self.manager.govern_skill_assets),
            ("bucket", "bucket_sweep", self.manager.sweep_asset_buckets),
            ("compaction", "skill_compaction", self.manager.compact_skills),
        ]
        for kind, name, fn in steps:
            if kind not in wanted:
                continue
            try:
                out[name] = await fn()
            except Exception as e:  # noqa: BLE001 - one sweep failing must not hide the others
                logger.warning(f"{name} failed: {e}")
                out[name] = {"error": str(e)[:300]}
        return out

    # ---------------------------------------------------------------- status
    async def status(self, top: int = 10, events: int = 20) -> dict:
        from ouroboros_mcp._engine.evolution.asset_events import log_for

        self.manager.refresh_stores()
        mems = await self.vault.list_all_evolved()
        by_useful = sorted(mems, key=lambda m: (m.useful_count - m.harmful_count, m.access_count), reverse=True)
        skills = self.packer.list_skills()
        return {
            **self.describe(),
            "memories": {"total": len(mems), "by_type": dict(Counter(m.type.value for m in mems)),
                         "top": [{"id": m.id, "type": m.type.value, "useful": m.useful_count,
                                  "harmful": m.harmful_count, "access": m.access_count,
                                  "content": m.content[:300]} for m in by_useful[:top]]},
            "skills": [{"name": s.name, "abstract": s.abstract, "useful": s.useful_count,
                        "harmful": s.harmful_count, "usage": s.usage_count} for s in skills],
            "recent_events": log_for(self.sea_dir).read()[-events:] if events else [],
        }


def _tool_descriptions(tools: Any) -> dict[str, str]:
    if not tools:
        return {}
    if isinstance(tools, dict):
        return {str(k): str(v) for k, v in tools.items()}
    out = {}
    for t in tools:
        if isinstance(t, dict) and t.get("name"):
            out[str(t["name"])] = str(t.get("description", ""))
        elif isinstance(t, str):
            out[t] = ""
    return out

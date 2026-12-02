#!/usr/bin/env python3
"""Export every LLM prompt to ``prompt/*.md`` as it looks at runtime.

Why this exists
---------------
Core prompts carry ``{hook}`` placeholders that the active patch fills, so the
text a dataset actually sends is neither the core constant nor the patch string
— it is the spliced result. Reading the two sources side by side to reconstruct
it is how a reviewer concludes that domain content "leaked into the core" when
it is in fact spliced in from the patch. The snapshots exist so that never
happens; this script exists so the snapshots cannot go stale.

Usage
-----
    python scripts/dump_prompts.py                 # lifelong (the default)
    python scripts/dump_prompts.py --patch past    # another dataset
    python scripts/dump_prompts.py --patch ""      # no patch: bare core

Writes one file per prompt plus a README index with character counts, into
``<repo>/prompt/``. Numbering follows the ``seq`` in
``dashboard/ouroboros_architecture.html``.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

_FRAMEWORK = Path(__file__).resolve().parent.parent
if str(_FRAMEWORK) not in sys.path:
    sys.path.insert(0, str(_FRAMEWORK))

_REPO = _FRAMEWORK.parents[1]  # <project>/code/ouroboros-framework -> <project>
_OUT_DIR = _REPO / "prompt"


@dataclass
class PromptSpec:
    """One exported prompt: where it comes from and who calls it."""

    seq: str
    role: str
    step: str
    slug: str
    call_site: str
    source: str
    build: Callable[[], str]
    hooks: tuple[str, ...] = field(default=())

    @property
    def filename(self) -> str:
        return f"{self.seq}_{self.slug}.md"


def _specs() -> list[PromptSpec]:
    """Every prompt an eval run can send, in architecture-diagram order."""
    from ouroboros.core import prompts as P

    return [
        PromptSpec(
            "1", "Manager", "Pre-Decomposition Asset Delivery",
            "pre_decomposition_asset_delivery",
            "`Manager.deliver_for_plan(task)`",
            "build 函数 `build_deliver_plan_curation_system()`",
            P.build_deliver_plan_curation_system,
            ("plan_content_shapes", "plan_scene_examples", "plan_scene_discipline"),
        ),
        PromptSpec(
            "2", "Worker/Planner", "Rolling Layer Planning",
            "rolling_layer_planning",
            "`Planner.plan_next()`",
            "build 函数 `build_planner_system()`",
            P.build_planner_system,
            ("planner_keyword_examples", "planner_classification_discipline",
             "planner_early_exit_discipline"),
        ),
        PromptSpec(
            "3.1", "Manager", "Pre-Execution Asset Delivery",
            "pre_execution_asset_delivery",
            "`Manager.deliver(scene=…, keywords=…)`",
            "常量 `DELIVER_CURATION_SYSTEM`",
            lambda: P.DELIVER_CURATION_SYSTEM,
        ),
        PromptSpec(
            "4", "Worker/Executor", "Tool-Call Loop", "tool_call_loop",
            "`Executor.execute()`",
            "build 函数 `build_executor_system()`",
            P.build_executor_system,
            ("executor_adjudication",),
        ),
        PromptSpec(
            "4.2", "Manager", "Experience Callback", "experience_callback",
            "`Manager.search_memory_for_worker()`",
            "常量 `SEARCH_MEMORY_GATE_SYSTEM`",
            lambda: P.SEARCH_MEMORY_GATE_SYSTEM,
        ),
        PromptSpec(
            "5.1", "Judge", "Subtask Correctness Verdict (GT-blind)",
            "subtask_correctness_verdict_gt_blind",
            "`Judge.inspect_subtask() · worker pass`",
            "build 函数 `build_judge_subtask_system()`",
            P.build_judge_subtask_system,
            ("handoff_evidence_dimensions",),
        ),
        PromptSpec(
            "5.2", "Judge", "Subtask Asset Hygiene (GT-aware)",
            "subtask_asset_hygiene_gt_aware",
            "`Judge.inspect_subtask() · asset pass`",
            "build 函数 `build_judge_subtask_assets_system()`",
            P.build_judge_subtask_assets_system,
            ("judge_contribution_targets",),
        ),
        PromptSpec(
            "6.1", "Manager", "Subtask Experience Distillation",
            "subtask_experience_distillation",
            "`Manager.distill_subtask_lessons()`",
            "常量 `MANAGER_SUBTASK_DISTILL_SYSTEM`",
            lambda: P.MANAGER_SUBTASK_DISTILL_SYSTEM,
        ),
        PromptSpec(
            "6.2", "Manager", "Write-Time Dedup", "write_time_dedup",
            "`MemoryVault._decide_merge()`",
            "常量 `MEMORY_MERGE_SYSTEM`",
            lambda: P.MEMORY_MERGE_SYSTEM,
        ),
        PromptSpec(
            "6.3", "Manager", "Distill Skill", "distill_skill",
            "`Manager.distill_task_skill()`",
            "常量 `SKILL_DISTILL_SYSTEM`",
            lambda: P.SKILL_DISTILL_SYSTEM,
        ),
        PromptSpec(
            "6.4a", "Manager", "Solidify Code into Tool", "solidify_code_into_tool",
            "`ToolForge.forge_from_code()`",
            "常量 `TOOLFORGE_FROM_CODE_SYSTEM`",
            lambda: P.TOOLFORGE_FROM_CODE_SYSTEM,
        ),
        PromptSpec(
            "6.4b", "Manager", "Repair Forged Tool", "repair_forged_tool",
            "`ToolForge._repair()`",
            "常量 `TOOLFORGE_REPAIR_SYSTEM`",
            lambda: P.TOOLFORGE_REPAIR_SYSTEM,
        ),
        PromptSpec(
            "8", "Worker", "Result Aggregation", "result_aggregation",
            "`Worker._aggregate_results()`",
            "build 函数 `build_aggregator_system()`",
            P.build_aggregator_system,
            ("aggregator_output_form",),
        ),
        PromptSpec(
            "9", "Judge", "Task Grading", "task_grading",
            "`Judge.grade_task()`",
            "build 函数 `build_judge_task_grade_system()`",
            P.build_judge_task_grade_system,
            ("judge_grade_examples", "judge_gt_schema", "judge_error_direction",
             "judge_verifier_authority", "judge_delivery_checks"),
        ),
        PromptSpec(
            "11", "Manager", "Global Experience Distillation",
            "global_experience_distillation",
            "`MemoryVault.distill_candidates()`",
            "build 函数 `build_memory_distill_system()`",
            P.build_memory_distill_system,
            ("distill_examples",),
        ),
        PromptSpec(
            "11.1", "Manager", "After-the-Fact Pairwise Merge",
            "after_the_fact_pairwise_merge",
            "`Manager.merge_memory_pairs() · _rule_merge_pair()`",
            "常量 `MEMORY_PAIRWISE_MERGE_SYSTEM`",
            lambda: P.MEMORY_PAIRWISE_MERGE_SYSTEM,
        ),
        PromptSpec(
            "11.2", "Manager", "Promote Experience to Skill",
            "promote_experience_to_skill",
            "`Manager._promote_memory_to_skill()`",
            "常量 `MEMORY_PROMOTE_TO_SKILL_SYSTEM`",
            lambda: P.MEMORY_PROMOTE_TO_SKILL_SYSTEM,
        ),
        PromptSpec(
            "11.3", "Manager", "Narrow or Retire Experience",
            "narrow_or_retire_experience",
            "`Manager._scope_amend_memory()`",
            "常量 `MEMORY_SCOPE_AMEND_SYSTEM`",
            lambda: P.MEMORY_SCOPE_AMEND_SYSTEM,
        ),
        PromptSpec(
            "11.4", "Manager", "Skill Compaction", "skill_compaction",
            "`Manager.compact_skills() · _prepare_skill_compaction()`",
            "常量 `SKILL_COMPACTION_SYSTEM`",
            lambda: P.SKILL_COMPACTION_SYSTEM,
        ),
    ]


def _active_hooks(spec: PromptSpec) -> list[str]:
    """Which of this prompt's hooks the active patch actually fills."""
    from ouroboros.core import patch

    return [h for h in spec.hooks if patch.get(h).strip()]


def _render(spec: PromptSpec, text: str, patch_name: str) -> str:
    """One prompt's markdown page: provenance table, hook list, exact text."""
    active = _active_hooks(spec)
    if spec.hooks:
        if active:
            hook_block = "\n".join(f"- `{h}`" for h in active)
            unused = [h for h in spec.hooks if h not in active]
            if unused:
                hook_block += (
                    "\n\n未被此 patch 填充（占位符已消除，不进 prompt）：\n"
                    + "\n".join(f"- `{h}`" for h in unused)
                )
        else:
            hook_block = (
                "（此 prompt 有注入点，但当前 patch 全部未填充，占位符已消除）\n\n"
                + "\n".join(f"- `{h}`" for h in spec.hooks)
            )
    else:
        hook_block = "（无，此 prompt 不含 patch 注入点）"

    patch_cell = f"{patch_name}（已激活）" if patch_name else "无（纯 core 形态）"
    source = spec.source
    if spec.hooks:
        source += "（运行时拼接 patch 钩子）" if active else "（当前无钩子填充）"
    else:
        source += "（无 patch 钩子，core 原文即最终版）"

    return (
        f"# {spec.seq} · {spec.step}\n\n"
        "| | |\n|---|---|\n"
        f"| 角色 | {spec.role} |\n"
        f"| 调用点 | {spec.call_site} |\n"
        f"| 来源 | {source} |\n"
        f"| patch | {patch_cell} |\n\n"
        "## 注入的 patch 钩子\n\n"
        f"{hook_block}\n\n"
        f"## 最终 prompt（{len(text)} 字符）\n\n"
        "```text\n"
        f"{text}\n"
        "```\n"
    )


def _render_readme(rows: list[tuple[PromptSpec, str]], patch_name: str) -> str:
    """The index: one row per prompt, grouped as the architecture diagram is."""
    by_role: dict[str, list[tuple[PromptSpec, str]]] = {}
    for spec, text in rows:
        by_role.setdefault(spec.role, []).append((spec, text))

    total = sum(len(t) for _, t in rows)
    patch_line = (
        f"本目录内容由 {patch_name} patch 激活状态下导出，即 {patch_name} 数据集实际拿到的版本。"
        if patch_name else
        "本目录内容在无 patch 激活下导出，即 core 的纯通用形态。"
    )

    lines = [
        "# Ouroboros 各 Agent 的最终 Prompt",
        "",
        "由 `ouroboros-framework/scripts/dump_prompts.py` 生成，请勿手改。",
        "改完 prompt 后重跑：`python scripts/dump_prompts.py --patch <name>`。",
        "",
        "编号对应 `code/ouroboros-framework/dashboard/ouroboros_architecture.html` 的 `seq`。",
        "",
        "**core 与 patch 是拼接关系，不是覆盖**：core prompt 里预留具名占位符，",
        "`ouroboros.core.patch.get(key)` 取出该 patch 的 addendum 文本填进去。",
        "未激活 patch 时所有钩子为空串，core 跑纯通用形态。所以下面每份文件里的",
        "领域内容，几乎都来自 patch 的钩子，而不是 core 的原文。",
        "",
        patch_line,
        "",
        f"合计 {len(rows)} 份 prompt，{total} 字符。",
        "",
        "| seq | 角色 | 步骤 | 文件 | 字符数 | patch 钩子数 |",
        "|---|---|---|---|---|---|",
    ]
    for role in by_role:
        for spec, text in by_role[role]:
            lines.append(
                f"| {spec.seq} | {spec.role} | {spec.step} | "
                f"[{spec.filename}]({spec.filename}) | {len(text)} | "
                f"{len(_active_hooks(spec))} |"
            )
    lines += [
        "",
        "## 无 prompt 的步骤",
        "",
        "架构图里这些 seq 是确定性代码或纯编排，不发 LLM 调用，故无 prompt 文件：",
        "`0` 并发调度、`0.1` 成本闸门、`3` 分层并发执行、`4.1` 主动检索经验入口、",
        "`7` 下一层决策、`8.5` 交付合约检查、`10` 打包经验、`12` 整题重试、",
        "`6` 计分清理编排、`11.5` 资产池持久化、`11.6` 种子存在性合约。",
        "",
        "## 运行时追加的条件块",
        "",
        "下列文本不是独立 prompt，而是满足条件时追加到上面某份 prompt 上，故不单独成文件：",
        "",
        "- `build_rolling_round_block()` → 每轮追加到 2 号（本轮 round / 深度 / 宽度预算）。",
        "- `build_planner_tag_block()` → 启用 memory_tags 时追加到 2 号（案例打标分类）。",
        "- `build_tagging_instructions()` → 启用 memory_tags 时追加到 6.1 / 11（经验打标 + 书写格式）。",
        "- `MEMORY_DISTILL_NO_DUP_GUARD` → 本轮有在场资产时追加到 6.1 / 11（禁止重复已有经验）。",
        "- `JUDGE_SUBTASK_GROUND_TRUTH` → train split 有 GT 时追加到 5.2（仅供资产审查）。",
        "- `JUDGE_SUBTASK_VERIFIER` → 传入客观分数时追加到 5.2。当前 Worker 不传，故实际不触发。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--patch", default="lifelong",
        help="patch to activate before dumping (\"\" for none). Default: lifelong",
    )
    ap.add_argument(
        "--out", default=str(_OUT_DIR), help=f"output dir (default: {_OUT_DIR})",
    )
    args = ap.parse_args()

    from ouroboros.core import patch

    patch.clear()
    patch_name = (args.patch or "").strip()
    if patch_name:
        if patch.activate_patch(patch_name) is None:
            print(f"error: patch {patch_name!r} did not register", file=sys.stderr)
            return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[tuple[PromptSpec, str]] = []
    for spec in _specs():
        text = spec.build()
        if "{" in text and "}" in text:
            for hook in spec.hooks:
                if "{" + hook + "}" in text:
                    print(
                        f"error: {spec.filename} still contains the unfilled "
                        f"placeholder {{{hook}}}",
                        file=sys.stderr,
                    )
                    return 1
        (out_dir / spec.filename).write_text(_render(spec, text, patch_name), encoding="utf-8")
        rows.append((spec, text))

    (out_dir / "README.md").write_text(_render_readme(rows, patch_name), encoding="utf-8")

    total = sum(len(t) for _, t in rows)
    print(f"wrote {len(rows)} prompts + README to {out_dir} ({total} chars total)")
    for spec, text in sorted(rows, key=lambda r: -len(r[1]))[:5]:
        print(f"  largest: {len(text):6d}  {spec.filename}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

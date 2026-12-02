"""分桶退役：按 core / harm / access 把 evolved 记忆归桶，清理死重。

为什么周期治理不够，必须单独有这一路
------------------------------------
``govern_memory_assets`` 的候选池由 ``access_count >= min_review_access``
（默认 10）过滤。于是**最大的一类死重结构上就不可达**：从未被检索到的记忆
``access_count == 0``，永远进不了候选池，跑多久都一样。

判据也不同：周期治理删的是「被证明有害」（harm > useful），删不掉「多余但无害」
——后者不产生错误，只是占检索名额、抬 A_crowd。

⚠ 这一路会影响 Good-Turing 读数，必须知情
----------------------------------------
Good-Turing 的 ``f1`` 是「恰好被注入一次」的资产数，``M0 ≈ f1/T``。C 桶
（access==0）和 access==1 的资产正是 f1 的主要来源，所以清理会直接砍掉 f1 的
分子：**跑过清理的池子其 f1/T 曲线会人为下降，不能与未清理的池子相比。**

每次清理都会在报告里记 ``f1_removed``，事后分析必须据此校正，或者只在清理策略
相同的组之间比较。

两个计数器，别混用
------------------
``access_count``    被**注入**的次数（通过了 curation，真正进了 subtask 提示词）
``retrieved_count`` 进入**候选池**的次数（无论 curation 是否选中）

两者的缺口很大（召回的候选远多于最终注入的条数），所以只看 ``access_count``
会把两类完全相反的东西混成一桶：

  真休眠   从未被召回 -> 无成本，删了只是回收空间
  活跃噪声 反复被召回却从不被选中 -> **有成本**（占候选名额、占 curator 提示词、
           稀释注意力），是最该删的一类

还会误删：``useful`` 走 ``record_contribution``、``access`` 走 ``record_access``，
后者会被 ``record_outcome=False`` 关掉，所以一条 ``useful_count > 0`` 的记忆
``access_count`` 可能仍是 0 —— 只看 access 会把它当噪声删掉。

桶的定义
--------
``core`` / ``harm`` 均为**扣除 frozen 贡献后**的净计数（见 ``_counts``）：frozen 轮
的 Judge 无 ground_truth，其 useful/harmful 是自监督结论，不作为归桶证据。

    BASE  provenance == base                          永不清理
    A     core > 0                                    保留（真正参与过正确判定）
    B     core == 0 且 harm > 0                        纯负贡献 -> 删
    C     core==0, harm==0, retrieved==0 且 access==0   从未被召回
    D     core==0, harm==0, retrieved >= D_MIN
          且 access <= retrieved * 注入率上限              反复召回却几乎从不被选中 -> 删
    G     core==0, harm==0, 0 < retrieved < D_MIN       灰色，默认保留

C 桶同时要求 ``access==0`` 是为了兼容历史数据：旧记录的 ``retrieved_count``
一律为 0，只看它会把大量曾被注入的老资产误判成"从未召回"。

⚠ C 桶可归类但**默认不清理**（见 configs/default.yaml 的 bucket_sweep_buckets）
------------------------------------------------------------------------
C 读起来像"死重"，实测却几乎全是"新生"：某次 1260 条的池子里 C 桶 81 条，81 条
都不到 2.2 小时。成本也不对称 —— 检索是一次廉价的相似度搜索，一条从未被召回的
记忆只占一点磁盘；而删掉它，抹掉的是这轮还没来得及用上的东西。

后果曾经很实在：42 次清理删了 3116 条，同期只写入 2957 条，清理主要在吃自己刚
写下的新记忆。``select_for_retirement`` 的 ``buckets`` 参数仍然接受 "C"（分析
脚本和刻意的深度清理需要它），但常规运行的配置里不带它。
"""
from __future__ import annotations

import logging
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

#: D 桶门槛：被检索到这么多次仍然零贡献，才算"白占位"。
#: ``useful_count`` 只在 Judge 显式记功时才涨，所以一条真有帮助的记忆也可能长期
#: 停在 0 —— 这个门槛实际是"在被判死重之前给多少次机会"。定 5 时太紧：整个 D 桶
#: 只有 6 条且 retrieved 恰好都等于 5，等于是门槛自己在选人，而不是证据在选。
D_ACCESS_MIN = 10

#: D 桶的第二个条件：注入率上限。``retrieved_count`` 高有两种相反的成因 —— curator
#: 每次都否掉它（噪声），或 curator 每次都选中它而 Judge 只是没记功。只按 retrieved
#: 判会把后者也删掉，那是正在被 manager 推送的资产。
D_INJECT_RATIO_MAX = 0.05

#: 允许被清理的桶。A 与 BASE 不在其中，且代码里另有断言硬拦。
CLEANABLE = ("B", "C", "D", "G")


def _counts(m: Any) -> tuple[int, int, int, int, str]:
    """(core, harm, access, retrieved, provenance)。

    ``core`` 读 ``useful_count``，同时接受旧 payload 的 ``core_count`` 别名，
    取两者较大者以免读到未填充的那个。

    ⚠ frozen 轮赚来的 useful/harmful 必须扣除
    ---------------------------------------
    ``Memory.record_contribution(frozen=True)`` 会**同时**给 ``useful_count`` 和
    ``frozen_useful_count`` +1，即 frozen_* 是总计数的子集而非独立计数器。而 frozen
    轮的 Judge 拿不到 ground_truth，它的 useful/harmful 裁定纯属自监督——模型说自己
    有用，不构成该资产真的帮对了题的证据。按总计数分桶会让这类自证进 A 桶（永久保留）
    或 B 桶（直接删），两个方向都是拿无参考意义的证据做不可逆决定。
    这里只认演化轮（有客观 outcome 参与）赚来的那部分。
    """
    useful = int(getattr(m, "useful_count", 0) or 0)
    legacy = int(getattr(m, "core_count", 0) or 0)
    harmful = int(getattr(m, "harmful_count", 0) or 0)
    frozen_useful = int(getattr(m, "frozen_useful_count", 0) or 0)
    frozen_harmful = int(getattr(m, "frozen_harmful_count", 0) or 0)
    return (
        max(max(useful - frozen_useful, 0), legacy),
        max(harmful - frozen_harmful, 0),
        int(getattr(m, "access_count", 0) or 0),
        int(getattr(m, "retrieved_count", 0) or 0),
        str(getattr(m, "provenance", "evolved") or "evolved").lower(),
    )


def bucket_of(
    m: Any,
    d_access_min: int = D_ACCESS_MIN,
    d_inject_ratio_max: float = D_INJECT_RATIO_MAX,
) -> str:
    """把一条记忆归到 BASE/A/B/C/D/G。

    ⚠ C 与 D 都读 ``retrieved_count``（召回次数），不是 ``access_count``（注入
    次数）—— 见模块 docstring 的"两个计数器"一节。用 access 判会把"被反复召回
    但从未被选中"的活跃噪声误判成 C（休眠），而它恰恰是最该删的一类。

    D 还要求注入率低于 ``d_inject_ratio_max``：光看召回次数分不清"被 curator 反复
    否掉"和"被 curator 反复选中、只是 Judge 没记功"，后者是正在被 manager 推送的
    资产，删掉是实打实的损失。
    """
    core, harm, access, retrieved, prov = _counts(m)
    if prov == "base":
        return "BASE"
    if core > 0:
        return "A"
    if harm > 0:
        return "B"
    # 从未被召回过 => 真正休眠。同时要求 access==0，因为 retrieved_count 在旧记录
    # 里恒为 0，只看它会把曾被大量注入的老资产当成"从未召回"删掉。
    if retrieved == 0 and access == 0:
        return "C"
    # 召回够多次、且几乎没被 curator 选中 => 白占位。
    if retrieved >= d_access_min and access <= retrieved * d_inject_ratio_max:
        return "D"
    return "G"


def classify(
    memories: Iterable[Any],
    d_access_min: int = D_ACCESS_MIN,
    d_inject_ratio_max: float = D_INJECT_RATIO_MAX,
) -> dict[str, list[Any]]:
    """-> {桶名: [memory, ...]}"""
    out: dict[str, list[Any]] = {}
    for m in memories:
        out.setdefault(bucket_of(m, d_access_min, d_inject_ratio_max), []).append(m)
    return out


def select_for_retirement(
    memories: Iterable[Any],
    buckets: Iterable[str] = ("B", "C", "D"),
    d_access_min: int = D_ACCESS_MIN,
    max_actions: Optional[int] = None,
    protect_recent_n: int = 0,
    d_inject_ratio_max: float = D_INJECT_RATIO_MAX,
) -> tuple[list[Any], dict[str, Any]]:
    """选出该退役的记忆 -> (待删列表, 报告)。

    ``protect_recent_n``：保护最近创建的 N 条，不参与清理。理由是新写入的资产
    还没有机会被检索到 —— 它的 access_count==0 是"太新"而不是"没用"，直接
    按 C 桶删掉等于让系统学不到任何新东西（写入后立刻被清理）。按
    ``created_at`` 倒序保护。

    ``max_actions``：每次清理的硬上限，防止一次扫描抹掉大半个库。None = 不限。

    安全保证（两条断言，与历史手动脚本一致）：待删集合里不得含 base，
    不得含 core > 0 的记忆。违反直接抛 AssertionError，不静默跳过。
    """
    want = tuple(b for b in buckets if b in CLEANABLE)
    rejected = [b for b in buckets if b not in CLEANABLE]
    all_mem = list(memories)
    groups = classify(all_mem, d_access_min, d_inject_ratio_max)

    protected_ids: set[str] = set()
    if protect_recent_n > 0:
        def _created(m: Any) -> str:
            return str(getattr(m, "created_at", "") or "")
        newest = sorted(all_mem, key=_created, reverse=True)[:protect_recent_n]
        protected_ids = {str(getattr(m, "id", "")) for m in newest}

    picked: list[Any] = []
    per_bucket: dict[str, int] = {}
    for b in want:
        cand = [m for m in groups.get(b, [])
                if str(getattr(m, "id", "")) not in protected_ids]
        per_bucket[b] = len(cand)
        picked.extend(cand)

    # 删除优先级：先删信息量最低的。B（有害）优先，其次 C（零检索），
    # 再 D（白占位），最后 G。同桶内按 access 升序（越少被用的先删）。
    order = {"B": 0, "C": 1, "D": 2, "G": 3}
    picked.sort(key=lambda m: (
        order.get(bucket_of(m, d_access_min, d_inject_ratio_max), 9),
        int(getattr(m, "access_count", 0) or 0)))
    truncated = 0
    if max_actions is not None and max_actions >= 0 and len(picked) > max_actions:
        truncated = len(picked) - max_actions
        picked = picked[:max_actions]

    # ---- 安全断言 ----
    bad_base = [m for m in picked
                if str(getattr(m, "provenance", "")).lower() == "base"]
    assert not bad_base, (
        f"FATAL: 待删集合混入 {len(bad_base)} 条 base 资产。base 是不可变锚点，"
        "任何清理路径都不得触碰。"
    )
    bad_core = [m for m in picked if _counts(m)[0] > 0]
    assert not bad_core, (
        f"FATAL: 待删集合混入 {len(bad_core)} 条 core>0 资产。有 core 意味着它"
        "真正参与过正确判定，删掉是不可逆的信息损失。"
    )

    # ---- Good-Turing 影响，必须报出来 ----
    # f1 = 恰好被注入一次的资产数。access_count 是它最接近的可观测代理。
    f1_removed = sum(1 for m in picked
                     if int(getattr(m, "access_count", 0) or 0) == 1)
    zero_removed = sum(1 for m in picked
                       if int(getattr(m, "access_count", 0) or 0) == 0)

    report: dict[str, Any] = {
        "n_evolved": len(all_mem),
        "buckets": {k: len(v) for k, v in sorted(groups.items())},
        "requested_buckets": list(want),
        "rejected_buckets": rejected,
        "candidates_per_bucket": per_bucket,
        "selected": len(picked),
        "truncated_by_cap": truncated,
        "protected_recent": len(protected_ids),
        "d_access_min": d_access_min,
        "d_inject_ratio_max": d_inject_ratio_max,
        # Good-Turing 校正量
        "gt_impact": {
            "access_zero_removed": zero_removed,
            "f1_removed": f1_removed,
            "note": ("f1_removed 条会直接从 Good-Turing 的 f1 里消失，"
                     "使 M0=f1/T 人为下降。跨池比较 level 前必须校正，"
                     "或只比清理策略相同的组。"),
        },
    }
    if rejected:
        logger.warning(
            "asset_buckets: 桶 %s 不可清理（A/BASE 受保护），已忽略。", rejected
        )
    return picked, report

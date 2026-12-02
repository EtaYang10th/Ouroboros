#!/usr/bin/env python3
"""停止准则的离线可测化：把「还该不该继续演化」算成一个数。

本模块只做一件事 —— 把停止准则里每一项换成**能从已落盘 trajectory 直接数出来
的量**，不重跑模型、不调 LLM、不动资产库。

回答的问题与 evolution_diagnostics 正交：
  evolution_diagnostics  资产池现在什么状态（水平量）
  stopping_criterion     再演化一步值不值（边际量 + 判据）

五个部分（各自的方法出处、与文档口径的偏离、已知混淆变量写在函数 docstring 里，
那是复原实现的唯一依据，不要只看函数名）：

  [S1] 水平 vs 边际   f1/T 与 2*f2/(T(T-1))，闭式而非差分       -> level_and_margin
  [S2] 双斜率检验     log-log 拟合，理论强制 beta' - beta = 1   -> dual_slope
  [S3] 浓缩/覆盖剥离  f1/T 下降是真覆盖还是注入变集中           -> concentration
  [S4] 代价侧单调性   R_lost / A_crowd / A_misfire 的逐段增量   -> cost_side
  [S5] 停机判据       G(n) 比值，<1 则停                        -> stopping_ratio

用法（从 framework 根目录）：
  python3 -m ouroboros.eval.stopping_criterion --dataset lifelong
  python3 -m ouroboros.eval.stopping_criterion --traj results/lifelong/trajectories
  python3 -m ouroboros.eval.stopping_criterion --dataset lifelong --json out.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
from collections import Counter
from typing import Any, Iterable, Optional

from ouroboros.eval.evolution_diagnostics import (
    InjectionLog,
    _content_words,
    _default_traj_dir,
    _FRAMEWORK_ROOT,
)

#: 每段任务数。文档口径：每段 80 个任务、约 1450-1680 次注入。
TASKS_PER_SEGMENT = 80

#: 单位效用的 token 价（lambda）。这是**外生的定价参数**，不是测出来的，
#: 扫一遍看结论对它的敏感性，不要当成常数。
DEFAULT_LAMBDA = 1.0

#: 资产失效率 rho 的默认值。T_eff 的封顶是 1/rho，见 _effective_horizon。
DEFAULT_RHO = 0.01


def traj_files(traj_dir: str, include_attempts: bool = False) -> list[str]:
    """执行序的 trajectory 文件列表，默认剔除 ``*.attemptN.json`` 重试留档。

    为什么必须剔除：重试留档是**同一个任务**的失败快照，它和最终成功的那份共享
    绝大部分注入。留着会把同一批资产的注入次数重复计一遍，直接抬高 f2/f3、压低
    f1，使 missing mass 系统性偏小。某 803 文件的目录里有 111 个是重试档。

    排序沿用 InjectionLog 的 mtime 口径，保持两个 log 的任务序一致。
    """
    files = sorted(glob.glob(os.path.join(traj_dir, "*.json")), key=os.path.getmtime)
    if include_attempts:
        return files
    return [f for f in files if ".attempt" not in os.path.basename(f)]


def load_logs(
    traj_dir: str,
    prefix: Optional[str] = None,
    include_attempts: bool = False,
) -> tuple[InjectionLog, "MergeLog"]:
    """同一批文件、同一顺序，喂给注入日志和合并日志，保证分段可对齐。"""
    ilog, mlog = InjectionLog(), MergeLog()
    for path in traj_files(traj_dir, include_attempts):
        try:
            with open(path) as fh:
                doc = json.load(fh)
        except (OSError, ValueError):
            continue
        if prefix and not str(doc.get("item_id") or "").startswith(prefix):
            continue
        ilog._absorb(doc)
        mlog._absorb(doc)
    return ilog, mlog


def _f_counts(counts: Iterable[int]) -> dict[int, int]:
    """frequency-of-frequencies：f_r = 恰好出现 r 次的物种数。"""
    fof: Counter[int] = Counter()
    for v in counts:
        if v > 0:
            fof[int(v)] += 1
    return dict(fof)


def _ols(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    """最小二乘 y = a + b*x，返回 (a, b, r2)。点数 < 3 时返回 nan。"""
    n = len(xs)
    if n < 3:
        return (float("nan"),) * 3
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return (float("nan"),) * 3
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    a = my - b * mx
    syy = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 if syy <= 0 else 1 - sum(
        (y - (a + b * x)) ** 2 for x, y in zip(xs, ys)
    ) / syy
    return a, b, r2


def _esty_se(f1: int, f2: int, T: int) -> Optional[float]:
    """Esty (1983) 给的 f1/T 渐近标准误：sqrt((f1 + 2*f2 - f1^2/T) / T) / ... 之简化。

    取 Var(f1/T) ~= (f1 + 2*f2 - f1^2/T) / T^2，故 SE = sqrt(...)/T。
    出处：W. W. Esty, "A normal limit law for a nonparametric estimator of the
    coverage of a random sample", Ann. Statist. 11(3), 1983。
    括号内可能因小样本为负，此时返回 None 而不是硬套 sqrt。
    """
    if T <= 0:
        return None
    var_num = f1 + 2 * f2 - (f1 * f1) / T
    if var_num < 0:
        return None
    return math.sqrt(var_num) / T


def s1_level_and_margin(
    log: InjectionLog, tasks_per_segment: int = TASKS_PER_SEGMENT
) -> dict[str, Any]:

    def _row(idx: int, counter: "Counter[str]", n_tasks_in: int) -> Optional[dict[str, Any]]:
        T = sum(counter.values())
        if T < 2:
            return None
        fof = _f_counts(counter.values())
        f1, f2 = fof.get(1, 0), fof.get(2, 0)
        level = f1 / T
        margin = 2 * f2 / (T * (T - 1))
        return {
            "segment": idx,
            "n_tasks": n_tasks_in,
            "n_assets": len(counter),
            "T": T,
            "kappa": T / n_tasks_in if n_tasks_in else None,
            "f1": f1,
            "f2": f2,
            "level": level,
            "level_se": _esty_se(f1, f2, T),
            "margin": margin,
            "ratio": (margin / level) if level > 0 else None,
            "chao1_extra": (f1 * f1 / (2 * f2)) if f2 else None,
        }

    # 只有前缀累计口径。分段重置分母的那个口径**不是 Good-Turing**，已删除，
    # 理由见函数 docstring 的「为什么没有分段口径」。
    cum: list[dict[str, Any]] = []
    acc: Counter[str] = Counter()
    for i, task in enumerate(log.per_task_injections, start=1):
        acc.update(task)
        if i % tasks_per_segment == 0:
            row = _row(i // tasks_per_segment - 1, acc, i)
            if row:
                cum.append(row)

    T_all = log.n_injections
    fof_all = _f_counts(log.inject_count.values())
    f1_all, f2_all = fof_all.get(1, 0), fof_all.get(2, 0)
    return {
        "metric": "S1 level_and_margin",
        "tasks_per_segment": tasks_per_segment,
        "overall": {
            "T": T_all,
            "f1": f1_all,
            "f2": f2_all,
            "level": (f1_all / T_all) if T_all else None,
            "margin": (2 * f2_all / (T_all * (T_all - 1))) if T_all > 1 else None,
            "kappa": (T_all / log.n_tasks) if log.n_tasks else None,
        },
        "cumulative": cum,
        "citation": "Good (1953) Biometrika 40(3-4); Esty (1983) Ann.Statist. 11(3) for SE",
        "deviation": "margin uses closed-form r=2 estimator, NOT the doc's M0(n)-M0(n+1) difference; "
                     "per-segment (reset-denominator) view removed -- it is not Good-Turing",
        "caveat": "level clock = injections, Delta_n clock = tasks; multiply by kappa to mix",
    }


def s2_dual_slope(s1: dict[str, Any]) -> dict[str, Any]:
    """[S2] 双斜率一致性检验 —— 零自由参数的证伪测试。

    定义
    ----
    重尾（Zipf 尾指数 s，p_i ~ i^-s）下 missing mass 与其边际都是幂律::

        level(n)  ~ n^-beta          beta  = 1 - 1/s  in (0,1)
        margin(n) ~ n^-(1+beta)      故 beta' - beta = 1  恒等

    在 log-log 上分别拟合两条线，检查 ``beta' - beta`` 是否落在 1 附近。

    为什么这个检验值钱
    ------------------
    差值被理论**强制**为整数 1，没有任何可调参数。对上了，说明「注入事件服从
    重尾物种采样」这个建模前提有独立证据；对不上，说明混入了非平稳（支撑漂移）
    或检索偏差，此时 S1 的数值都要打折看。它是本模块唯一的模型证伪口。

    方法出处
    --------
    幂律下 missing mass 的衰减率：Karlin, "Central limit theorems for certain
    infinite urn schemes", J. Math. Mech. 17, 1967（regular variation 下
    E[M0(n)] ~ C * n^-beta）。beta 与 Zipf 指数的关系由 regular variation 指数
    直接给出。beta' = beta + 1 是对 n 求一次差分的标准结论。

    与文档口径的偏离
    ----------------
    文档只声称「边际比水平小一个量级（多一个 p_i 因子）」，是定性说法。本函数把
    它升级为可拒绝的定量预测。文档未给 beta，这里由拟合反推，并顺带给出隐含的
    Zipf 指数 s = 1/(1-beta)。

    已知混淆变量
    ------------
    1. 段数就是拟合点数。803 任务 / 80 = 10 段，10 个点拟合两条线，
       斜率的置信区间不会窄，别把 beta 的第三位小数当真。
    2. 段序来自文件 mtime（InjectionLog 的排序口径），重跑目录会刷 mtime，
       只在「一次连续 run 的产物」上成立。
    3. **必须用 s1["cumulative"] 而不是 s1["segments"]**。M0(n) 的定义是「跑过 n
       个任务后的库」，n^-beta 说的是这个量；分段口径每段重置分母，测的是段内新颖度，
       那是平稳序列而不是衰减序列，拿它拟合幂律必然得到接近 0 的斜率。
    """
    segs = [s for s in s1["cumulative"] if s["level"] > 0 and s["margin"] > 0]
    xs = [math.log(s["n_tasks"]) for s in segs]
    a1, b1, r1 = _ols(xs, [math.log(s["level"]) for s in segs])
    a2, b2, r2 = _ols(xs, [math.log(s["margin"]) for s in segs])
    beta, beta_p = -b1, -b2
    gap = beta_p - beta if not (math.isnan(beta) or math.isnan(beta_p)) else float("nan")
    return {
        "metric": "S2 dual_slope",
        "n_points": len(segs),
        "beta_level": beta,
        "beta_margin": beta_p,
        "r2_level": r1,
        "r2_margin": r2,
        "gap": gap,
        "gap_expected": 1.0,
        "gap_abs_error": abs(gap - 1.0) if not math.isnan(gap) else None,
        "implied_zipf_s": (1 / (1 - beta)) if (not math.isnan(beta) and beta < 1) else None,
        "citation": "Karlin (1967) J.Math.Mech. 17 (infinite urn, regular variation)",
        "deviation": "doc states the order-of-magnitude gap qualitatively; this is the quantitative form",
        "caveat": "n_points == n_segments; with ~10 points the slope CI is wide by construction",
    }


def s3_concentration(
    log: InjectionLog,
    tasks_per_segment: int = TASKS_PER_SEGMENT,
    n_permutations: int = 50,
) -> dict[str, Any]:
    """[S3] f1/T 下降到底是「覆盖变好」还是「注入变集中」—— 混淆剥离。

    为什么必须做这一步
    ------------------
    f1/T 下降有两个**观测等价**的成因：
      (a) 真覆盖变好：需求分布里的区分已经被资产吃掉了；
      (b) 检索越来越集中：top-k 反复投同几条热资产，尾部资产干脆不再出现，
          singleton 数 f1 随之下降。
    (b) 会让 f1/T 漂亮地下降，而系统覆盖能力一点没变。只报 f1/T 无法区分二者，
    所以任何「GT 在收敛」的结论都必须附带集中度曲线。

    定义
    ----
    段内注入分布 q_i = seg[i] / T：
      * ``hhi``     Herfindahl-Hirschman = sum q_i^2（Simpson 集中度）
      * ``entropy`` Shannon 熵（bits）
      * ``eff_n``   有效资产数 = 2^entropy（perplexity），最直观的一个读数
      * ``top1/top10_share`` 头部注入份额
      * ``n_assets`` 段内出现过的资产数

    判读规则（本模块的核心产出）
    ----------------------------
    直接比「level 与 eff_n 是否同向下降」会**误报**：累计窗口下两者都必然下降
    （分母 T 在长），这是机械效应。所以判决改用**任务序置换零假设**：打乱任务
    顺序重算 beta，机械成分被保留、时序信息被销毁。

    观测 beta 显著大于置换 beta   -> ``coverage_supported``（存在真实时间学习效应）
    两者相当                      -> ``explained_by_window_growth``（不能声称覆盖变好）
    观测显著小于置换              -> ``CONFOUNDED_concentration``

    方法出处
    --------
    HHI / Simpson：E. H. Simpson, "Measurement of diversity", Nature 163, 1949。
    熵的 perplexity 读法（有效物种数）：Hill numbers，M. O. Hill, Ecology 54(2),
    1973（eff_n = exp(H) 即 Hill q=1）。
    置换检验：Fisher 的随机化检验思想，这里用于分离「时序效应」与「窗口增长效应」，
    这个具体用法是本项目的。

    已知混淆变量
    ------------
    库规模 |L_n| 本身会同时推高 n_assets 和熵，所以 eff_n 上升也可能只是库变大
    而非检索变散。因此一并输出 ``eff_n_over_assets``（= eff_n / n_assets，
    归一化的检索散度），它对库规模不敏感，跨段比较用这个。
    """
    def _stats(idx: int, counter: Counter[str], n_tasks_in: int) -> Optional[dict[str, Any]]:
        T = sum(counter.values())
        if T < 2:
            return None
        counts = sorted(counter.values(), reverse=True)
        qs = [c / T for c in counts]
        ent = -sum(q * math.log2(q) for q in qs if q > 0)
        eff_n = 2 ** ent
        f1 = _f_counts(counter.values()).get(1, 0)
        return {
            "segment": idx,
            "n_tasks": n_tasks_in,
            "T": T,
            "n_assets": len(counts),
            "level": f1 / T,
            "hhi": sum(q * q for q in qs),
            "entropy_bits": ent,
            "eff_n": eff_n,
            "eff_n_over_assets": eff_n / len(counts),
            "top1_share": counts[0] / T,
            "top10_share": sum(counts[:10]) / T,
        }

    cum: list[dict[str, Any]] = []
    acc: Counter[str] = Counter()
    for i, task in enumerate(log.per_task_injections, start=1):
        acc.update(task)
        if i % tasks_per_segment == 0:
            st = _stats(i // tasks_per_segment - 1, acc, i)
            if st:
                cum.append(st)

    # 置换零假设：把任务顺序打乱后重算累计 level。
    #
    # 累计窗口的 level 和 eff_n/N 一定会下降，因为分母 T 在增长，这是机械效应而非
    # "覆盖变好"，所以两条曲线同向下降本身不能作为浓缩的证据。打乱任务序保留了全部
    # 机械成分（同一批注入事件、同样的窗口增长），只销毁时序信息。于是：
    #   观测衰减 显著快于 置换衰减  -> 存在真实的时间学习效应，覆盖解释成立
    #   两者相当                    -> level 的下降可由窗口增长完全解释，不能声称覆盖变好
    perm_beta: Optional[float] = None
    obs_beta: Optional[float] = None
    if len(cum) >= 3:
        xs = [math.log(c["n_tasks"]) for c in cum]
        _, b_obs, _ = _ols(xs, [math.log(c["level"]) for c in cum if c["level"] > 0])
        obs_beta = -b_obs

        rng = random.Random(0)
        betas: list[float] = []
        for _ in range(n_permutations):
            order = list(range(log.n_tasks))
            rng.shuffle(order)
            acc_p: Counter[str] = Counter()
            lv: list[float] = []
            for j, t_idx in enumerate(order, start=1):
                acc_p.update(log.per_task_injections[t_idx])
                if j % tasks_per_segment == 0 and (j // tasks_per_segment) <= len(cum):
                    Tp = sum(acc_p.values())
                    if Tp >= 2:
                        f1p = _f_counts(acc_p.values()).get(1, 0)
                        lv.append(f1p / Tp if f1p else 1e-12)
            if len(lv) >= 3:
                _, bp, _ = _ols(xs[:len(lv)], [math.log(v) for v in lv])
                betas.append(-bp)
        if betas:
            perm_beta = sum(betas) / len(betas)

    verdict, agree = "insufficient_data", None
    if obs_beta is not None and perm_beta is not None:
        agree = obs_beta / perm_beta if perm_beta else None
        excess = obs_beta - perm_beta
        if excess > 0.05:
            verdict = "coverage_supported"
        elif excess < -0.05:
            verdict = "CONFOUNDED_concentration"
        else:
            verdict = "explained_by_window_growth"

    return {
        "metric": "S3 concentration",
        "tasks_per_segment": tasks_per_segment,
        "cumulative": cum,
        "observed_beta": obs_beta,
        "permuted_beta": perm_beta,
        "beta_excess": (obs_beta - perm_beta)
                       if (obs_beta is not None and perm_beta is not None) else None,
        "beta_ratio": agree,
        "n_permutations": n_permutations,
        "verdict": verdict,
        "verdict_legend": {
            "coverage_supported": "observed decay faster than order-permuted -> genuine temporal effect",
            "explained_by_window_growth": "observed ~= permuted -> decline is a denominator artifact",
            "CONFOUNDED_concentration": "observed slower than permuted -> retrieval narrowing dominates",
        },
        "citation": "Simpson (1949) Nature 163; Hill (1973) Ecology 54(2) for eff_n = exp(H)",
        "deviation": "order-permutation null to separate temporal learning from window growth is ours",
        "caveat": "raw eff_n tracks library size; use eff_n_over_assets across segments. "
                  "Permutation preserves the injection multiset, so it cannot control for "
                  "retrieval bias in WHICH assets get injected -- that needs E2 (vary q)",
    }


class MergeLog:
    """把 governance_events 里的 pairwise_merge 摊平成「每次合并抹掉了多少区分」。

    这是 R_lost 唯一的直接观测口。merged_events[].from 保留了合并**前**双方的
    原文，content 是合并**后**的文本，所以「被抹掉的区分」可以真的算出来，而不是
    只能拿一个代理数去猜。

    任务序与 InjectionLog 保持一致（同样按文件 mtime 排），否则分段对不上。
    """

    def __init__(self) -> None:
        self.n_tasks = 0
        self.per_task_merged: list[int] = []      # 每个任务合并了几对
        self.per_task_reviewed: list[int] = []    # 每个任务审了几对
        self.per_task_lost_words: list[int] = []  # 每个任务被抹掉的独有词数
        self.per_task_from_words: list[int] = []  # 合并前双方独有词总数（归一化分母）
        self.per_task_retire: list[int] = []      # 执行掉的退休/改写条数

    @classmethod
    def load(cls, traj_dir: str, prefix: Optional[str] = None) -> "MergeLog":
        mlog = cls()
        files = sorted(glob.glob(os.path.join(traj_dir, "*.json")), key=os.path.getmtime)
        for path in files:
            try:
                with open(path) as fh:
                    doc = json.load(fh)
            except (OSError, ValueError):
                continue
            if prefix and not str(doc.get("item_id") or "").startswith(prefix):
                continue
            mlog._absorb(doc)
        return mlog

    def _absorb(self, doc: dict[str, Any]) -> None:
        merged = reviewed = lost_w = from_w = 0
        for ev in doc.get("governance_events") or []:
            if not isinstance(ev, dict) or ev.get("kind") != "pairwise_merge":
                continue
            merged += int(ev.get("merged") or 0)
            reviewed += int(ev.get("pairs_reviewed") or 0)
            for me in ev.get("merged_events") or []:
                if not isinstance(me, dict):
                    continue
                after = _content_words(me.get("content") or "")
                sides = [
                    _content_words(src.get("content") or "")
                    for src in (me.get("from") or [])
                    if isinstance(src, dict)
                ]
                if len(sides) < 2:
                    continue
                # 「区分」= 只属于一侧的词。合并后若这些词没进 content，
                # 该区分就被抹掉了，且不可逆。
                union = set().union(*sides)
                inter = set(sides[0])
                for s in sides[1:]:
                    inter &= s
                distinctive = union - inter
                from_w += len(distinctive)
                lost_w += len(distinctive - after)
        self.per_task_merged.append(merged)
        self.per_task_reviewed.append(reviewed)
        self.per_task_lost_words.append(lost_w)
        self.per_task_from_words.append(from_w)
        self.per_task_retire.append(len(doc.get("executed_retirements") or []))
        self.n_tasks += 1

    def segments(self, tasks_per_segment: int) -> list[dict[str, int]]:
        out: list[dict[str, int]] = []
        acc = {"merged": 0, "reviewed": 0, "lost_words": 0, "from_words": 0, "retire": 0}
        for i in range(self.n_tasks):
            acc["merged"] += self.per_task_merged[i]
            acc["reviewed"] += self.per_task_reviewed[i]
            acc["lost_words"] += self.per_task_lost_words[i]
            acc["from_words"] += self.per_task_from_words[i]
            acc["retire"] += self.per_task_retire[i]
            if (i + 1) % tasks_per_segment == 0:
                out.append(acc)
                acc = {k: 0 for k in acc}
        if any(acc.values()):
            out.append(acc)
        return out


def s4_cost_side(
    log: InjectionLog,
    mlog: MergeLog,
    tasks_per_segment: int = TASKS_PER_SEGMENT,
) -> dict[str, Any]:
    """[S4] 代价侧三项的逐段增量，以及它们是否单调 —— 决定停机判据能不能用阈值形式。

    为什么必须查单调性
    ------------------
    「一旦不划算就永远不划算」只证了收益侧单调（R_unseen 凸减）。要让**一次性
    阈值判据**等价于最优停机，还需要代价侧增量非减。这是单调停机问题的标准条件
    （Chow-Robbins-Siegmund，one-step lookahead 最优的充分条件）。
    如果代价侧非单调（例如库规模饱和后 A_crowd 增量 plateau，或证据门控开始剪掉
    坏资产使 A_misfire 增量下降），括号可以由负转正，一次性阈值就**失效**，必须
    改成滞后阈值（连续 k 段低于门限才停）。所以这一项不是补充，是判据成立的前提。

    三项的可测代理
    --------------
    ``R_lost``    每段被合并抹掉的独有词数 / 合并前独有词总数。
                  这是**直接观测**而非代理：merged_events 里有合并前双方原文和
                  合并后文本，词面上被丢掉的区分可以真的数出来。
                  它是 R_lost 的**上界**（词面丢失不等于语义丢失，换个说法表达
                  同一件事会被误判为丢失），因此判据偏保守 —— 会高估库损伤、
                  倾向于更早停机。保守方向是安全的。
    ``A_crowd``   段内注入的名额挤占。用 (1 - eff_n/n_assets) 度量：同一件事被
                  多条一起召回时，有效资产数远小于出现的资产数。
    ``A_misfire`` 段内 Judge 判 harmful 的注入次数占该段注入次数的比例。文档已
                  确认 harmful 直接对应 A_misfire。

    方法出处
    --------
    单调停机 / one-step lookahead 最优性：Chow, Robbins & Siegmund,
    "Great Expectations: The Theory of Optimal Stopping", 1971, Ch.3
    （monotone case，OLA 规则最优）。
    harmful 归因作为 misfire 观测量：arXiv:2605.22148 §5.1 的贡献率口径。

    与文档口径的偏离（复原时必读）
    ------------------------------
    1. 文档把三项当作抽象的 Delta_n，未给观测量。这里三项各自选了一个可数的代理，
       **三者量纲不同**（词占比 / 名额占比 / 次数占比），不能直接相加 —— 相加要
       先过 s5 的权重。文档原式直接把它们相减，那一步在量纲上是不闭合的。
    2. R_lost 的口径是词面而非语义，见 evolution_diagnostics.m4 同样的长度混淆
       讨论（真冗余条目词覆盖 ~0.59，真增量 0.54，落在噪声里）。所以本项只能读
       **相对趋势**，不要报绝对值。

    已知混淆变量
    ------------
    harmful 与 useful 都来自本系统自己的 Judge，是 verifier-free 信号，存在自我
    确认风险（arXiv:2607.07436：false-pass 偏差超阈值会让基于贡献的治理静默失效）。
    A_misfire 的绝对水平因此不可信，趋势相对可信。
    """
    # 前缀累计口径，与 S1 对齐。代价项和收益项必须同口径，否则 S5 的相减没有意义。
    mrg_segs = mlog.segments(tasks_per_segment)
    rows: list[dict[str, Any]] = []
    acc: Counter[str] = Counter()  # memory-only（用于A_crowd）
    acc_all: Counter[str] = Counter()  # 所有asset（用于A_misfire）
    acc_m = {"lost_words": 0, "from_words": 0, "merged": 0, "reviewed": 0, "retire": 0}
    for i, task in enumerate(log.per_task_injections, start=1):
        acc.update(task)
        acc_all.update(log.per_task_all_assets[i - 1])  # 累计所有asset
        if i % tasks_per_segment:
            continue
        k = i // tasks_per_segment - 1
        if k < len(mrg_segs):
            for key in acc_m:
                acc_m[key] += mrg_segs[k].get(key, 0)
        T = sum(acc.values())  # memory注入次数（用于A_crowd）
        T_all = sum(acc_all.values())  # 所有asset注入次数（用于A_misfire）
        if T < 2:
            continue
        counts = sorted(acc.values(), reverse=True)
        qs = [c / T for c in counts]
        ent = -sum(q * math.log2(q) for q in qs if q > 0)
        eff_ratio = (2 ** ent) / len(counts)
        # 修改：使用all_harm_count统计所有asset的harmful
        harm = sum(log.all_harm_count[aid] for aid in acc_all)
        from_w = acc_m["from_words"]
        rows.append({
            "segment": k,
            "n_tasks": i,
            "T": T,
            "T_all": T_all,  # 记录所有asset的注入次数
            "R_lost": (acc_m["lost_words"] / from_w) if from_w else 0.0,
            "R_lost_raw_words": acc_m["lost_words"],
            "merged_pairs": acc_m["merged"],
            "reviewed_pairs": acc_m["reviewed"],
            "A_crowd": 1 - eff_ratio,  # 仍基于memory（拥挤是memory库的概念）
            "A_misfire": harm / T_all if T_all > 0 else 0.0,  # 修改：分母用T_all
            "harm_events": harm,
            "retirements": acc_m["retire"],
        })

    def _mono(key: str) -> dict[str, Any]:
        vals = [r[key] for r in rows]
        deltas = [b - a for a, b in zip(vals, vals[1:])]
        if not deltas:
            return {"monotone_nondecreasing": None, "frac_nonneg": None, "net": None}
        nonneg = sum(1 for d in deltas if d >= 0) / len(deltas)
        return {
            "monotone_nondecreasing": all(d >= 0 for d in deltas),
            "frac_nonneg": nonneg,
            "net": vals[-1] - vals[0],
            "deltas": deltas,
        }

    mono = {k: _mono(k) for k in ("R_lost", "A_crowd", "A_misfire")}
    all_ok = all(v.get("monotone_nondecreasing") for v in mono.values())
    return {
        "metric": "S4 cost_side",
        "tasks_per_segment": tasks_per_segment,
        "segments": rows,
        "monotonicity": mono,
        "threshold_rule_valid": all_ok,
        "implication": (
            "cost-side increments non-decreasing -> one-shot threshold == optimal stopping"
            if all_ok else
            "cost-side NOT monotone -> one-shot threshold is only myopic; "
            "use hysteresis (stop after k consecutive sub-threshold segments)"
        ),
        "citation": "Chow, Robbins & Siegmund (1971) Ch.3 monotone case; arXiv:2605.22148 §5.1",
        "deviation": "doc gives abstract Delta_n with no observables; the three proxies are ours "
                     "and are NOT dimensionally commensurable (see s5 weights)",
        "caveat": "R_lost is token-level (upper bound, conservative); harmful is Judge-derived "
                  "(see arXiv:2607.07436) -> read trends, not absolute levels",
    }


def _effective_horizon(t_rem: float, rho: float) -> float:
    """有效视界 T_eff = sum_{t=1..T_rem} (1-rho)^t，封顶 1/rho。

    rho = 每任务资产失效率。文档末尾用「环境不更新」做免责声明，这里把它形式化：
    即便部署无限长，收益倍数也不会超过 1/rho。这同时干掉两个极端结论
    （「跑得久就该一直演化」与「括号一负就永远该停」）。
    """
    if rho <= 0:
        return float(t_rem)
    return (1 - (1 - rho) ** t_rem) / rho


def s5_stopping_ratio(
    s1: dict[str, Any],
    s4: dict[str, Any],
    t_rem: float,
    rho: float = DEFAULT_RHO,
    lam: float = DEFAULT_LAMBDA,
    weights: Optional[dict[str, float]] = None,
    token_cost_per_step: float = 1.0,
) -> dict[str, Any]:
    """[S5] 停机判据 G(n)：收益与代价的无量纲比值，G < 1 则停。

    定义
    ----
        G(n) = T_eff * kappa * margin
               ---------------------------------------------------------
               lam*dC + T_eff*(w_l*dR_lost + w_c*dA_crowd + w_m*dA_misfire)

    分子分母同除单位效用 v，所以 ``weights`` 与 ``lam`` 都是**相对 v 的比值**，
    真实自由度是 4 个而不是 5 个。默认全 1 只是一个中性起点，**不是标定值**；
    真实标定要在冻结 eval 上回归 Delta_U（本模块拿不到那个数，见 caveat）。

    三个结构性修正（相对文档原式）
    ------------------------------
    1. **kappa 换算**：margin 的时钟是注入次数，代价项的时钟是任务；分子乘 kappa
       把两者对齐。文档原式缺这个因子。
    2. **代价项同乘 T_eff**：抹掉的区分、被挤掉的名额、投错的次数都是持续性损伤，
       之后每个任务都在付；只有 token 是一次性的，故只有它留在分母外。这一点文档
       是对的，本实现保留。
    3. **T_rem -> T_eff**：用失效率 rho 折现，封顶 1/rho。文档用括号免责「环境不
       更新」，这里把它变成参数。

    尚未闭合的一项（诚实标注）
    --------------------------
    文档原式在 online regime 下还应有 ``+ ell(n)``（演化步吃掉一个部署任务的机会
    成本，是水平量、比边际大一个量级）。本实现按 **offline 演化** 处理，即演化不
    消耗部署任务，故不含该项。若 SEA 是在线演化，判据会系统性偏向过早停机。
    ``regime`` 字段显式记录这个选择。

    方法出处
    --------
    比值形式的停机判据 = one-step lookahead 规则的归一化写法，
    Chow, Robbins & Siegmund (1971) Ch.3。折现视界是标准的 geometric discounting。

    已知混淆变量 / 不可解的部分
    --------------------------
    R_lost 的权重 w_l 原则上不可直接观测 —— 被合并掉的区分「本来能带来多少效用」
    按定义不可逆。本模块用词面丢失作**上界**代理，故 G 是保守下界：G<1 就停是
    安全的，反之不然。要拿到真值需 fork-on-mutate 回溯重放（不在离线范围内）。
    """
    w = {"R_lost": 1.0, "A_crowd": 1.0, "A_misfire": 1.0}
    w.update(weights or {})
    t_eff = _effective_horizon(t_rem, rho)

    rows: list[dict[str, Any]] = []
    cost_by_seg = {r["segment"]: r for r in s4["segments"]}
    prev: Optional[dict[str, Any]] = None
    for s in s1["cumulative"]:
        c = cost_by_seg.get(s["segment"])
        if c is None:
            continue
        # 代价项用逐段增量；首段无前值，按 0 处理（首段没有"上一段"可比）。
        d_lost = (c["R_lost"] - prev["R_lost"]) if prev else 0.0
        d_crowd = (c["A_crowd"] - prev["A_crowd"]) if prev else 0.0
        d_mis = (c["A_misfire"] - prev["A_misfire"]) if prev else 0.0
        prev = c

        gain = t_eff * s["kappa"] * s["margin"]
        damage = t_eff * (
            w["R_lost"] * max(0.0, d_lost)
            + w["A_crowd"] * max(0.0, d_crowd)
            + w["A_misfire"] * max(0.0, d_mis)
        )
        token = lam * token_cost_per_step
        denom = token + damage
        # 盈亏平衡价：使 G=1 的 lambda。它把「停不停」翻译成「愿意为一单位效用付
        # 多少 token」，不依赖任何归一化选择，是本模块唯一可直接汇报的定价量。
        lam_star = ((gain - damage) / token_cost_per_step) if token_cost_per_step > 0 else None
        rows.append({
            "segment": s["segment"],
            "margin": s["margin"],
            "kappa": s["kappa"],
            "gain": gain,
            "damage": damage,
            "token_cost": token,
            "G": (gain / denom) if denom > 0 else None,
            "lambda_breakeven": lam_star,
            "decision": ("continue" if denom > 0 and gain / denom >= 1 else "stop"),
            "d_R_lost": d_lost,
            "d_A_crowd": d_crowd,
            "d_A_misfire": d_mis,
        })

    first_stop = next((r["segment"] for r in rows if r["decision"] == "stop"), None)
    # 括号符号：净收益 gain - damage 是否为正。这是文档里「括号为正才是部署越长
    # 越该演化」的直接读数，与 lambda 无关（lambda 只影响右边的 token 门槛）。
    bracket = [r["gain"] - r["damage"] for r in rows]
    n_pos = sum(1 for b in bracket if b > 0)
    return {
        "metric": "S5 stopping_ratio",
        "regime": "offline_evolution (no +ell(n) opportunity-cost term)",
        "params": {
            "t_rem": t_rem, "rho": rho, "t_eff": t_eff,
            "lambda": lam, "weights": w,
            "token_cost_per_step": token_cost_per_step,
        },
        "segments": rows,
        "first_stop_segment": first_stop,
        "bracket_positive_segments": n_pos,
        "bracket_positive_frac": (n_pos / len(rows)) if rows else None,
        "bracket_reading": (
            "bracket = gain - damage, lambda-free. Positive => longer deployment argues FOR "
            "evolving; negative => longer deployment argues for stopping sooner, because every "
            "remaining task keeps paying for library damage already done."
        ),
        "citation": "Chow, Robbins & Siegmund (1971) Ch.3 (one-step lookahead, normalized)",
        "deviation": "adds kappa clock conversion and T_eff discounting; doc has neither",
        "caveat": "weights are relative to unit utility v and are NOT calibrated here "
                  "(needs Delta_U regression on a frozen eval); w_R_lost rides on a "
                  "token-level UPPER bound, so G is a conservative lower bound",
    }


def estimate_rho(log: InjectionLog, tasks_per_segment: int = TASKS_PER_SEGMENT) -> dict[str, Any]:
    """从注入日志标定资产失效率 rho —— T_eff 的唯一输入。

    定义
    ----
    对每条资产，取它「首次注入」与「末次注入」之间的存活跨度（以任务序为单位）。
    在几何失效模型下，存活期望 = 1/rho，故 ``rho_hat = 1 / mean_lifespan``。

    右删失
    ------
    在观测窗末尾仍活跃的资产其寿命被截断，直接取均值会**低估**寿命、**高估** rho，
    从而低估 T_eff、偏向早停。这里同时给出两个数：
      * ``rho_naive``      全样本，含删失（保守，偏向早停）
      * ``rho_uncensored`` 只用末次注入距窗口结束 >= 1 段的资产（缓解删失）
    报告用哪个必须写明。

    方法出处
    --------
    几何/指数失效下 E[lifespan] = 1/rho 是标准结论。右删失的处理这里只做最朴素的
    子集筛选，不是 Kaplan-Meier —— 真要做生存分析应上 KM 估计，属未做的 TODO。
    """
    n = log.n_tasks
    if not n:
        return {"rho_naive": None, "rho_uncensored": None}
    last: dict[str, int] = {}
    for idx, task in enumerate(log.per_task_injections):
        for mid in task:
            last[mid] = idx
    spans = [last[m] - log.first_task[m] + 1 for m in log.first_task if m in last]
    keep = [
        last[m] - log.first_task[m] + 1
        for m in log.first_task
        if m in last and (n - last[m]) >= tasks_per_segment
    ]
    mean_all = sum(spans) / len(spans) if spans else None
    mean_keep = sum(keep) / len(keep) if keep else None
    return {
        "n_assets": len(spans),
        "n_uncensored": len(keep),
        "mean_lifespan_tasks": mean_all,
        "mean_lifespan_uncensored": mean_keep,
        "rho_naive": (1 / mean_all) if mean_all else None,
        "rho_uncensored": (1 / mean_keep) if mean_keep else None,
        "t_eff_cap_naive": mean_all,
        "citation": "geometric survival: E[lifespan] = 1/rho",
        "caveat": "right-censored at the observation window; rho_naive OVERSTATES rho "
                  "-> understates T_eff -> biases toward stopping early. Kaplan-Meier is a TODO",
    }


def analyze(
    traj_dir: str,
    label: str,
    prefix: Optional[str] = None,
    tasks_per_segment: int = TASKS_PER_SEGMENT,
    t_rem: Optional[float] = None,
    rho: Optional[float] = None,
    lam: float = DEFAULT_LAMBDA,
    include_attempts: bool = False,
) -> dict[str, Any]:
    """跑全部五项，返回可 json.dump 的 dict。"""
    log, mlog = load_logs(traj_dir, prefix=prefix, include_attempts=include_attempts)
    s1 = s1_level_and_margin(log, tasks_per_segment)
    s2 = s2_dual_slope(s1)
    s3 = s3_concentration(log, tasks_per_segment)
    s4 = s4_cost_side(log, mlog, tasks_per_segment)
    rho_est = estimate_rho(log, tasks_per_segment)
    rho_use = rho if rho is not None else (rho_est.get("rho_uncensored")
                                          or rho_est.get("rho_naive") or DEFAULT_RHO)
    t_rem_use = t_rem if t_rem is not None else float(log.n_tasks)
    s5 = s5_stopping_ratio(s1, s4, t_rem=t_rem_use, rho=rho_use, lam=lam)

    # lambda 敏感性：G 的分母里 token 项随 lambda 线性变化，扫一遍看停机点漂移。
    sweep = []
    for mult in (0.1, 0.3, 1.0, 3.0, 10.0):
        alt = s5_stopping_ratio(s1, s4, t_rem=t_rem_use, rho=rho_use, lam=lam * mult)
        sweep.append({
            "lambda": lam * mult,
            "first_stop_segment": alt["first_stop_segment"],
            "n_continue": sum(1 for r in alt["segments"] if r["decision"] == "continue"),
        })

    return {
        "label": label,
        "traj_dir": traj_dir,
        "prefix": prefix,
        "n_tasks": log.n_tasks,
        "n_memories": log.n_memories,
        "n_injections": log.n_injections,
        "include_attempts": include_attempts,
        "rho_estimate": rho_est,
        "s1": s1,
        "s2": s2,
        "s3": s3,
        "s4": s4,
        "s5": s5,
        "lambda_sweep": sweep,
    }


def _fmt(x: Optional[float], spec: str = ".4f") -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)


def print_report(r: dict[str, Any]) -> None:
    print(f"\n{'=' * 78}")
    print(f"{r['label']}: {r['n_tasks']} tasks / {r['n_memories']} assets "
          f"/ {r['n_injections']} injections")
    print("=" * 78)

    s1 = r["s1"]
    ov = s1["overall"]
    print("\n[S1] level vs margin  (cumulative prefix; closed-form r=2, not a difference)")
    print(f"  overall  f1={ov['f1']} f2={ov['f2']} T={ov['T']}  kappa={_fmt(ov['kappa'], '.1f')}")
    print(f"           level={_fmt(ov['level'])}  margin={_fmt(ov['margin'], '.3e')}")
    if s1["cumulative"]:
        print("    n       " + " ".join(f"{s['n_tasks']:>8d}" for s in s1["cumulative"]))
        print("    level   " + " ".join(f"{s['level']:>8.4f}" for s in s1["cumulative"]))
        print("    margin  " + " ".join(f"{s['margin']:>8.1e}" for s in s1["cumulative"]))
        print("    ratio   " + " ".join(
            f"{s['ratio']:>8.4f}" if s["ratio"] is not None else "     n/a"
            for s in s1["cumulative"]))

    s2 = r["s2"]
    print("\n[S2] dual-slope test  (theory forces gap == 1, zero free params)")
    print(f"  beta_level={_fmt(s2['beta_level'], '.3f')} (R2={_fmt(s2['r2_level'], '.3f')})  "
          f"beta_margin={_fmt(s2['beta_margin'], '.3f')} (R2={_fmt(s2['r2_margin'], '.3f')})")
    print(f"  gap={_fmt(s2['gap'], '.3f')}  expected=1.000  "
          f"abs_err={_fmt(s2['gap_abs_error'], '.3f')}  "
          f"implied Zipf s={_fmt(s2['implied_zipf_s'], '.2f')}")

    s3 = r["s3"]
    print("\n[S3] concentration control  (is the level drop real coverage?)")
    if s3["cumulative"]:
        print("    level    " + " ".join(f"{x['level']:.4f}" for x in s3["cumulative"]))
        print("    eff_n/N  " + " ".join(f"{x['eff_n_over_assets']:.4f}" for x in s3["cumulative"]))
        print("    top10%   " + " ".join(f"{x['top10_share']:.4f}" for x in s3["cumulative"]))
    print(f"  observed beta={_fmt(s3['observed_beta'], '.3f')}  "
          f"order-permuted beta={_fmt(s3['permuted_beta'], '.3f')} "
          f"(n={s3['n_permutations']})  excess={_fmt(s3['beta_excess'], '+.3f')}")
    print(f"  VERDICT: {s3['verdict']}")

    s4 = r["s4"]
    print("\n[S4] cost side  (monotonicity decides if a one-shot threshold is valid)")
    if s4["segments"]:
        print("    R_lost    " + " ".join(f"{x['R_lost']:.3f}" for x in s4["segments"]))
        print("    A_crowd   " + " ".join(f"{x['A_crowd']:.3f}" for x in s4["segments"]))
        print("    A_misfire " + " ".join(f"{x['A_misfire']:.3f}" for x in s4["segments"]))
    for k, v in s4["monotonicity"].items():
        print(f"    {k:<10} non-decreasing={v['monotone_nondecreasing']}  "
              f"frac_nonneg={_fmt(v['frac_nonneg'], '.2f')}  net={_fmt(v['net'], '+.4f')}")
    print(f"  threshold_rule_valid={s4['threshold_rule_valid']}")
    print(f"  -> {s4['implication']}")

    rho = r["rho_estimate"]
    print("\n[rho] asset decay  (feeds T_eff, capped at 1/rho)")
    print(f"  mean_lifespan={_fmt(rho['mean_lifespan_tasks'], '.1f')} tasks  "
          f"rho_naive={_fmt(rho['rho_naive'], '.4f')}  "
          f"rho_uncensored={_fmt(rho['rho_uncensored'], '.4f')} "
          f"(n={rho['n_uncensored']}/{rho['n_assets']})")

    s5 = r["s5"]
    p = s5["params"]
    print(f"\n[S5] stopping ratio G(n)   regime={s5['regime']}")
    print(f"  T_rem={_fmt(p['t_rem'], '.0f')} rho={_fmt(p['rho'], '.4f')} "
          f"-> T_eff={_fmt(p['t_eff'], '.1f')}   lambda={_fmt(p['lambda'], '.2f')} weights={p['weights']}")
    if s5["segments"]:
        print("    G        " + " ".join(
            (_fmt(x["G"], ".2f") if x["G"] is not None else "n/a") for x in s5["segments"]))
        print("    lam*     " + " ".join(
            _fmt(x["lambda_breakeven"], ".3f") for x in s5["segments"]))
        print("    decision " + " ".join(
            ("cont" if x["decision"] == "continue" else "STOP") for x in s5["segments"]))
    print(f"  first_stop_segment={s5['first_stop_segment']}   "
          f"bracket>0 in {s5['bracket_positive_segments']} segs "
          f"({_fmt(s5['bracket_positive_frac'], '.0%')})")
    print("  lambda sweep (first_stop_segment):")
    for sw in r["lambda_sweep"]:
        print(f"    lambda={sw['lambda']:>8.2f}  first_stop={sw['first_stop_segment']}  "
              f"n_continue={sw['n_continue']}")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Stopping-criterion analysis over persisted trajectories (read-only)."
    )
    ap.add_argument("--dataset", default="lifelong",
                    help="results/<dataset>/trajectories (default: lifelong)")
    ap.add_argument("--traj", default=None, help="explicit trajectory dir, overrides --dataset")
    ap.add_argument("--segment", type=int, default=TASKS_PER_SEGMENT,
                    help=f"tasks per segment (default: {TASKS_PER_SEGMENT})")
    ap.add_argument("--t-rem", type=float, default=None,
                    help="remaining deployment tasks (default: observed n_tasks)")
    ap.add_argument("--rho", type=float, default=None,
                    help="asset decay rate; default = estimated from the log")
    ap.add_argument("--lam", type=float, default=DEFAULT_LAMBDA,
                    help=f"price of utility lambda (default: {DEFAULT_LAMBDA})")
    ap.add_argument("--include-attempts", action="store_true",
                    help="keep *.attemptN.json retry snapshots (default: excluded; "
                         "they double-count injections of the same task)")
    ap.add_argument("--json", default=None, help="write full results to this JSON path")
    args = ap.parse_args(argv)

    traj_dir = args.traj or _default_traj_dir(args.dataset)
    if not os.path.isdir(traj_dir):
        ap.error(f"no such trajectory dir: {traj_dir}")
    label = args.dataset if not args.traj else os.path.basename(traj_dir.rstrip("/"))

    report = analyze(
        traj_dir, label,
        tasks_per_segment=args.segment,
        t_rem=args.t_rem, rho=args.rho, lam=args.lam,
        include_attempts=args.include_attempts,
    )
    if report["n_tasks"]:
        print_report(report)
    else:
        print(f"no usable trajectories in {traj_dir}")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

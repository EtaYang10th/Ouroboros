#!/usr/bin/env python3
"""演化程度诊断：从已落盘的 trajectory 反算「资产池是否还在变好」。

回答三个正交的问题（三者可观测量不同，不能塌成一个标量）：

  时间维度  再演化 n 个任务，资产池还会不会变好          -> M1 / M2 / M3
  空间维度  任务分布里还有多少区域没有资产覆盖            -> M1
  结构维度  库内部是否重复、是否有该合并没合并的          -> M4

只读 results/<dataset>/trajectories/*.json，不改控制流、不写资产、不调 LLM。
任务无关：只消费 subtask_records[].injected_memories / .asset_verdicts，
所以任何数据集都能跑，不需要 patch。

[M1] [M2] [M3] [M4] [M5] 的方法出处、与原论文的偏离、以及已知混淆变量，
逐条写在下面各 metric 函数的 docstring 里 —— 那是复原原始实现的唯一依据，
不要只看函数名。

用法（从 framework 根目录）：
  python3 -m ouroboros.eval.evolution_diagnostics --dataset lifelong
  python3 -m ouroboros.eval.evolution_diagnostics --dataset lifelong --split-by-prefix
  python3 -m ouroboros.eval.evolution_diagnostics --traj results/lifelong/trajectories
  python3 -m ouroboros.eval.evolution_diagnostics --dataset lifelong --json out.json
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import os
import re
from collections import Counter, defaultdict
from typing import Any, Iterable, Optional

#: Jaccard 阈值：两条记忆的内容词集重叠到这个程度就算近重复（M4）。
DEDUP_JACCARD = 0.5

#: Hoeffding 置信半径用的失败概率 δ（M5）。Ratchet 的 Default 取 1e-3。
HOEFFDING_DELTA = 1e-3

#: Ratchet Default 的证据下限与退休阈值（M5，仅作对照打印，本模块不执行退休）。
RATCHET_N_MIN = 100
RATCHET_TAU = 0.10

_WORD_RE = re.compile(r"[a-z0-9_]+")

# 功能词。不剔掉它们，任何两条记忆都会因为共享 "the/of/in" 而虚高相似度。
_STOPWORDS = frozenset("""
a an the and or but if is are was were be to of in on at by for with from as
into it its that this these those you your we our not no do does did have has
had will would can could may might should must when where which who what while
than then so because also each any all more most other same both few via yet
""".split())

def _content_words(text: str) -> set[str]:
    return {
        w for w in _WORD_RE.findall((text or "").casefold())
        if len(w) > 2 and w not in _STOPWORDS
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class InjectionLog:
    """把一批 trajectory 摊平成「注入事件流」，四个指标都建立在它之上。

    时间序用文件 mtime 排序，而不是 item_id —— trajectory 文件名是数据集的
    item id（如 ``db_bench:100``），字典序不等于执行序。mtime 是我们手上唯一
    的执行顺序代理；它的弱点是重跑会刷新 mtime，所以 M2/M3 的时间趋势只在
    「一次连续 run 的产物目录」上成立。
    """

    def __init__(self) -> None:
        self.n_tasks = 0
        # Memory-only统计（向后兼容）
        self.inject_count: Counter[str] = Counter()   # mem_id -> 被注入次数
        self.useful_count: Counter[str] = Counter()   # Judge 判 decisive-positive
        self.harm_count: Counter[str] = Counter()     # Judge 判 decisive-negative
        self.succ_count: Counter[str] = Counter()     # in-play 时 subtask 成功
        self.fail_count: Counter[str] = Counter()     # in-play 时 subtask 失败
        self.first_task: dict[str, int] = {}          # mem_id -> 首次注入的任务序号
        self.content: dict[str, str] = {}
        self.per_task_injections: list[Counter[str]] = []

        # All-asset统计（memory + tool + skill）用于A_misfire计算
        self.all_inject_count: Counter[str] = Counter()   # 所有asset的投递次数
        self.all_harm_count: Counter[str] = Counter()     # 所有asset的harmful次数
        self.all_useful_count: Counter[str] = Counter()   # 所有asset的useful次数
        self.per_task_all_assets: list[Counter[str]] = []  # 每任务的所有asset投递

    @classmethod
    def load(cls, traj_dir: str, prefix: Optional[str] = None) -> "InjectionLog":
        log = cls()
        files = sorted(glob.glob(os.path.join(traj_dir, "*.json")), key=os.path.getmtime)
        for path in files:
            try:
                with open(path) as fh:
                    doc = json.load(fh)
            except (OSError, ValueError):
                continue
            if prefix and not str(doc.get("item_id") or "").startswith(prefix):
                continue
            log._absorb(doc)
        return log

    def _absorb(self, doc: dict[str, Any]) -> None:
        idx = self.n_tasks
        this_task: Counter[str] = Counter()
        this_task_all: Counter[str] = Counter()  # 所有asset（memory/tool/skill）

        for sub in doc.get("subtask_records") or []:
            ok = sub.get("subtask_outcome") == "success"
            # Memory注入统计（保留原有逻辑）
            for mem in sub.get("injected_memories") or []:
                mid = mem.get("id")
                if not mid:
                    continue
                self.inject_count[mid] += 1
                this_task[mid] += 1
                self.content[mid] = mem.get("content") or ""
                self.first_task.setdefault(mid, idx)
                if ok:
                    self.succ_count[mid] += 1
                else:
                    self.fail_count[mid] += 1

            # Asset verdicts统计（扩展到所有asset类型）
            for verdict in sub.get("asset_verdicts") or []:
                kind = verdict.get("kind")
                ref = verdict.get("ref")
                if not ref:
                    continue
                contribution = verdict.get("contribution")

                # 统计所有asset类型（memory/tool/skill）
                self.all_inject_count[ref] += 1
                this_task_all[ref] += 1
                if contribution in ("useful", "core"):
                    self.all_useful_count[ref] += 1
                elif contribution == "harmful":
                    self.all_harm_count[ref] += 1

                # 保留memory-only统计（向后兼容）
                if kind == "memory":
                    # "core" is the pre-rename word; historical trajectories still
                    # carry it, so both spellings count as decisive-positive.
                    if contribution in ("useful", "core"):
                        self.useful_count[ref] += 1
                    elif contribution == "harmful":
                        self.harm_count[ref] += 1

        self.per_task_injections.append(this_task)
        self.per_task_all_assets.append(this_task_all)
        self.n_tasks += 1

    @property
    def n_memories(self) -> int:
        return len(self.inject_count)

    @property
    def n_injections(self) -> int:
        return sum(self.inject_count.values())

    def segments(self, tasks_per_segment: int) -> Iterable[Counter[str]]:
        """按任务数切段，产出每段自己的 mem_id -> 段内注入次数。"""
        buf: Counter[str] = Counter()
        for i, task in enumerate(self.per_task_injections, start=1):
            buf.update(task)
            if i % tasks_per_segment == 0:
                yield buf
                buf = Counter()
        if buf:
            yield buf

def m1_good_turing(log: InjectionLog, tasks_per_segment: int = 80) -> dict[str, Any]:
    """[M1] 有多少「样本」是资产池没覆盖到的 —— Good-Turing 新颖度质量。

    定义
    ----
    ``GT = f1 / T``，其中 f1 = 恰好只被注入过 1 次的记忆条数，T = 总注入次数。
    读法：下一次注入，有 GT 的概率碰到一条此前从未注入过的记忆。GT 越小，说明
    现有资产已经覆盖住任务分布，继续跑挖不出新东西。

    方法出处
    --------
    Good-Turing 频率估计本身：I. J. Good, "The population frequencies of species
    and the estimation of population parameters", Biometrika 40(3-4), 1953。
    原始动机是「估计还有多少物种没被观测到」，靠的正是 f1（只见过一次的物种数）。

    近期在 ML/LLM 语境下的同类用法（作为「这个工具被广泛使用」的旁证，不是本
    实现的来源）：
      - Evaluating the Unseen Capabilities: How Many Theorems Do LLMs Know?
        arXiv:2506.02058
      - Blind-Spot Mass: A Good-Turing Framework for Quantifying Deployment
        Coverage Risk in Machine Learning Systems, arXiv:2604.05057

    与原论文的偏离（复原时必读）
    ----------------------------
    arXiv:2506.02058 用的是 **smoothed** Good-Turing（SGT，Orlitsky et al.），
    把前 k 个 prevalence count {n_s} 加权求和，用来外推「接下来 t*n 次查询会
    出现多少新条目」。本实现只算最朴素的 f1/T。朴素版是无偏的但方差极大 ——
    这正是原文要用平滑变体的理由。所以：
      * 本函数的输出不能标称为 arXiv:2506.02058 的方法；
      * 若要与该文对齐，需实现 SGT 并给出外推区间，那是一个未做的 TODO。

    分段口径
    --------
    ``segments`` 每段独立计算 f1/T，分母是**该段内的总注入次数**（不是段内任务
    数，也不跨段累计）。这样得到的是可动态监控的时间序列；``overall`` 那个值
    分母是全量注入次数，两者不可直接比较（全局 T 大得多，GT 会系统性偏小）。
    """
    total_T = log.n_injections
    f1_all = sum(1 for v in log.inject_count.values() if v == 1)
    f2_all = sum(1 for v in log.inject_count.values() if v == 2)
    segs = []
    for i, seg in enumerate(log.segments(tasks_per_segment)):
        T = sum(seg.values())
        if not T:
            continue
        f1 = sum(1 for v in seg.values() if v == 1)
        segs.append({"segment": i, "T": T, "f1": f1, "gt": f1 / T})
    return {
        "metric": "M1 good_turing_novelty",
        "overall": {
            "T": total_T,
            "f1": f1_all,
            "f2": f2_all,
            "gt": (f1_all / total_T) if total_T else None,
        },
        "tasks_per_segment": tasks_per_segment,
        "segments": segs,
        "citation": "Good (1953) Biometrika; cf. arXiv:2506.02058 (SGT), arXiv:2604.05057",
        "deviation": "naive f1/T, NOT the smoothed estimator used in arXiv:2506.02058",
    }

def m2_new_per_decile(log: InjectionLog, n_buckets: int = 10) -> dict[str, Any]:
    """[M2] 新增资产本身是不是在衰减 —— 首次注入曲线。

    定义
    ----
    把任务流按执行顺序切成 n_buckets 段，数每段里「**第一次被注入**」的记忆条数。
    单调衰减 = 资产池在饱和；不衰减 = 还在长。

    口径警告（这一条最容易被写错）
    ------------------------------
    数的是「首次**被注入**」，不是「首次**被用上**」。注入只代表 Manager 把它
    递交给了 Worker，不代表它影响了结果 —— 后者要看 M3 的 useful 归因。所以本指标
    支持的结论只能是「新出现的资产越来越少」，**不能**说成「能被用上的新资产越来
    越少」。

    方法出处
    --------
    无直接论文来源。它就是 M1 novelty 的时间展开，属于本项目的原创口径。

    已知混淆变量
    ------------
    数据集内部若有多个子集且执行上前后相连（如 lifelong 先跑完 db_bench 再跑
    os_interaction），子集切换点会让曲线重新抬头 —— 那是换了任务分布，不是资产
    池重新变年轻。诊断混合数据集时请配合 --split-by-prefix 分子集看。
    """
    n = log.n_tasks
    if not n:
        return {"metric": "M2 new_per_decile", "buckets": []}
    size = max(1, n // n_buckets)
    counts = [0] * (n // size + 1)
    for _mid, first in log.first_task.items():
        counts[first // size] += 1
    return {
        "metric": "M2 new_per_decile",
        "n_tasks": n,
        "tasks_per_bucket": size,
        "buckets": counts,
        "citation": "no direct source; time-unfolding of M1 (this project's own framing)",
        "caveat": "counts FIRST INJECTION, not first useful use (see M3 for usefulness)",
    }

def m3_cohort_quality(log: InjectionLog, n_cohorts: int = 5) -> dict[str, Any]:
    """[M3] 后期写的东西质量在降吗 —— 按出生时间分组的 ever-useful 比例。

    定义
    ----
    按「首次注入的时间」把记忆分成 n_cohorts 组（出生代际），每组算：
      * ``ever_useful``：至少被 Judge 判过一次 useful（decisive-positive）的比例
      * ``avg_reuse``：组内平均被注入次数

    两个数回答不同的问题，别混：ever_useful 问「写出来的东西有用吗」，avg_reuse 问
    「写出来的东西还有人要吗」。一条记忆可以被注入 30 次却从不决定任何事（复用高
    质量差），也可以只用过 1 次但那次是决定性的（复用低质量好）。

    方法出处
    --------
    思路取自 attribution verdicts：
      Library Drift: Diagnosing and Fixing a Silent Failure Mode in
      Self-Evolving LLM Skill Libraries, arXiv:2605.19576, §4.2
      （原文的 verdict 是 helped / hurt / neutral / inapplicable，一条 failure
      capsule 由独立的 Critic LLM 打标；"hurt 比例上升"被当作漂移的领先指标。）
    以及 router engagement（同文 §4.3）——我们的 avg_reuse 是它在资产侧的对偶。

    与原论文的偏离（复原时必读）
    ----------------------------
    1. 原文看的是**全库** mean ĉ 的走势；「按出生代际分 cohort 看趋势」是我们加的，
       原文没有这个切法。
    2. 我们把 Judge 的 useful/harmful 归因当作 verdict 源，而原文的 verdict 来自
       一个独立 Critic。二者都是 LLM 判决，但归因是在 asset pass 里顺带产出的。
    3. 原文没有给 ever_useful 的健康区间（他们给的是 router engagement 70-80%）。
       所以不要对某个绝对值下「高/低」的判断，只读**相对前期的落差**。

    已知风险
    --------
    useful/harmful 全部来自本系统自己的 Judge，属于 verifier-free 信号，存在自我
    确认风险。若 Judge 的 false-pass 偏差超过阈值，基于贡献的退休会**静默失效**、
    且不体现在任何聚合指标上，见：
      The Blind Curator: How a Biased Judge Silently Disables Skill Retirement
      in Self-Evolving Agents, arXiv:2607.07436
    有外部 verifier 的数据集（如 lifelong 的 DB/OS/KG）应当用它校准归因可信度。
    """
    n = log.n_tasks
    if not n:
        return {"metric": "M3 cohort_quality", "cohorts": []}
    size = max(1, n // n_cohorts)
    groups: dict[int, list[str]] = defaultdict(list)
    for mid, first in log.first_task.items():
        groups[min(n_cohorts - 1, first // size)].append(mid)
    cohorts = []
    for c in sorted(groups):
        mids = groups[c]
        cohorts.append({
            "cohort": c,
            "n_new": len(mids),
            "ever_useful": sum(1 for m in mids if log.useful_count[m] > 0) / len(mids),
            "avg_reuse": sum(log.inject_count[m] for m in mids) / len(mids),
        })
    total = log.n_memories
    return {
        "metric": "M3 cohort_quality",
        "tasks_per_cohort": size,
        "cohorts": cohorts,
        "library_ever_useful": (
            sum(1 for m in log.inject_count if log.useful_count[m] > 0) / total
        ) if total else None,
        "library_never_decisive": (
            sum(1 for m in log.inject_count
                if log.useful_count[m] == 0 and log.harm_count[m] == 0) / total
        ) if total else None,
        "citation": "arXiv:2605.19576 §4.2/§4.3 (attribution verdicts, engagement)",
        "deviation": "cohort-by-birth-time split is ours; source uses whole-library mean",
        "risk": "verdicts come from our own Judge; see arXiv:2607.07436 (false-pass bias)",
    }

def m4_dedup_headroom(log: InjectionLog, threshold: float = DEDUP_JACCARD) -> dict[str, Any]:
    """[M4] 该合并的还有多少 —— 库内近重复的压缩余量。

    定义
    ----
    对全库两两算内容词集的 Jaccard，>= threshold 连边，取单链连通分量。
    ``headroom = 1 - 簇数 / 条数``：若把每个簇合成一条，库能缩小的比例。

    方法出处
    --------
    思路取自 bank 级 diversity 目标：
      SkillBrew: Multi-Objective Curation of Skill Banks for LLM Agents,
      arXiv:2605.29440, §3.2 Eq.(6)
      原文用 L2-normalized skill embedding 的 Gram 矩阵：
      ``J_div(B) = det(G + eps*I)^(1/|B|)``，度量 embedding 张成的几何体积。
    同文还给了 coverage（Eq.7-9，density x usage），本模块没实现 —— 见下 TODO。

    与原论文的偏离（复原时必读）
    ----------------------------
    我们用**词集 Jaccard 单链聚类**代替 Gram 行列式，纯粹因为它不需要跑 embedding，
    能直接在离线 trajectory 上算。代价有两个：
      1. 词面重叠 != 语义重复。换说法表达同一件事的两条记忆抓不到（这个现象在
         patch/lifelong_patch/redundancy.py 里有实测：真正冗余的条目词覆盖只到
         ~0.59，而真正增量的条目在 0.54，落在噪声里）。
      2. **长度混淆**：文本越长，Jaccard 越难达到阈值。所以不同数据集之间的
         headroom 不可直接比较，除非先控制记忆长度。本函数因此一并输出
         median_content_len / mean_content_len，任何跨数据集对比都必须把它带上。

    TODO（复原到原论文口径）
    ------------------------
    改用 MemoryVault 已有的 embedding 算 J_div = det(G+eps I)^(1/|B|)，并补上
    SkillBrew 的 J_cov = density x usage。usage 项（至少被检索过一次的资产占比）
    需要「库内全部资产」做分母，而本模块只看得到**被注入过**的资产，天然拿不到
    dormant（从未被检索）的那部分 —— 要算 usage 必须去读 .sea/ 的资产池而不是
    trajectory。
    """
    ids = sorted(log.inject_count)
    if not ids:
        return {"metric": "M4 dedup_headroom", "headroom": None}
    tokens = {mid: _content_words(log.content.get(mid, "")) for mid in ids}
    adjacency: dict[str, set[str]] = defaultdict(set)
    dup_pairs = 0
    for a, b in itertools.combinations(ids, 2):
        if _jaccard(tokens[a], tokens[b]) >= threshold:
            dup_pairs += 1
            adjacency[a].add(b)
            adjacency[b].add(a)
    seen: set[str] = set()
    clusters = 0
    for start in ids:
        if start in seen:
            continue
        clusters += 1
        stack = [start]
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            stack.extend(adjacency[node] - seen)
    lengths = sorted(len(log.content.get(m, "")) for m in ids)
    return {
        "metric": "M4 dedup_headroom",
        "n_memories": len(ids),
        "jaccard_threshold": threshold,
        "near_dup_pairs": dup_pairs,
        "clusters": clusters,
        "headroom": 1 - clusters / len(ids),
        "median_content_len": lengths[len(lengths) // 2],
        "mean_content_len": sum(lengths) / len(lengths),
        "citation": "arXiv:2605.29440 §3.2 Eq.(6) J_div",
        "deviation": "token-Jaccard single-link instead of Gram determinant over embeddings",
        "caveat": "LENGTH-CONFOUNDED: longer texts reach threshold less easily; "
                  "never compare headroom across datasets without comparing content_len",
    }

def _hoeffding_eps(n: int, delta: float = HOEFFDING_DELTA) -> float:
    """Ratchet 口径的置信半径：eps = sqrt(ln(2/delta) / (2n))。

    数值参照（delta=1e-3）：n=20 -> 0.436, n=30 -> 0.356, n=100 -> 0.195。
    注意别写成 ``2*sqrt(ln(1/0.05)/(2n))`` —— 那会在 n=100 处给出 0.245，与
    Ratchet 自报的 eps≈0.20 对不上。
    """
    return math.sqrt(math.log(2 / delta) / (2 * n))


def m5_evidence_sufficiency(
    log: InjectionLog,
    numerator: str = "attribution",
    delta: float = HOEFFDING_DELTA,
) -> dict[str, Any]:
    """[M5] 证据到底够不够下判决 —— 贡献率 + Hoeffding 区间是否跨 0。

    定义
    ----
    1. 贡献率 ``ĉ = (正 - 负) / 注入次数``
    2. 置信半径 ``eps = sqrt(ln(2/delta) / (2n))``，n 越小 eps 越大
    3. 看区间是否跨 0：
         ĉ - eps > 0  -> proven-good（可以放心保留/提升）
         ĉ + eps < 0  -> proven-bad （可以放心删）
         区间跨 0     -> 证据不足，不该动它

    ``numerator`` 选择分子语义，两者都会算，用于对照：
      * ``"attribution"``（默认，本项目变体）：useful - harmful，即 Judge 的归因
      * ``"outcome"``（贴近原文）：success - failure，即 in-play 时 subtask 的成败

    方法出处
    --------
      Ratchet: A Minimal Hygiene Recipe for Self-Evolving LLM Agents,
      arXiv:2605.22148（早期 workshop 版为 arXiv:2605.19576）
      §5.1 + Prop.1。原文式子：``ĉ(s) = (successes(s) - failures(s)) / trials(s)``
      （arXiv:2605.19576 Eq.(2)），退休条件 ``n(s) >= N_min 且 ĉ(s) <= -tau``，
      Default ``N_min=100, tau=0.10, delta=1e-3 -> eps≈0.20``。
      Prop.1 给非发散界：期望 pass@1 不会低于 no-skill floor 超过 ``tau+eps+C*delta``。
      消融 A4 把 N_min 降到 20（eps≈0.44）、tau 收到 0.0，结果 -0.019，**比完全
      不治理更差** —— 这是「在证据不足时下判决反而有害」的直接证据。

    与原论文的三处偏离（复原时必读，按严重程度排序）
    ------------------------------------------------
    1. **分子不是同一个量**。原文的 successes/failures 是任务成败；我们默认代入的
       useful/harmful 是 Judge 的归因。归因里绝大多数判决是 neutral，会把 ĉ 系统性
       压向 0，于是几乎没有条目能越过 eps。实测（某 803 任务数据集）：
         attribution 口径 -> proven-good 6 条 (0.4%)
         outcome     口径 -> proven-good 295 条 (19.4%)
       同一批数据、同一个公式，差 50 倍。报告里引用「只有 N 条过线」时必须写明用的
       是哪个分子。
    2. **缺 no-skill baseline**。原文的总体量是 ``c(s) := E[p(x|s) - p0(x)]``，是
       相对「不注入」的**差值**；我们两个口径都是绝对值，没有对照组。这是更根本的
       缺口：success_count 在 subtask 成功率本就接近 100% 的子集（如 db_bench）上
       没有区分度，一条废记忆和一条关键记忆的 ĉ 一样高。要拿到无偏的 per-asset
       效用，需要反事实 —— SkillBrew (arXiv:2605.29440 §3.2) 的 leave-one-out
       重放，或至少 Ratchet 的 router-none 对照。当前日志里没有这个东西。
    3. **本模块不执行退休**，只报告分桶。Ratchet 的 ``N_min``/``tau`` 在这里仅作
       对照打印（``ratchet_rule_preview``），真正的退休逻辑在 Manager 的 11.3。

    已知风险
    --------
    同 M3：贡献信号来自本系统的 Judge。arXiv:2607.07436 证明 false-pass 偏差超过
    ``rho < (1-tau)/2`` 会让基于贡献的退休静默失效，加数据也救不回来。
    """
    pos, neg = (
        (log.useful_count, log.harm_count) if numerator == "attribution"
        else (log.succ_count, log.fail_count)
    )
    buckets = Counter()
    chat_values = []
    thin = 0
    for mid, n in log.inject_count.items():
        chat = (pos[mid] - neg[mid]) / n
        eps = _hoeffding_eps(n, delta)
        chat_values.append(chat)
        if n < 30:
            thin += 1
        if chat - eps > 0:
            buckets["proven_good"] += 1
        elif chat + eps < 0:
            buckets["proven_bad"] += 1
        else:
            buckets["insufficient_evidence"] += 1
    total = log.n_memories
    eligible = sum(1 for n in log.inject_count.values() if n >= RATCHET_N_MIN)
    would_retire = sum(
        1 for mid, n in log.inject_count.items()
        if n >= RATCHET_N_MIN and (pos[mid] - neg[mid]) / n <= -RATCHET_TAU
    )
    return {
        "metric": "M5 evidence_sufficiency",
        "numerator": numerator,
        "delta": delta,
        "n_memories": total,
        "mean_chat": (sum(chat_values) / total) if total else None,
        "proven_good": buckets["proven_good"],
        "proven_bad": buckets["proven_bad"],
        "insufficient_evidence": buckets["insufficient_evidence"],
        "proven_good_pct": (buckets["proven_good"] / total) if total else None,
        "thin_evidence_lt30_pct": (thin / total) if total else None,
        "eps_at_n": {n: round(_hoeffding_eps(n, delta), 3) for n in (20, 30, 100)},
        "ratchet_rule_preview": {
            "N_min": RATCHET_N_MIN,
            "tau": RATCHET_TAU,
            "eligible": eligible,
            "would_retire": would_retire,
        },
        "citation": "arXiv:2605.22148 §5.1/Prop.1 (workshop ver. arXiv:2605.19576 Eq.2)",
        "deviation": "numerator=attribution is OUR variant (paper uses task success/failure); "
                     "neither has the paper's no-skill baseline p0 -> not an unbiased c(s)",
        "risk": "Judge-derived signal; see arXiv:2607.07436",
    }

def diagnose(
    traj_dir: str,
    label: str,
    prefix: Optional[str] = None,
    tasks_per_segment: int = 80,
) -> dict[str, Any]:
    """跑全部五个指标，返回一个可 json.dump 的 dict。"""
    log = InjectionLog.load(traj_dir, prefix=prefix)
    return {
        "label": label,
        "traj_dir": traj_dir,
        "prefix": prefix,
        "n_tasks": log.n_tasks,
        "n_memories": log.n_memories,
        "n_injections": log.n_injections,
        "m1": m1_good_turing(log, tasks_per_segment),
        "m2": m2_new_per_decile(log),
        "m3": m3_cohort_quality(log),
        "m4": m4_dedup_headroom(log),
        "m5_attribution": m5_evidence_sufficiency(log, numerator="attribution"),
        "m5_outcome": m5_evidence_sufficiency(log, numerator="outcome"),
    }


def _fmt_pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def print_report(r: dict[str, Any]) -> None:
    print(f"\n{'=' * 78}")
    print(f"{r['label']}: {r['n_tasks']} tasks / {r['n_memories']} memories "
          f"/ {r['n_injections']} injections")
    print("=" * 78)

    m1 = r["m1"]
    print("\n[M1] Good-Turing novelty  (naive f1/T; Good 1953)")
    print(f"  overall  f1={m1['overall']['f1']} T={m1['overall']['T']} "
          f"GT={m1['overall']['gt']:.4f}" if m1["overall"]["gt"] is not None else "  overall n/a")
    if m1["segments"]:
        print(f"  per-{m1['tasks_per_segment']}-task segments (denominator = injections IN segment):")
        print("    " + "  ".join(f"{s['gt']:.3f}" for s in m1["segments"]))

    m2 = r["m2"]
    print("\n[M2] new per decile  (FIRST INJECTION, not first useful use)")
    print(f"  {' -> '.join(map(str, m2['buckets']))}")

    m3 = r["m3"]
    print("\n[M3] cohort quality  (arXiv:2605.19576 attribution verdicts)")
    print(f"  n_new     {' -> '.join(str(c['n_new']) for c in m3['cohorts'])}")
    print(f"  ever_useful {' -> '.join(_fmt_pct(c['ever_useful']) for c in m3['cohorts'])}")
    reuse = " -> ".join(f"{c['avg_reuse']:.1f}" for c in m3["cohorts"])
    print(f"  avg_reuse {reuse}")
    print(f"  library ever-useful {_fmt_pct(m3['library_ever_useful'])}  "
          f"never-decisive {_fmt_pct(m3['library_never_decisive'])}")

    m4 = r["m4"]
    print("\n[M4] dedup headroom  (arXiv:2605.29440 J_div proxy)")
    print(f"  clusters {m4['clusters']}/{m4['n_memories']} -> headroom {_fmt_pct(m4['headroom'])}")
    print(f"  content len median={m4['median_content_len']} mean={m4['mean_content_len']:.0f} "
          f"(LENGTH-CONFOUNDED, see docstring)")

    for key in ("m5_attribution", "m5_outcome"):
        m5 = r[key]
        tag = "OUR VARIANT" if m5["numerator"] == "attribution" else "paper-faithful-ish"
        print(f"\n[M5] evidence sufficiency  numerator={m5['numerator']} ({tag})")
        print(f"  mean_chat={m5['mean_chat']:+.3f}  "
              f"proven-good={m5['proven_good']} ({_fmt_pct(m5['proven_good_pct'])})  "
              f"proven-bad={m5['proven_bad']}  "
              f"insufficient={m5['insufficient_evidence']}")
        print(f"  thin evidence n<30: {_fmt_pct(m5['thin_evidence_lt30_pct'])}   "
              f"eps: {m5['eps_at_n']}")
        pv = m5["ratchet_rule_preview"]
        print(f"  Ratchet rule (n>={pv['N_min']} & chat<=-{pv['tau']}): "
              f"{pv['would_retire']} would retire of {pv['eligible']} eligible")

_HERE = os.path.dirname(os.path.abspath(__file__))
# ouroboros/eval/ -> ouroboros/ -> <framework root>
_FRAMEWORK_ROOT = os.path.normpath(os.path.join(_HERE, "..", ".."))


def _default_traj_dir(dataset: str) -> str:
    """results/<dataset>/trajectories, or the results_subdir location
    (results/<results_subdir>/<model tag>/trajectories) when the dataset
    declares one in datasets.yaml."""
    try:
        from ouroboros.core.config import configure_dataset_settings, get_results_dir
        settings, _ = configure_dataset_settings(dataset)
        if settings.datasets[dataset].results_subdir:
            return str(get_results_dir(dataset, settings) / "trajectories")
    except ValueError:  # unregistered name: keep the plain layout
        pass
    return os.path.join(_FRAMEWORK_ROOT, "results", dataset, "trajectories")


def _discover_prefixes(traj_dir: str) -> list[str]:
    """从 item_id 的 ``<subset>:<n>`` 命名里推子集前缀（lifelong 用这种）。"""
    seen = set()
    for path in glob.glob(os.path.join(traj_dir, "*.json")):
        name = os.path.basename(path)
        if ":" in name:
            seen.add(name.split(":", 1)[0])
    return sorted(seen)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Evolution diagnostics over persisted trajectories (read-only)."
    )
    ap.add_argument("--dataset", default="lifelong",
                    help="results/<dataset>/trajectories (default: lifelong)")
    ap.add_argument("--traj", default=None,
                    help="explicit trajectory dir, overrides --dataset")
    ap.add_argument("--split-by-prefix", action="store_true",
                    help="also report per item_id subset (e.g. db_bench / os_interaction); "
                         "mixed subsets confound M2/M3 time trends")
    ap.add_argument("--segment", type=int, default=80,
                    help="tasks per M1 segment (default: 80)")
    ap.add_argument("--json", default=None, help="write full results to this JSON path")
    args = ap.parse_args(argv)

    traj_dir = args.traj or _default_traj_dir(args.dataset)
    if not os.path.isdir(traj_dir):
        ap.error(f"no such trajectory dir: {traj_dir}")

    label = args.dataset if not args.traj else os.path.basename(traj_dir.rstrip("/"))
    reports = [diagnose(traj_dir, label, tasks_per_segment=args.segment)]
    if args.split_by_prefix:
        for prefix in _discover_prefixes(traj_dir):
            reports.append(
                diagnose(traj_dir, f"{label}:{prefix}", prefix=prefix,
                         tasks_per_segment=args.segment)
            )

    for r in reports:
        if r["n_tasks"]:
            print_report(r)

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(reports, fh, indent=2, ensure_ascii=False)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

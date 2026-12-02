"""分桶退役的测试。重点钉住两类不可逆错误和 Good-Turing 影响的上报。"""
from __future__ import annotations


from ouroboros.evolution.asset_buckets import (
    CLEANABLE,
    D_ACCESS_MIN,
    bucket_of,
    classify,
    select_for_retirement,
)


class M:
    """最小 Memory 替身，只带分桶用到的字段。

    ``retrieved`` 默认跟随 ``access``：真实数据里注入必然先经过召回，所以
    retrieved >= access 恒成立，让默认值满足这个不变式，测试才不会构造出
    现实中不可能的组合。要单独测"只召回不注入"就显式传 retrieved。
    """

    def __init__(self, id, core=0, harm=0, access=0, prov="evolved",
                 created_at="2026-01-01T00:00:00", retrieved=None):
        self.id = id
        self.useful_count = core
        self.harmful_count = harm
        self.access_count = access
        self.retrieved_count = access if retrieved is None else retrieved
        self.provenance = prov
        self.created_at = created_at


# ---- 桶定义 ----

def test_base_never_cleanable():
    assert bucket_of(M("x", prov="base")) == "BASE"
    # 即使它零检索零贡献，也仍是 BASE
    assert bucket_of(M("x", core=0, harm=0, access=0, prov="base")) == "BASE"
    assert "BASE" not in CLEANABLE
    assert "A" not in CLEANABLE


def test_bucket_boundaries():
    assert bucket_of(M("a", core=1)) == "A"              # 有 core -> 保留
    assert bucket_of(M("a", core=1, harm=99)) == "A"     # core 优先于 harm
    assert bucket_of(M("b", core=0, harm=1)) == "B"
    assert bucket_of(M("c", core=0, harm=0, access=0)) == "C"
    assert bucket_of(M("g", core=0, harm=0, access=1)) == "G"
    assert bucket_of(M("g", core=0, harm=0, access=D_ACCESS_MIN - 1)) == "G"
    # D 需要"召回够多"**且**"几乎没被注入"两个条件。access==retrieved 的资产是
    # 每次召回都被 curator 选中，属于在用，归 G。
    assert bucket_of(M("d", core=0, harm=0, access=0,
                       retrieved=D_ACCESS_MIN)) == "D"
    assert bucket_of(M("used", core=0, harm=0, access=D_ACCESS_MIN)) == "G"


def test_c_and_d_read_retrieved_not_access():
    """C/D 判据是召回次数，不是注入次数。

    实测缺口：每子任务召回约 28 条候选、只注入约 3.7 条，所以约 87% 被召回的
    记忆 access_count 恒为 0。若按 access 分桶，"反复被召回却从不被选中"这类
    **有成本**的活跃噪声会被误判成 C（从未召回的休眠资产），而它恰恰是最该删的。
    """
    # 召回很多次、一次都没被注入 -> D（白占位），不是 C
    noisy = M("noisy", access=0, retrieved=D_ACCESS_MIN)
    assert bucket_of(noisy) == "D"
    # 真正从未被召回过 -> C
    assert bucket_of(M("dormant", access=0, retrieved=0)) == "C"
    # 召回过但还不够多 -> G（灰色，保留）
    assert bucket_of(M("grey", access=0, retrieved=1)) == "G"


# ---- D 的注入率条件：区分"被否掉"和"在用但没记功" ----

def test_d_spares_memories_the_curator_keeps_choosing():
    """回归护栏：高召回 + 高注入 != 死重。

    ``retrieved_count`` 在候选边界递增（Manager.deliver，curation 之前），所以它
    高有两种相反的成因：curator 每次都否掉它（噪声），或 curator 每次都选中它而
    Judge 只是没记功（``useful_count`` 仅在显式贡献裁定时才动）。只按 retrieved
    判会把后者也删掉 —— 那是正在被 manager 推送的资产。
    """
    # 召回 100 次、注入 80 次：manager 一直在用它，只是没被记功 -> 保留
    in_use = M("in_use", access=80, retrieved=100)
    assert bucket_of(in_use) == "G"
    picked, _ = select_for_retirement([in_use], buckets=("B", "C", "D"))
    assert picked == [], "正在被注入的资产不得被 D 桶清理"

    # 召回 100 次、注入 1 次（1% <= 5%）：几乎每次都被否掉 -> D
    ignored = M("ignored", access=1, retrieved=100)
    assert bucket_of(ignored) == "D"


def test_d_inject_ratio_boundary():
    """注入率恰好在门槛上算 D，超过一点就不算。"""
    # 5% 正好等于上限 -> 仍是 D
    assert bucket_of(M("edge", access=5, retrieved=100)) == "D"
    # 6% 超过上限 -> G
    assert bucket_of(M("over", access=6, retrieved=100)) == "G"


def test_d_inject_ratio_is_configurable():
    """放宽/收紧门槛都要真的生效，否则配置项形同虚设。"""
    m = M("m", access=20, retrieved=100)          # 注入率 20%
    assert bucket_of(m) == "G"                    # 默认 5% -> 保留
    assert bucket_of(m, d_inject_ratio_max=0.25) == "D"   # 放宽到 25% -> 可删
    assert bucket_of(m, d_inject_ratio_max=0.0) == "G"    # 收紧到 0 -> 保留


def test_report_records_the_inject_ratio_used():
    """报告要能复现当次判据，否则事后无法解释为什么删了这些。"""
    _, rep = select_for_retirement([M("x", access=0, retrieved=D_ACCESS_MIN)],
                                   buckets=("D",), d_inject_ratio_max=0.1)
    assert rep["d_inject_ratio_max"] == 0.1
    assert rep["d_access_min"] == D_ACCESS_MIN


def test_useful_asset_is_never_treated_as_zero_retrieval_noise():
    """回归护栏：useful>0 且 access==0 的资产不得落进 C 桶。

    useful_count 走 record_contribution，access_count 走 record_access，而后者会被
    record_outcome=False 关掉，所以一条"被判定过有用"的记忆 access_count 可能仍是
    0。若 C 桶只按 access==0 判定，就会把它当零检索噪声删掉。

    core>0 优先于任何检索计数，所以它必须是 A。
    """
    proven = M("proven", core=3, access=0, retrieved=0)
    assert bucket_of(proven) == "A"
    picked, _ = select_for_retirement([proven], buckets=("B", "C", "D", "G"))
    assert picked == []


def test_legacy_core_count_field():
    """历史 payload 用 core_count，新的用 useful_count，两个都要认。"""
    m = M("x")
    m.useful_count = 0
    m.core_count = 3
    assert bucket_of(m) == "A", "core_count>0 也该归 A，否则会误删有贡献的资产"


# ---- 安全断言：两类不可逆错误 ----

def test_never_selects_base():
    mems = [M("base1", prov="base"), M("c1", access=0)]
    picked, rep = select_for_retirement(mems, buckets=("B", "C", "D"))
    assert [m.id for m in picked] == ["c1"]
    assert rep["buckets"]["BASE"] == 1


def test_never_selects_core_positive():
    mems = [M("a1", core=5, access=0), M("c1", access=0)]
    picked, _ = select_for_retirement(mems, buckets=("B", "C", "D"))
    assert [m.id for m in picked] == ["c1"]


def test_rejects_request_for_protected_buckets():
    """显式点名 A / BASE 也不给删。"""
    mems = [M("a1", core=1), M("base1", prov="base"), M("c1", access=0)]
    picked, rep = select_for_retirement(mems, buckets=("A", "BASE", "C"))
    assert [m.id for m in picked] == ["c1"]
    assert set(rep["rejected_buckets"]) == {"A", "BASE"}


# ---- 保护新资产 ----

def test_protect_recent_shields_fresh_writes():
    """新写入的资产 access==0 是『太新』不是『没用』，不能立刻删掉。"""
    mems = [
        M("old", access=0, created_at="2026-01-01T00:00:00"),
        M("new", access=0, created_at="2026-06-01T00:00:00"),
    ]
    picked, rep = select_for_retirement(mems, buckets=("C",), protect_recent_n=1)
    assert [m.id for m in picked] == ["old"]
    assert rep["protected_recent"] == 1


# ---- 上限 ----

def test_cap_and_priority_order():
    """超上限时先删信息量最低的：B > C > D > G，同桶内 access 少的先删。"""
    mems = [
        M("g1", access=2),                             # G
        M("d1", access=0, retrieved=D_ACCESS_MIN),     # D（召回够多且零注入）
        M("c1", access=0),                             # C
        M("b1", harm=2),                               # B
    ]
    picked, rep = select_for_retirement(
        mems, buckets=("B", "C", "D", "G"), max_actions=2
    )
    assert [m.id for m in picked] == ["b1", "c1"]
    assert rep["truncated_by_cap"] == 2


# ---- Good-Turing 影响必须上报 ----

def test_reports_good_turing_impact():
    """删掉 access==1 的资产会直接砍 Good-Turing 的 f1，必须报出来。

    实测背景：某个池那次手动清理删了 603 条，其中 464 条 access==0、
    60 条 access==1 —— 后者正是 f1。不报的话，事后会把『清理造成的 level
    下降』误读成『演化带来的覆盖改善』。
    """
    mems = [M(f"c{i}", access=0) for i in range(5)]        # 不计入 f1
    mems += [M(f"s{i}", access=1) for i in range(3)]       # 正是 f1
    # D 桶那条也必须 access==0（新判据要求注入率极低），所以零注入的共 6 条。
    mems += [M("d1", access=0, retrieved=D_ACCESS_MIN)]
    picked, rep = select_for_retirement(mems, buckets=("C", "D", "G"))
    assert len(picked) == 9
    assert rep["gt_impact"]["access_zero_removed"] == 6
    assert rep["gt_impact"]["f1_removed"] == 3
    assert "M0" in rep["gt_impact"]["note"]


def test_classify_counts_all_buckets():
    mems = [M("a", core=1), M("b", harm=1), M("c", access=0, retrieved=0),
            M("d", access=0, retrieved=D_ACCESS_MIN), M("g", access=1),
            M("base", prov="base")]
    g = classify(mems)
    assert {k: len(v) for k, v in g.items()} == {
        "A": 1, "B": 1, "C": 1, "D": 1, "G": 1, "BASE": 1}


def test_empty_input_is_safe():
    picked, rep = select_for_retirement([], buckets=("B", "C", "D"))
    assert picked == []
    assert rep["n_evolved"] == 0
    assert rep["selected"] == 0

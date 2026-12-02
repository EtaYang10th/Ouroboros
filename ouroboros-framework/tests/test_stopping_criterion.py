"""stopping_criterion 的行为锁定测试。

重点锁三件容易回归的事：
  1. 重试留档必须被排除（否则注入次数重复计，f1 偏小）
  2. S2 必须拟合累计序列而不是分段序列（分段是平稳的，拟合必然失败）
  3. 边际用闭式 r=2 而不是差分
"""
from __future__ import annotations

import json
import math

import pytest

from ouroboros.eval.stopping_criterion import (
    MergeLog,
    _effective_horizon,
    _f_counts,
    _ols,
    analyze,
    load_logs,
    s1_level_and_margin,
    s2_dual_slope,
    traj_files,
)


def _write_task(d, name: str, mem_ids: list[str], *, harmful: list[str] = ()) -> None:
    doc = {
        "item_id": name,
        "subtask_records": [{
            "subtask_outcome": "success",
            "injected_memories": [{"id": m, "content": f"content of {m}"} for m in mem_ids],
            "asset_verdicts": [
                {"kind": "memory", "ref": m, "contribution": "harmful"} for m in harmful
            ],
        }],
    }
    (d / name).write_text(json.dumps(doc))


def test_attempt_files_excluded_by_default(tmp_path):
    _write_task(tmp_path, "a.json", ["m1"])
    _write_task(tmp_path, "a.attempt1.json", ["m1"])
    _write_task(tmp_path, "b.json", ["m2"])

    assert len(traj_files(str(tmp_path))) == 2
    assert len(traj_files(str(tmp_path), include_attempts=True)) == 3

    log, _ = load_logs(str(tmp_path))
    assert log.n_tasks == 2
    # m1 只应被数一次；带上重试档会变成 2，从而把它从 singleton 挤走
    assert log.inject_count["m1"] == 1

    log_all, _ = load_logs(str(tmp_path), include_attempts=True)
    assert log_all.inject_count["m1"] == 2


def test_logs_stay_aligned(tmp_path):
    """两个 log 必须消费同一批文件、同一顺序，否则分段对不上。"""
    for i in range(5):
        _write_task(tmp_path, f"t{i}.json", [f"m{i}"])
    ilog, mlog = load_logs(str(tmp_path))
    assert ilog.n_tasks == mlog.n_tasks == 5


def test_f_counts_ignores_zero():
    assert _f_counts([1, 1, 2, 3, 3, 0]) == {1: 2, 2: 1, 3: 2}


def test_margin_is_closed_form_not_difference(tmp_path):
    """边际 = 2*f2/(T*(T-1))，直接由 f2 决定，不涉及任何差分。"""
    # 4 个任务，构造出确定的 f1/f2：m1 出现 1 次，m2 出现 2 次
    _write_task(tmp_path, "t0.json", ["m1", "m2"])
    _write_task(tmp_path, "t1.json", ["m2"])
    log, _ = load_logs(str(tmp_path))
    s1 = s1_level_and_margin(log, tasks_per_segment=2)
    seg = s1["cumulative"][0]
    T, f1, f2 = seg["T"], seg["f1"], seg["f2"]
    assert (f1, f2) == (1, 1)
    assert seg["level"] == pytest.approx(f1 / T)
    assert seg["margin"] == pytest.approx(2 * f2 / (T * (T - 1)))


def test_no_reset_denominator_view(tmp_path):
    """分段重置分母的口径不是 Good-Turing，必须不存在。"""
    for i in range(4):
        _write_task(tmp_path, f"t{i}.json", [f"m{i}", f"m{max(0, i - 1)}"])
    log, _ = load_logs(str(tmp_path))
    s1 = s1_level_and_margin(log, tasks_per_segment=2)
    assert "segments" not in s1, "reset-denominator view must stay deleted"
    assert s1["cumulative"]


def test_partial_trailing_segment_dropped(tmp_path):
    """末尾残段任务数不足，不构成完整前缀窗口，必须剔除。"""
    for i in range(5):
        _write_task(tmp_path, f"t{i}.json", [f"m{i}", f"m{max(0, i - 1)}"])
    log, _ = load_logs(str(tmp_path))
    s1 = s1_level_and_margin(log, tasks_per_segment=2)
    # 5 个任务 / 每段 2 -> 前缀窗口只到 n=2 和 n=4，第 5 个任务不成段
    assert [c["n_tasks"] for c in s1["cumulative"]] == [2, 4]


def test_s2_fits_cumulative_series(tmp_path):
    """S2 必须用 cumulative；用 segments 会因平稳序列而拟合失败。"""
    # 每个任务带一条新资产 + 复用上一任务的资产，保证 f1 和 f2 都非零
    # （margin 靠 f2，全 singleton 的构造会让 margin==0 而被过滤掉）
    for i in range(8):
        _write_task(tmp_path, f"t{i}.json", [f"m{i}", f"m{max(0, i - 1)}", "shared"])
    log, _ = load_logs(str(tmp_path))
    s1 = s1_level_and_margin(log, tasks_per_segment=2)
    assert s1["cumulative"], "cumulative series must be populated"
    # 累计口径下任务数单调增
    ns = [c["n_tasks"] for c in s1["cumulative"]]
    assert ns == sorted(ns) and len(set(ns)) == len(ns)
    s2 = s2_dual_slope(s1)
    usable = [c for c in s1["cumulative"] if c["level"] > 0 and c["margin"] > 0]
    assert s2["n_points"] == len(usable)
    assert s2["gap_expected"] == 1.0


def test_merge_log_counts_lost_distinctions(tmp_path):
    """被合并抹掉的独有词要真的被数出来，这是 R_lost 的唯一直接观测口。"""
    doc = {
        "item_id": "x",
        "subtask_records": [],
        "governance_events": [{
            "kind": "pairwise_merge",
            "pairs_reviewed": 1,
            "merged": 1,
            "merged_events": [{
                "from": [
                    {"id": "a", "content": "alpha beta gamma shared"},
                    {"id": "b", "content": "delta epsilon shared"},
                ],
                # 合并后保留 alpha，丢掉 beta/gamma/delta/epsilon
                "content": "alpha shared",
            }],
        }],
    }
    (tmp_path / "x.json").write_text(json.dumps(doc))
    mlog = MergeLog.load(str(tmp_path))
    assert mlog.per_task_merged == [1]
    # 独有词 = {alpha,beta,gamma,delta,epsilon}（shared 是交集，不算区分）
    assert mlog.per_task_from_words[0] == 5
    # 抹掉的 = 独有词里没进合并结果的 4 个
    assert mlog.per_task_lost_words[0] == 4


def test_effective_horizon_caps_at_inverse_rho():
    assert _effective_horizon(10_000, 0.01) == pytest.approx(100.0, abs=1.0)
    assert _effective_horizon(50, 0.0) == 50.0
    # 单调递增且不超过 1/rho
    assert _effective_horizon(10, 0.1) < _effective_horizon(100, 0.1) <= 10.0


def test_ols_recovers_known_slope():
    xs = [0.0, 1.0, 2.0, 3.0]
    a, b, r2 = _ols(xs, [1.0 + 2.0 * x for x in xs])
    assert (a, b) == pytest.approx((1.0, 2.0))
    assert r2 == pytest.approx(1.0)
    assert all(math.isnan(v) for v in _ols([1.0], [1.0]))


def test_analyze_end_to_end(tmp_path):
    for i in range(6):
        _write_task(tmp_path, f"t{i}.json", [f"m{i}", "hot"], harmful=["hot"] if i % 2 else [])
    r = analyze(str(tmp_path), "unit", tasks_per_segment=2)
    for key in ("s1", "s2", "s3", "s4", "s5", "rho_estimate", "lambda_sweep"):
        assert key in r
    assert r["n_tasks"] == 6
    assert r["include_attempts"] is False
    # 判据必须给出方向性结论，且盈亏平衡价可读
    for row in r["s5"]["segments"]:
        assert row["decision"] in ("continue", "stop")
        assert row["lambda_breakeven"] is not None


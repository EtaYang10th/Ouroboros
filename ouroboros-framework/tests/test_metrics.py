"""Tests for the MetricsTracker (eval/metrics.py).

Pure, dependency-free accounting of success rate / token / invocation metrics.
"""

from ouroboros.eval.metrics import MetricsTracker


def test_compute_empty():
    tracker = MetricsTracker()
    metrics = tracker.compute()
    assert metrics.total_tasks == 0
    assert metrics.success_rate == 0.0


def test_compute_with_results():
    tracker = MetricsTracker()
    tracker.record({"success": True, "tokens": 100, "retrieval_invocations": 1, "tool_invocations": 2, "tools_created": 0})
    tracker.record({"success": False, "tokens": 200, "retrieval_invocations": 0, "tool_invocations": 1, "tools_created": 0})
    tracker.record({"success": True, "tokens": 150, "retrieval_invocations": 1, "tool_invocations": 3, "tools_created": 0})

    metrics = tracker.compute()
    assert metrics.total_tasks == 3
    assert metrics.successful_tasks == 2
    assert abs(metrics.success_rate - 2 / 3) < 0.01
    assert metrics.total_tokens == 450
    assert abs(metrics.avg_tokens_per_task - 150) < 0.01
    assert metrics.retrieval_invocation_count == 2


def test_export_csv(tmp_path):
    tracker = MetricsTracker()
    tracker.record({"success": True, "tokens": 100})
    tracker.record({"success": False, "tokens": 200})

    csv_path = tmp_path / "test_results.csv"
    tracker.export_csv(csv_path)

    assert csv_path.exists()
    content = csv_path.read_text()
    assert "success" in content
    assert "tokens" in content


def test_summary():
    tracker = MetricsTracker()
    tracker.record({"success": True, "tokens": 100, "retrieval_invocations": 1, "tool_invocations": 1, "tools_created": 0})

    summary = tracker.summary()
    assert "SR:" in summary
    assert "100.0%" in summary

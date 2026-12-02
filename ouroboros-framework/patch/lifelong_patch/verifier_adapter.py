"""Use the offline LifelongAgentBench scorer as the episode's objective anchor."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from ouroboros.core.config import get_settings
from ouroboros.core.verifier import VerifierScore, VerifierStatus

from . import calc_metrics_lab as scorer


class LifelongVerifier:
    verifier_id = "lifelong-agent-bench"
    SQL_TIMEOUT_SEC = 30.0

    def __init__(self) -> None:
        self._rows_lock = threading.Lock()
        self._backend_lock = threading.Lock()
        self._rows: dict[Path, tuple[tuple[int, int], dict]] = {}
        self._sandbox = None
        self._rootfs: dict[str, Any] = {}

    def _row(self, context: dict, subset: str, item_id: str) -> dict | None:
        source = Path(context["lifelong_data_root"]).resolve() / subset / scorer._PARQUET_NAME
        stat = source.stat()
        fingerprint = (stat.st_mtime_ns, stat.st_size)
        with self._rows_lock:
            cached = self._rows.get(source)
            if cached is None or cached[0] != fingerprint:
                rows = scorer.load_gt((subset,), data_root=source.parent.parent)
                self._rows[source] = (fingerprint, rows)
            entry = self._rows[source][1].get(item_id)
        return entry["row"] if entry is not None else None

    def _backend(self, kind: str):
        # Provision each shared image once; actual replays use separate workspaces.
        with self._backend_lock:
            if self._sandbox is None:
                self._sandbox = scorer._load_sandbox()
            sandbox = self._sandbox
            if not sandbox.sandbox_available():
                return None, None
            if kind not in self._rootfs:
                if kind == "os":
                    rootfs = sandbox.ensure_os_rootfs() or sandbox.ensure_rootfs("ubuntu:24.04")
                else:
                    rootfs = scorer.ensure_maria_rootfs(sandbox)
                if rootfs is not None:
                    self._rootfs[kind] = rootfs
            return sandbox, self._rootfs.get(kind)

    @staticmethod
    def _invalid_gt(subset: str, row: dict) -> str:
        """Missing keys must never become an empty correct answer or eval script."""
        if subset == "knowledge_graph":
            answers = scorer._parse_struct(row.get("answer_list"))
            if not isinstance(answers, list) or any(not isinstance(a, str) for a in answers):
                return "missing-or-invalid-answer-list"
        elif subset == "db_bench":
            answer = scorer._parse_struct(row.get("answer_info"))
            if not isinstance(answer, dict):
                return "missing-answer-info"
            if answer.get("md5") is not None:
                if not isinstance(answer["md5"], str) or not answer["md5"].strip():
                    return "invalid-md5-ground-truth"
            elif not isinstance(answer.get("direct"), list) or any(
                not isinstance(values, (list, tuple)) for values in answer["direct"]
            ):
                return "missing-or-invalid-direct-ground-truth"
            table = scorer._parse_struct(row.get("table_info"))
            if not isinstance(table, dict) or not table.get("name"):
                return "missing-table-info"
            columns = table.get("column_info_list")
            if not isinstance(columns, list) or not columns or any(
                not isinstance(column, dict) or not column.get("name") or not column.get("type")
                for column in columns
            ):
                return "invalid-table-columns"
            rows = table.get("row_list")
            if not isinstance(rows, list) or any(
                not isinstance(values, (list, tuple)) or len(values) != len(columns)
                for values in rows
            ):
                return "invalid-table-rows"
        else:
            evaluation = scorer._parse_struct(row.get("evaluation_info"))
            command = evaluation.get("evaluation_command_item") if isinstance(evaluation, dict) else None
            script = command.get("script") if isinstance(command, dict) else None
            if not isinstance(script, str) or not script.strip():
                return "missing-evaluation-script"
        return ""

    def score(self, task: Any, final_answer: str | None) -> VerifierScore:
        context = getattr(task, "context", None) or {}
        subset = context.get("subset")
        item_id = str(context.get("item_id") or "")
        if subset not in scorer._SUBSETS or not item_id.startswith(f"{subset}:"):
            return VerifierScore.unjudgeable("invalid-item-identity", self.verifier_id)
        if not context.get("lifelong_data_root"):
            return VerifierScore.unjudgeable("missing-data-source", self.verifier_id)
        try:
            row = self._row(context, subset, item_id)
        except FileNotFoundError:
            return VerifierScore.unjudgeable("source-parquet-missing", self.verifier_id)
        except Exception as exc:
            return VerifierScore.errored(f"source-read-failed:{type(exc).__name__}", self.verifier_id)
        if row is None:
            return VerifierScore.unjudgeable("item-not-in-source", self.verifier_id)
        invalid = self._invalid_gt(subset, row)
        if invalid:
            return VerifierScore.unjudgeable(invalid, self.verifier_id)

        language = {"knowledge_graph": "answer", "db_bench": "sql", "os_interaction": "bash"}[subset]
        if scorer._extract_fence(final_answer, language) is None:
            return VerifierScore(
                status=VerifierStatus.SCORED, score=0.0, verifier_id=self.verifier_id,
                detail=f"subset={subset} executable=False no-{language}-fence",
            )

        try:
            if subset == "knowledge_graph":
                correct, f1, executable = scorer.score_kg(row, final_answer)
                note = f"f1={f1:.4f}"
            elif subset == "db_bench":
                answer = scorer._parse_struct(row["answer_info"])
                if answer.get("md5") is not None:
                    sandbox, rootfs = self._backend("maria")
                    correct, executable, note = scorer.score_db_md5(row, final_answer, rootfs, sandbox)
                    if note.startswith("md5="):
                        note = "md5-comparison"
                else:
                    timeout = self.SQL_TIMEOUT_SEC
                    outer_timeout = get_settings().verifier.timeout_sec
                    if outer_timeout is not None and outer_timeout > 0:
                        timeout = min(timeout, outer_timeout * 0.9)
                    correct, executable = scorer.score_db_direct(row, final_answer, timeout_sec=timeout)
                    note = ("direct" if correct is not None else
                            "gt-unordered-limit" if executable else "query-timeout")
            else:
                sandbox, rootfs = self._backend("os")
                correct, executable, note = scorer.score_os(row, final_answer, sandbox, rootfs)
        except Exception as exc:
            return VerifierScore.errored(f"replay-failed:{type(exc).__name__}", self.verifier_id)

        if correct is None:
            if note in {"gt-unordered-limit"} or note.startswith(("eval-needs-process-state", "userns-unfaithful")):
                return VerifierScore.unjudgeable(note.split("(", 1)[0], self.verifier_id)
            return VerifierScore.errored(note, self.verifier_id)
        return VerifierScore(
            status=VerifierStatus.SCORED,
            score=float(correct),
            max_score=1.0,
            verifier_id=self.verifier_id,
            detail=f"subset={subset} executable={bool(executable)} {note}",
        )

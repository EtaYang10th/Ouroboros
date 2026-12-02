"""Deterministic asset-contribution labels, shared by the builder and the evidence audit.

useful (operation-matched): one sentence of an injected memory names an operation
the subtask actually called, with an instruction verb and no negation. AppWorld
documentation, supervisor and login calls are not counted because nearly every
subtask makes them.

neutral (out of scope): a memory about one AppWorld app, or PAST service operations,
that the subtask neither mentions, calls, nor has available. These memories are added to
the Judge and Manager cases as distractors and are not scored.
"""

from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

from extraction.trace_evidence import scrub

PROMPT_PREFIX = "asset-contribution-v"
POSITIVE_RULE = "memory_instructs_called_operation"
NEUTRAL_RULE = "memory_scope_outside_subtask"
RULES = (POSITIVE_RULE, NEUTRAL_RULE)
VERIFIER_KIND = "deterministic_asset_scope_rule_v1"
REPO_ROOT = Path(__file__).resolve().parents[4]  # project root (code/ouroboros-framework/agent-benchmark/extraction/)
VERB = re.compile(
    r"\b(?:use|call|run|invoke|retrieve|read|search|query|get|list|inspect|fetch|require)\w*\b", re.I
)
NEG = re.compile(r"\b(?:not|never|avoid|unless|except)\b|don't", re.I)
GENERIC = re.compile(
    r"across apps|any app|all apps|supervisor|api_docs|complete_task|past_service_call|"
    r"search_memory|memory search|searching memory|login|access_token|pagination|page_index|page_limit",
    re.I,
)
APPS = ("spotify", "venmo", "gmail", "phone", "simple_note", "splitwise", "todoist", "file_system", "amazon")
APP_WORDS = {"simple_note": ("simple_note", "simplenote", "simple note"), "file_system": ("file_system", "file system")}
SKIP_APPS, SKIP_OPS = {"api_docs", "supervisor"}, {"login", "logout"}
PAST_OPS = (
    "config_get_integration", "config_list_integrations", "config_update_integration",
    "helpdesk_get_ticket", "helpdesk_list_tickets", "helpdesk_update_ticket",
    "kb_get_article", "kb_search", "notes_get", "notes_list", "notes_share", "notes_update",
    "plonk_action", "x_action",
)
PAST_DOMAIN_WORDS = {
    "kb": ("kb", "knowledge base", "article", "sop"),
    "notes": ("note", "meeting"),
    "helpdesk": ("ticket", "helpdesk"),
    "config": ("integration", "config"),
    "plonk": ("plonk",),
    "x": ("tweet", "x engagement", "timeline", "mention", "social"),
}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def sentences(text: str) -> list[str]:
    return [part for part in re.split(r"(?<=[.!?])\s+|\n", text) if part.strip()]


def names(op: str, text: str) -> bool:
    return re.search(r"(?<![A-Za-z0-9_])" + re.escape(op) + r"(?![A-Za-z0-9_])", text) is not None


def apps_named(text: str) -> set[str]:
    low = text.lower()
    return {
        app for app in APPS
        if any(re.search(r"(?<![a-z_])" + re.escape(w) + r"(?![a-z_])", low) for w in APP_WORDS.get(app, (app,)))
    }


def action_text(name: str, args: dict) -> str:
    return f"{name}({json.dumps(args)})"


def calls(record: dict) -> list[dict]:
    """Every recorded tool call with the operations and AppWorld apps it invoked."""
    out = []
    for turn in (record.get("raw_io") or {}).get("turns") or []:
        results = turn.get("tool_results") or []
        for position, call in enumerate(turn.get("tool_calls") or []):
            name, args = call.get("name") or "", call.get("arguments") or {}
            ops, apps = set(), set()
            if name == "run_appworld_code":
                for app, op in re.findall(r"apis\.(\w+)\.(\w+)\s*\(", str(args.get("code", ""))):
                    if app not in SKIP_APPS:
                        apps.add(app)
                        ops |= {op} - SKIP_OPS
            elif name == "past_service_call":
                ops.add(str(args.get("tool_name", "")))
            elif name and name != "search_memory":
                ops.add(name)
                action = re.match(r"\s*(\w+)\s*\(", str(args.get("action", "")))
                ops |= {action[1]} if action else set()
            output = results[position].get("content", "") if position < len(results) else ""
            out.append({"action": action_text(name, args), "ops": ops - {""}, "apps": apps, "output": str(output)})
    return out


def scope(source: str, record: dict, available_ops: list[str]) -> dict:
    recorded = calls(record)
    called_apps = set().union(*(c["apps"] for c in recorded)) if recorded else set()
    return {
        "source": source,
        "ops": sorted(set().union(*(c["ops"] for c in recorded))) if recorded else [],
        "apps": sorted(called_apps | apps_named(record.get("description") or "")),
        "available_ops": sorted(available_ops),
    }


def positive(text: str, record: dict) -> dict | None:
    """The first instructing sentence naming a called operation, with that call and its result."""
    recorded = calls(record)
    for sentence in sentences(text):
        # The instruction verb must be prose: `get_current_date` or a code span is not one.
        prose = re.sub(r"`[^`]*`|[A-Za-z0-9_.]*_[A-Za-z0-9_.]*", " ", sentence)
        if VERB.search(prose) and not NEG.search(sentence):
            named_apps = apps_named(sentence)
            for call in recorded:
                # A shared API name (show_profile) in another app's memory is not this call's guidance.
                if call["apps"] and named_apps and not named_apps & call["apps"]:
                    continue
                if any(names(op, sentence) for op in call["ops"]):
                    return {"sentence": sentence, "action": call["action"], "output": call["output"]}
    return None


def neutral(text: str, frame: dict) -> str | None:
    """The sentence showing a memory concerns only something outside the subtask."""
    if GENERIC.search(text):
        return None
    if frame["source"] == "appworld":
        apps = apps_named(text)
        if len(apps) != 1 or apps & set(frame["apps"]):
            return None
        return next((s for s in sentences(text) if apps_named(s) == apps), None)
    if frame["source"] == "past" and _past_outside(text, frame):
        return next((s for s in sentences(text) if any(names(op, s) for op in PAST_OPS)), None)
    return None


def _past_outside(text: str, frame: dict) -> bool:
    inside = set(frame["ops"]) | set(frame["available_ops"])
    named = {op for op in PAST_OPS if names(op, text)}
    words = [w for op in inside for w in PAST_DOMAIN_WORDS.get(op.split("_", 1)[0], (op.split("_", 1)[0],))]
    return bool(named) and not named & inside and not any(re.search(r"\b" + re.escape(w), text, re.I) for w in words)


def failed(output: str) -> bool:
    """The operation's recorded result is an error, so following the memory did not work."""
    from extraction.source_microtasks import _FAILURE

    return not output.strip() or _FAILURE.search(output.strip()) is not None


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=256)
def _trajectory(ref: str, digest: str) -> dict | None:
    path = (REPO_ROOT / ref).resolve()
    if not path.is_relative_to(REPO_ROOT) or not path.is_file() or _file_sha(path) != digest:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def source_record(oracle: dict) -> tuple[dict, dict, str] | None:
    """The frozen source subtask, its scope and scrub key, re-read from the recorded run."""
    ref = oracle.get("fact", {}).get("verifier_result") or {}
    trajectory = _trajectory(str(ref.get("trajectory_ref")), str(ref.get("trajectory_sha256")))
    if trajectory is None:
        return None
    records = trajectory.get("subtask_records") or []
    record = next((r for r in records if r.get("index") == ref.get("subtask_index")), None)
    if record is None:
        return None
    tools = (trajectory.get("context") or {}).get("past_tools") or []
    available = [t["name"] for t in tools if isinstance(t, dict) and t.get("name")]
    return record, scope(oracle["construction"]["source"], record, available), str(ref.get("item", ""))


def audit(oracle: dict, public_text: str, texts: dict[str, str], *, trace_public: bool) -> list[str]:
    """Re-derive every rule label from the frozen source subtask and the public asset text."""
    items = [i for i in oracle.get("attribution", []) if i.get("mechanism_evidence", {}).get("rule_id") in RULES]
    source = source_record(oracle)
    if source is None:
        return ["rule_source_trajectory_unavailable"] if items else []
    record, frame, item_key = source
    issues = []
    for item in items:
        aid, ev = item["asset_id"], item["mechanism_evidence"]
        span, text = ev.get("asset_span", ""), texts.get(aid)
        anchored = sha(text) == ev.get("asset_sha256") and span in text if text is not None else (
            span in public_text and f"ref={aid} " in public_text)
        if not anchored or not ev.get("asset_sha256", "").startswith(aid.rsplit(":", 1)[-1]):
            issues.append(f"rule_asset_unanchored:{aid}")
        try:
            changed = json.loads(ev.get("scope") or "{}") != frame
        except ValueError:
            changed = True
        if changed:
            issues.append(f"rule_scope_changed:{aid}")
        if ev["rule_id"] == POSITIVE_RULE:
            expected, hit = "useful", positive(span, record)
            holds = bool(hit) and hit["sentence"] == span and scrub(hit["action"], item_key) == ev.get("trace_span")
            holds = holds and not failed(hit["output"])
            # A Judge case shows the action in its trajectory; a Manager case never sees the trace.
            holds = holds and (not trace_public or ev["trace_span"] in public_text)
        else:
            expected = "neutral"
            holds = neutral(text if text is not None else span, frame) == span
        if not holds or item.get("label") != expected or ev.get("observed_value") != expected:
            issues.append(f"rule_label_not_reproduced:{aid}")
    return issues

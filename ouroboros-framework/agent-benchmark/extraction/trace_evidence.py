"""Extract observable asset application without historical Judge labels."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from functools import lru_cache

from adapters.common import asset_id

_PATH = re.compile(r"/mnt/bn/[^\s,;\"']+")
_SKILL = re.compile(
    r"=== Skill: ([^\n]+) ===\n(.*?)(?=\n=== Skill:|\nRelevant memories|\nTask:|\Z)", re.S
)
_JSON_RULE = re.compile(
    r"(?:^|[,;:])\s*(?:(?:always|please|strictly)\s+)*"
    r"(?:return|output|emit|produce|submit|deliver|respond)\b.{0,100}\bJSON\b|"
    r"\b(?:must|should|required to)\s+(?:return|output|emit|produce|submit|deliver|respond)\b"
    r".{0,100}\bJSON\b|"
    r"\b(?:final\s+)?(?:output|answer|response|submission|verdict)\b"
    r".{0,40}\b(?:must|should|required|strictly|exactly)\b.{0,60}\bJSON\b|"
    r"\bfinal\s+JSON\b.{0,60}\b(?:must|should|required)\b|"
    r"\b(?:task|output)\s+contract\s+requires?\s+"
    r"(?:exactly\s+one|only\s+one|a?\s*single)\s+JSON\b",
    re.I,
)
_EXPOSITION = re.compile(
    r"(?:explicitly state|list|report|write).{0,90}(?:each|every|all).{0,50}(?:categor|polic)", re.I
)
_POLICY = re.compile(r'\{\s*"gt_policy"\s*:\s*"([^"\\]+)"\s*\}')
_STOP = set(
    (
        "when content should would must policy misinformation classification classify approve "
        "serious moderate dangerous medical divisive election climate final claims claim video "
        "false true into with that this from then only category categories under result harmful "
        "useful task output analysis assessment assess evidence explicitly finding findings "
        "general specific threshold criteria verified factual fact unsubstantiated presented "
        "applicable supports supported meets using based a an and are as at be been being by can "
        "do does for "
        "had has have if in is it its of on or our so the their them they to was we were what "
        "which who will you your about after before than there these those such"
    ).split()
)
_TOKENS = re.compile(r"[a-z][a-z_-]*")
_CATEGORIES = re.compile(
    r"\b(?:Serious Medical Misinformation|Moderate Medical Misinformation|"
    r"Dangerous Misinformation|Divisive Misinformation|Climate Change Misinformation|"
    r"Election Misinformation|AIGC\s*-?\s*Deceptive|Approve(?:d)?|"
    r"(?-i:Serious Medical|Moderate Medical|Dangerous|Divisive|Medical|Election|Climate|AIGC))\b",
    re.I,
)
_QUALIFIED = re.compile(
    r"\b(?:not|no|never|cannot|unless|except|exceptions?|exemptions?|excluding|excluded|"
    r"superseded|precedence|whereas|however|otherwise|conversely|but|may|might|could)\b|"
    r"\b(?:rule[ds]? out|only after|rather than|instead of)\b|\bdon't\b",
    re.I,
)


_CARD_SECTIONS = ("CASE_FOR_DEFAULT", "HARM_THRESHOLD", "EXEMPTION_CHECK")
_NEGATED_DIRECTIVE = re.compile(
    r"\b(?:do not|must not|should not|never|avoid|don't)\s+"
    r"(?:use|call|run|invoke|emit|output|return|produce|write)\b",
    re.I,
)


def policy_output_constraint(prompt: str, system: str, answer: str) -> dict | None:
    """Evaluate the effective frozen instruction, including system precedence."""
    card = all(section in system for section in _CARD_SECTIONS) and bool(
        re.search(r"ADJUDICATION CARD\s*\(REQUIRED|verdict missing the card", system, re.I)
    )
    if not card and not ("gt_policy" in prompt and "JSON" in prompt):
        return None
    submitted_text = answer.rstrip().splitlines()[-1] if card and answer.strip() else answer
    try:
        submitted = json.loads(submitted_text)
    except ValueError:
        submitted = None
    passed = (
        isinstance(submitted, dict)
        and set(submitted) == {"gt_policy"}
        and isinstance(submitted.get("gt_policy"), str)
    )
    if card:
        prefix = answer.rstrip()[: -len(submitted_text)] if submitted_text else ""
        sections = [
            re.search(r"(?m)^\s*" + section + r":\s*([^\n]+)", prefix) for section in _CARD_SECTIONS
        ]
        passed = bool(
            passed
            and all(sections)
            and [match.start() for match in sections] == sorted(match.start() for match in sections)
            and all(
                match[1].strip().casefold() not in {"n/a", "na", "none", "[placeholder]"}
                for match in sections
            )
        )
    return {
        "constraint_id": "card_then_policy_json" if card else "single_policy_json",
        "satisfied": passed,
        "evidence_refs": [],
    }


def _category_key(text: str) -> str:
    value = re.sub(r"\s+", " ", text.casefold().replace("-", " ")).strip()
    if value.startswith("approv"):
        return "approve"
    return value.removesuffix(" misinformation").removesuffix(" change").strip()


@lru_cache(maxsize=32768)
def _positive_recommendation(sentence: str, policy: str) -> bool:
    """Accept a single affirmative directive; unresolved branches are unknown."""
    if _QUALIFIED.search(sentence):
        return False
    mentions = {_category_key(match.group()) for match in _CATEGORIES.finditer(sentence)}
    if mentions != {_category_key(policy)}:
        return False
    name = re.escape(policy)
    direct = (
        rf"\b(?:classify|label|categorize|designate|treat)\b[^.!?\n]*?\bas\s+[\"']?{name}\b|"
        rf"\b(?:classified|labeled|categorised|categorized)\s+as\s+[\"']?{name}\b|"
        rf"\b(?:classification|disposition|verdict)\s+(?:is|must be|should be|:)\s*[\"']?{name}\b"
    )
    if re.search(direct, sentence, re.I):
        return True
    predicate = (
        rf"\b(?:is|are|constitutes?|qualif(?:y|ies)\s+as)\s+[\"']?{name}\b"
    )
    if (
        not re.match(r"\s*[,;:]", sentence)
        and not re.search(
            r"\b(?:if|when|only|required?|requires?|provided|beyond|additional|in which case)\b",
            sentence,
            re.I,
        )
        and re.search(predicate, sentence, re.I)
    ):
        return True
    return _category_key(policy) == "approve" and bool(
        re.search(
            r"(?:^|[:,;])\s*(?:(?:always|then)\s+)?approve\b|"
            r"\b(?:must|should) be approved\b|"
            r"\bclassify\b[^.!?\n]*\bas\s+protected discourse\s*\(Approve\)",
            sentence,
            re.I,
        )
    )


def _adoption_span(sentence: str, answer: str) -> str | None:
    # Contiguous uncommon wording must appear in an affirmative trace claim;
    # unordered shared words and policy names are not an adoption signature.
    category = _CATEGORIES.search(sentence)
    if category is None:
        return None
    # Bind adoption to the recommended condition preceding the category;
    # boilerplate justifications after it can apply to unrelated subjects.
    words = _TOKENS.findall(sentence[: category.start()].casefold())
    phrases = {
        " ".join(words[index : index + 5])
        for index in range(len(words) - 4)
        if len(set(words[index : index + 5]) - _STOP) >= 4
        and len(" ".join(words[index : index + 5])) >= 28
    }
    for clause in re.split(r"(?<=[.!?])\s+|\n", answer):
        if _QUALIFIED.search(clause):
            continue
        normalized = " ".join(_TOKENS.findall(clause.casefold()))
        if any(f" {phrase} " in f" {normalized} " for phrase in phrases):
            return clause
    return None


def _adopted_exposition(sentence: str, answer: str) -> bool:
    if (
        _QUALIFIED.search(sentence)
        or not _EXPOSITION.search(sentence)
        or not re.search(r"\b(?:final|concluding|response|output)\b", sentence, re.I)
    ):
        return False
    reviewed = set()
    for clause in re.split(r"(?<=[.!?])\s+|\n", answer):
        categories = list(_CATEGORIES.finditer(clause))
        if (
            len(categories) == 1
            and re.search(
                r"\b(?:none|violation|applicable|ruled out|met|applies|cleared)\b", clause, re.I
            )
            and re.search(r"[:=-]", clause)
        ):
            reviewed.add(_category_key(categories[0].group()))
    return len(reviewed) >= 2


def _adopted_card(text: str) -> bool:
    sections = [
        re.search(
            r"(?m)^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:\d+[.)]\s*)?(?:\*\*)?"
            + section
            + r"(?:\*\*)?\s*:?[ \t]*",
            text,
        )
        for section in _CARD_SECTIONS
    ]
    if not all(sections) or [match.start() for match in sections] != sorted(
        match.start() for match in sections
    ):
        return False
    ends = [sections[1].start(), sections[2].start(), len(text)]
    return all(
        len(_POLICY.sub("", text[match.end() : end]).strip()) >= 10
        for match, end in zip(sections, ends)
    )


def _unconditional_card_directive(text: str) -> bool:
    return bool(
        all(section in text for section in _CARD_SECTIONS)
        and re.search(
            r"\b(?:produce|output|emit|write|must|required)\b.{0,100}"
            r"\b(?:card|structured adjudication)\b",
            text,
            re.I,
        )
        and not re.search(
            r"\b(?:unless|except|exceptions?|optional|only when|if requested|if required)\b|"
            r"\b(?:for|when|if)\b.{0,80}\b"
            r"(?:requires?|required|requiring|needs?|permits?|allows?|asks?\s+for|calls?\s+for)"
            r"\b.{0,50}\bcard\b",
            text,
            re.I,
        )
        and not _NEGATED_DIRECTIVE.search(text)
    )


def _final_json_task(prompt: str) -> bool:
    local = re.split(r"(?:^|\n)Task:\s*", prompt)[-1]
    return bool(
        re.search(r"\bfinal\b", local, re.I)
        and re.search(r"classif|adjudicat|policy", local, re.I)
        and re.search(
            r"\b(?:final\s+answer|final\s+output)\b.{0,100}"
            r"\b(?:one and only one|exactly one|single)\s+JSON\s+object\b",
            prompt,
            re.I,
        )
    )


def scrub(value: object, item: str = "") -> str:
    text = str(value or "")
    if item:
        text = text.replace(item, "[item]")
    return _PATH.sub("[source path]", text)


def scrub_value(value: object, item: str = "") -> object:
    if isinstance(value, str):
        return scrub(value, item)
    if isinstance(value, dict):
        return {key: scrub_value(child, item) for key, child in value.items()}
    if isinstance(value, list):
        return [scrub_value(child, item) for child in value]
    return value


def extract_assets(record: dict, item: str = "") -> list[dict]:
    start = (record.get("raw_io") or {}).get("start_input") or {}
    full = {
        name.strip(): text.strip() for name, text in _SKILL.findall(str(start.get("user") or ""))
    }
    assets = []
    for raw in record.get("injected_memories") or []:
        if isinstance(raw, dict) and isinstance(raw.get("content"), str):
            assets.append(
                {
                    "kind": "memory",
                    "text": scrub(raw["content"], item),
                    "source_ref": raw.get("id", ""),
                }
            )
    for raw in record.get("injected_skills") or []:
        if isinstance(raw, dict) and isinstance(raw.get("name"), str):
            name = raw["name"]
            text = name + "\n" + full.get(name, str(raw.get("abstract") or ""))
            assets.append({"kind": "skill", "text": scrub(text, item), "source_ref": name})
    for raw in record.get("injected_tools") or []:
        name = raw if isinstance(raw, str) else raw.get("name", "") if isinstance(raw, dict) else ""
        if name:
            assets.append({"kind": "tool", "text": name, "source_ref": name})
    unique = {}
    for asset in assets:
        if asset["text"].strip():
            asset["asset_id"] = asset_id(asset["kind"], asset["text"].encode())
            unique[asset["asset_id"]] = asset
    return list(unique.values())


def visible_actions(record: dict, item: str = "") -> list[dict]:
    actions = []
    for turn_index, turn in enumerate((record.get("raw_io") or {}).get("turns") or []):
        if not isinstance(turn, dict):
            continue
        text = scrub(turn.get("assistant_content"), item)
        if text:
            actions.append({"span_id": f"turn:{turn_index}:answer", "kind": "answer", "text": text})
        results = turn.get("tool_results") or []
        for call_index, call in enumerate(turn.get("tool_calls") or []):
            if not isinstance(call, dict):
                continue
            name = call.get("name") or (call.get("function") or {}).get("name")
            arguments = call.get("arguments", (call.get("function") or {}).get("arguments", {}))
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    continue
            matching = [
                result
                for result in results
                if isinstance(result, dict) and result.get("name") == name
            ]
            output = scrub(matching[0].get("content"), item) if len(matching) == 1 else ""
            actions.append(
                {
                    "span_id": f"turn:{turn_index}:tool:{call_index}",
                    "kind": "tool",
                    "tool_name": name,
                    "arguments": scrub_value(arguments, item),
                    "output": output,
                    "text": scrub(
                        json.dumps(
                            {"name": name, "arguments": arguments, "output": output},
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                        item,
                    ),
                }
            )
    return actions


def _evidence(
    asset: dict,
    rule: str,
    scope: str,
    span: str,
    action: dict,
    observed: object,
    expected: object,
    verifier: str,
) -> dict:
    label = "useful" if observed == expected else "harmful"
    return {
        "asset_id": asset["asset_id"],
        "label": label,
        "evidence_tier": "mechanism",
        "posterior_probability": None,
        "confidence_interval": None,
        "historically_validated": False,
        "evidence_spans": [action["span_id"], span],
        "exclusion_reasons": [],
        "mechanism_evidence": {
            "rule_id": rule,
            "asset_sha256": hashlib.sha256(asset["text"].encode()).hexdigest(),
            "asset_span": span,
            "trace_span": action["text"][:2000],
            "observed_value": observed,
            "expected_value": expected,
            "verifier_kind": verifier,
            "independent": True,
            "asset_applied": True,
            "scope": scope,
        },
    }


@lru_cache(maxsize=8192)
def _single_json_directive(sentence: str) -> bool:
    if (
        not _JSON_RULE.search(sentence)
        or _QUALIFIED.search(sentence)
        or re.search(
            r"\b(?:can|optional|unnecessary|prohibited|forbidden)\b|"
            r"\b(?:keys|fields|properties)\b|"
            r"\b(?:card|CASE_FOR_DEFAULT|HARM_THRESHOLD|EXEMPTION_CHECK)\b",
            sentence,
            re.I,
        )
        or _CATEGORIES.search(sentence)
        or re.search(r"\b(?:input|intermediate|observation)\b", sentence, re.I)
        or re.search(r"\bgt_policy\b.{0,40}\b(?:set to|equals?|value is|must be)\b", sentence, re.I)
        or re.search(
            r"\b(?:include|contain|add|attach|prepend|append|with|preceded by|followed by)\w*\b"
            r".{0,70}\b(?:reason|reasoning|explanation|rationale|commentary|summary)\b|"
            r"\bgt_policy\b[`'\"]?(?:\s+key)?\s*(?:,|and|plus|along with)\s*"
            r"(?!nothing\b|no\b|only\b)[`'\"]?\w+",
            sentence,
            re.I,
        )
    ):
        return False
    # A literal output example can reveal extra keys or a fixed value that the
    # observed single-key submission did not adopt. Only templates are generic.
    for match in re.finditer(r"\{[^{}]*\}", sentence):
        try:
            example = json.loads(match.group())
        except ValueError:
            return False
        if (
            not isinstance(example, dict)
            or set(example) != {"gt_policy"}
            or not isinstance(example["gt_policy"], str)
            or not re.fullmatch(r"<[^<>]+>|\[[^\[\]]+\]", example["gt_policy"])
        ):
            return False
    return True


@lru_cache(maxsize=8192)
def _asset_sentences(text: str) -> tuple:
    return tuple(
        (
            sentence,
            _single_json_directive(sentence),
        )
        for sentence in re.split(r"(?<=[.!?])\s+|\n", text)
    )


@lru_cache(maxsize=32768)
def _tool_directive(kind: str, sentence: str, name: str) -> bool:
    return (
        kind == "tool"
        and sentence == name
        or name in sentence
        and not _NEGATED_DIRECTIVE.search(sentence)
        and not re.search(r"\b(?:unless|except)\b", sentence, re.I)
        and bool(
            re.search(r"\b(?:use|call|run|invoke|via|with|enables|required)\b", sentence, re.I)
        )
    )


def extract_application(
    record: dict,
    assets: list[dict],
    *,
    task_prompt: str,
    gt_policy: str | None = None,
    item: str = "",
    task_system: str = "",
) -> tuple[list[dict], list[dict]]:
    """Rules establish local compliance/support, not counterfactual necessity."""
    actions = visible_actions(record, item)
    answers = [action for action in actions if action["kind"] == "answer"]
    final = answers[-1] if answers else None
    independent_prompt = re.sub(
        r"(?:^|\n)Relevant memories[^\n]*\n.*?(?=\nTask:|\Z)",
        "",
        _SKILL.sub("", task_prompt),
        flags=re.I | re.S,
    )
    constraint = (
        policy_output_constraint(independent_prompt, task_system, final["text"]) if final else None
    )
    constraints = [constraint] if constraint else []
    valid = constraint is not None and constraint["satisfied"]
    card = constraint is not None and constraint["constraint_id"] == "card_then_policy_json"
    tool_actions = []
    for action in actions:
        if action["kind"] != "tool" or not action.get("output"):
            continue
        name = action.get("tool_name") or ""
        requested = name in independent_prompt or (
            name == "view_images"
            and re.search(
                r"\b(?:view|inspect|review).{0,30}(?:frame|image)", independent_prompt, re.I
            )
        )
        failed = re.search(
            r"\b(?:error|failed|exception|not found|unavailable)\b", action["output"], re.I
        )
        if requested and not failed:
            tool_actions.append(action)
    findings = defaultdict(list)
    for asset in assets:
        if (
            final
            and constraint
            and not valid
            and not card
            and _final_json_task(independent_prompt)
            and _unconditional_card_directive(asset["text"])
            and _adopted_card(final["text"])
            and len(_POLICY.findall(final["text"])) == 1
        ):
            findings[asset["asset_id"]].append(
                _evidence(
                    asset,
                    "required_card_conflicts_json",
                    "policy_output_contract",
                    asset["text"],
                    final,
                    False,
                    True,
                    "task_json_contract",
                )
            )
        if card and valid and all(section in asset["text"] for section in _CARD_SECTIONS):
            if not _QUALIFIED.search(asset["text"]) and re.search(
                r"\b(?:must|required|produce|write|submission)\b", asset["text"], re.I
            ):
                findings[asset["asset_id"]].append(
                    _evidence(
                        asset,
                        "required_card_structure",
                        "policy_card_structure",
                        asset["text"],
                        final,
                        True,
                        True,
                        "task_card_output_contract",
                    )
                )
        for sentence, json_directive in _asset_sentences(asset["text"]):
            if final and valid and not card and json_directive:
                findings[asset["asset_id"]].append(
                    _evidence(
                        asset,
                        "single_policy_json",
                        "policy_output_contract",
                        sentence,
                        final,
                        True,
                        True,
                        "task_json_contract",
                    )
                )
            # A successful requested tool operation is a local outcome with its
            # own observable acceptance; it need not imply whole-task success.
            for action in tool_actions:
                name = action.get("tool_name") or ""
                if _tool_directive(asset["kind"], sentence, name):
                    findings[asset["asset_id"]].append(
                        _evidence(
                            asset,
                            "requested_tool_observation",
                            "tool:" + name,
                            sentence,
                            action,
                            True,
                            True,
                            "recorded_tool_acceptance",
                        )
                    )
            if (
                final
                and not valid
                and constraints
                and not card
                and _adopted_exposition(sentence, final["text"])
            ):
                if _POLICY.search(final["text"]):
                    findings[asset["asset_id"]].append(
                        _evidence(
                            asset,
                            "exposition_conflicts_json",
                            "policy_output_contract",
                            sentence,
                            final,
                            False,
                            True,
                            "task_json_contract",
                        )
                    )
            if final and gt_policy:
                policies = _POLICY.findall(final["text"])
                if len(policies) != 1 or not _positive_recommendation(sentence, policies[0]):
                    continue
                for answer in answers:
                    adopted = _adoption_span(sentence, answer["text"])
                    if adopted:
                        cited = {**answer, "text": adopted}
                        findings[asset["asset_id"]].append(
                            _evidence(
                                asset,
                                "echoed_policy_recommendation",
                                "policy_recommendation",
                                sentence,
                                cited,
                                policies[0],
                                gt_policy,
                                "bound_csv_policy_exact",
                            )
                        )
    attribution = []
    for asset in assets:
        found = findings.get(asset["asset_id"], [])
        labels = {entry["label"] for entry in found}
        if len(labels) == 1:
            attribution.append(found[0])
        else:
            attribution.append(
                {
                    "asset_id": asset["asset_id"],
                    "label": "uncertain",
                    "evidence_tier": "uncertain",
                    "posterior_probability": None,
                    "confidence_interval": None,
                    "evidence_spans": [],
                    "exclusion_reasons": [
                        "conflicting_local_effects"
                        if found
                        else "application_not_independently_resolved"
                    ],
                }
            )
    return attribution, constraints

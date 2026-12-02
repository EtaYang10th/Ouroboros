"""Seed tool: query_kg — run one Freebase graph action against the live endpoint.

Gives LifelongAgentBench knowledge_graph online environment feedback.
Without it every KG case degrades to blind web_search and scores ~0, because the
answers are bare Freebase MIDs (``m.02h8b9t``) that cannot be guessed from the
question -- they only exist in the graph.

Upstream backs these actions with a Virtuoso SPARQL endpoint holding the Freebase
dump; we run the same endpoint locally (default ``http://127.0.0.1:3001/sparql``,
matching upstream's configs/components/tasks/knowledge_graph.yaml).

Action semantics mirror upstream's KnowledgeGraphAPI: the agent grows a numbered
variable list (#0, #1, ...) by composing actions, then reads the final variable's
entities off as the answer. Variables live in Task.context so they persist across
turns within one task.

Never sees answer_list / s_expression / action_list, so it cannot leak the grade.
Degrades to an explanatory string (never raises) so the Judge attributes the gap.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request

__TOOL_META__ = {
    "name": "query_kg",
    "description": (
        "Run ONE knowledge-graph action against Freebase and return what it found. "
        "Actions: get_relations(entity_or_var) lists the relations leaving a node; "
        "get_neighbors(entity_or_var, relation) follows a relation and stores the "
        "result as a NEW numbered variable (#0, #1, ...); intersection(varA, varB) / "
        "union(varA, varB) combine two variables; count(var) sizes one; "
        "get_attributes(var) lists numeric/date attributes; argmax(var, attribute) / "
        "argmin(var, attribute) pick the extreme member. Start from an entity id "
        "given in the question (e.g. m.03fwl), inspect its relations, follow the "
        "relevant one, then combine variables until one holds exactly the answer "
        "entities. Read those ids off and put them in your final ```answer fence."
    ),
    "source": "user",
    "provenance": "base",
    "native": False,
    "input_schema": {
        "action": (
            "str - one action call, e.g. 'get_relations(m.03fwl)', "
            "'get_neighbors(m.03fwl, food.cheese_milk_source.cheeses)', "
            "'intersection(#0, #1)', 'count(#2)', 'argmax(#0, people.person.height_meters)'"
        ),
    },
    "dependencies": [],
    "tags": ["base", "lifelong", "knowledge_graph", "sparql", "execute"],
}

_NS = "http://rdf.freebase.com/ns/"
_PREFIX = f"PREFIX : <{_NS}> "
_ENDPOINT = os.environ.get("OURO_KG_SPARQL_URL", "http://127.0.0.1:3001/sparql")
_TIMEOUT = 120
# Display caps: the graph can return thousands of nodes, and the whole point of a
# variable is that the agent works with it by NAME (#0) rather than by listing it.
_MAX_ITEMS_ECHO = 40
_MAX_RELATIONS_ECHO = 60
_MAX_OUTPUT_CHARS = 4000


def _sparql(query: str) -> list[dict]:
    """Run a SPARQL SELECT and return its raw bindings. Raises on transport error."""
    url = _ENDPOINT + "?" + urllib.parse.urlencode(
        {"query": query, "format": "application/sparql-results+json"}
    )
    with urllib.request.urlopen(url, timeout=_TIMEOUT) as resp:
        payload = json.load(resp)
    return payload.get("results", {}).get("bindings", [])


def _values(bindings: list[dict], var: str) -> list[str]:
    """Pull one variable out of SPARQL bindings, stripping the Freebase prefix."""
    out = []
    for b in bindings:
        cell = b.get(var)
        if cell is None:
            continue
        out.append(str(cell.get("value", "")).replace(_NS, ""))
    return out


def _clip(text: str) -> str:
    if len(text) <= _MAX_OUTPUT_CHARS:
        return text
    return text[:_MAX_OUTPUT_CHARS] + f"\n... [output truncated at {_MAX_OUTPUT_CHARS} chars]"


# Variable store, keyed by task. It canNOT live in task_context: the Executor
# pins a fresh shallow COPY of Task.context per subtask (Executor.set_task_context
# does dict(ctx)), so anything this tool writes there is gone by the next call --
# every get_neighbors created "#0" and every following count(#0) then reported
# "Variable #0 does not exist", which is exactly how kg:75 answered 1 instead of
# 31. Keyed by item_id so concurrent tasks never share a variable list.
_VARIABLE_STORE: dict[str, list[list[str]]] = {}


def _vars(ctx: dict) -> list[list[str]]:
    """The current task's variable list, created on first use."""
    key = str(ctx.get("item_id") or "default")
    return _VARIABLE_STORE.setdefault(key, [])


def _resolve(token: str, ctx: dict) -> tuple[list[str] | None, str]:
    """Resolve '#N' to a stored variable, or a bare id to a single-entity list."""
    token = token.strip()
    if token.startswith("#"):
        idx_text = token[1:].strip()
        if not idx_text.isdigit():
            return None, f"'{token}' is not a valid variable reference (use #0, #1, ...)."
        idx = int(idx_text)
        store = _vars(ctx)
        if idx >= len(store):
            have = f"#0..#{len(store) - 1}" if store else "(none yet)"
            return None, f"Variable {token} does not exist. Existing variables: {have}."
        return store[idx], ""
    if not token:
        return None, "Empty argument."
    return [token], ""


def _store(ctx: dict, entities: list[str]) -> str:
    """Append a new variable and describe it (full id list stays in the store)."""
    store = _vars(ctx)  # same dict entry _resolve reads, so #N persists
    store.append(entities)
    idx = len(store) - 1
    shown = entities[:_MAX_ITEMS_ECHO]
    more = "" if len(entities) <= _MAX_ITEMS_ECHO else (
        f"\n... ({len(entities) - _MAX_ITEMS_ECHO} more hidden; the variable holds all of them)"
    )
    return (
        f"Variable #{idx} created with {len(entities)} entity/entities:\n{shown}{more}"
    )


def _relations_of(entities: list[str], outgoing: bool = True) -> list[str]:
    """Distinct relations touching any of the entities (batched into one query)."""
    if not entities:
        return []
    values = " ".join(f":{e}" for e in entities if e)
    pattern = "?s ?r ?o" if outgoing else "?o ?r ?s"
    query = (
        f"{_PREFIX} SELECT DISTINCT ?r WHERE {{ VALUES ?s {{ {values} }} {pattern} }}"
    )
    return sorted(set(_values(_sparql(query), "r")))


def _neighbors_of(entities: list[str], relation: str) -> list[str]:
    """Objects reached from any entity via relation (mid is the SUBJECT).

    Direction matters: in Freebase the gold action
    ``get_neighbors(m.03fwl, food.cheese_milk_source.cheeses)`` means
    ``m.03fwl <relation> ?x``. Querying the reverse direction returns nothing.
    """
    if not entities or not relation:
        return []
    values = " ".join(f":{e}" for e in entities if e)
    query = (
        f"{_PREFIX} SELECT DISTINCT ?x WHERE {{ VALUES ?s {{ {values} }} ?s :{relation} ?x }}"
    )
    return sorted(set(_values(_sparql(query), "x")))


def _attribute_value(entity: str, attribute: str) -> float | None:
    """Numeric/date value of attribute on entity, or None when absent."""
    query = f"{_PREFIX} SELECT ?v WHERE {{ :{entity} :{attribute} ?v }} LIMIT 1"
    raw = _values(_sparql(query), "v")
    if not raw:
        return None
    text = raw[0]
    try:
        return float(text)
    except ValueError:
        # Dates sort correctly as digit strings once separators are dropped.
        digits = "".join(c for c in text if c.isdigit())
        return float(digits) if digits else None


_VALID_ACTIONS = (
    "get_relations", "get_neighbors", "intersection", "union",
    "count", "get_attributes", "argmax", "argmin",
)


def _parse(action: str) -> tuple[str, list[str], str]:
    """Split 'name(a, b)' into (name, args, error)."""
    text = (action or "").strip()
    # Agents often echo upstream's transcript format ("Action: foo(bar)").
    if text.lower().startswith("action:"):
        text = text.split(":", 1)[1].strip()
    if "(" not in text or not text.endswith(")"):
        return "", [], (
            f"Could not parse '{action}'. Use name(args), e.g. get_relations(m.03fwl)."
        )
    name, _, rest = text.partition("(")
    name = name.strip()
    if name not in _VALID_ACTIONS:
        return "", [], f"Unknown action '{name}'. Valid actions: {', '.join(_VALID_ACTIONS)}."
    args = [a.strip() for a in rest[:-1].split(",") if a.strip()]
    return name, args, ""


def _need(args: list[str], n: int, name: str) -> str:
    if len(args) != n:
        return f"{name} takes {n} argument(s), got {len(args)}: {args}."
    return ""


def _dispatch(name: str, args: list[str], ctx: dict) -> str:
    """Execute one parsed action. Returns the observation text."""
    if name in ("get_relations", "get_attributes"):
        if err := _need(args, 1, name):
            return err
        entities, err = _resolve(args[0], ctx)
        if err:
            return err
        rels = _relations_of(entities)
        if name == "get_attributes":
            # Attributes are the literal-valued relations (upstream intersects the
            # endpoint's answer with vocab.json's "attributes" list; the literal
            # test below is the same filter without needing the vocab file).
            rels = [r for r in rels if _attribute_value(entities[0], r) is not None]
            label = "attribute"
        else:
            label = "relation"
        if not rels:
            return f"No {label}s found for {args[0]}."
        shown = rels[:_MAX_RELATIONS_ECHO]
        more = "" if len(rels) <= _MAX_RELATIONS_ECHO else (
            f"\n... ({len(rels) - _MAX_RELATIONS_ECHO} more)"
        )
        return f"{len(rels)} {label}(s) for {args[0]}:\n{shown}{more}"

    if name == "get_neighbors":
        if err := _need(args, 2, name):
            return err
        entities, err = _resolve(args[0], ctx)
        if err:
            return err
        found = _neighbors_of(entities, args[1])
        if not found:
            return (
                f"No neighbors found via relation '{args[1]}' from {args[0]}. "
                f"Run get_relations({args[0]}) to see which relations actually exist."
            )
        return _store(ctx, found)

    if name in ("intersection", "union"):
        if err := _need(args, 2, name):
            return err
        left, err = _resolve(args[0], ctx)
        if err:
            return err
        right, err = _resolve(args[1], ctx)
        if err:
            return err
        if name == "intersection":
            result = sorted(set(left) & set(right))
            if not result:
                return (
                    f"intersection({args[0]}, {args[1]}) is EMPTY "
                    f"({len(left)} vs {len(right)} entities, no overlap). "
                    "One of the two branches is probably following the wrong relation."
                )
        else:
            result = sorted(set(left) | set(right))
        return _store(ctx, result)

    if name == "count":
        if err := _need(args, 1, name):
            return err
        entities, err = _resolve(args[0], ctx)
        if err:
            return err
        return f"{args[0]} holds {len(entities)} entity/entities."

    # argmax / argmin
    if err := _need(args, 2, name):
        return err
    entities, err = _resolve(args[0], ctx)
    if err:
        return err
    attribute = args[1]
    scored = [(v, e) for e in entities if (v := _attribute_value(e, attribute)) is not None]
    if not scored:
        return (
            f"None of the {len(entities)} entities in {args[0]} carry attribute "
            f"'{attribute}'. Run get_attributes({args[0]}) to see what is available."
        )
    best = (max if name == "argmax" else min)(scored)
    return f"{name}({args[0]}, {attribute}) -> {best[1]} (value {best[0]:g})\n" + _store(ctx, [best[1]])


def run(action: str = "", task_context=None) -> str:
    if not (action or "").strip():
        return (
            "Error: 'action' is required. Example: get_relations(m.03fwl), then "
            "get_neighbors(m.03fwl, <relation>)."
        )
    ctx = task_context if isinstance(task_context, dict) else {}
    name, args, err = _parse(action)
    if err:
        return f"Error: {err}"
    try:
        return _clip(_dispatch(name, args, ctx))
    except urllib.error.URLError as e:
        return (
            f"Error: cannot reach the Freebase SPARQL endpoint at {_ENDPOINT} ({e}) "
            "(env_missing). The Virtuoso server must be running for KG tasks."
        )
    except Exception as e:  # noqa: BLE001 - surface it so the agent can adapt
        return f"Error running {name}: {type(e).__name__}: {e}"

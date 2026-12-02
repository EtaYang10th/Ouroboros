"""Hermetic tests for BaseDataLoader's generic item-retrieval support.

These cover the `--item` capability added to run_eval: a dataset supports
running only specific cases iff its Tasks carry a per-case identifier
(item_id/index/id, or a populated configured id_field). The filtering preserves
the user-requested order, de-dupes, reports missing ids, and refuses datasets
that have no identifier at all (rather than silently running nothing).
"""

from __future__ import annotations

from typing import Optional

import pytest

from ouroboros.core.schemas import Task
from ouroboros.dataloader.base import BaseDataLoader


class _ListLoader(BaseDataLoader):
    """Minimal loader that just returns pre-built tasks (no I/O)."""

    def __init__(self, config: dict, tasks: list[Task]):
        super().__init__(config)
        self._tasks = tasks

    def load(self, limit: Optional[int] = None, random: bool = False) -> list[Task]:
        return self._apply_limit_and_random(list(self._tasks), limit, random)


def _mk_tasks(key: str, ids: list[str]) -> list[Task]:
    return [Task(query="q", context={key: i}) for i in ids]


@pytest.mark.parametrize(
    "config,key,expected",
    [
        ({"id_field": "item_id"}, "item_id", "item_id"),  # configured field wins
        ({}, "index", "index"),                           # falls back to candidates
        ({}, "foo", None),                                # no usable identifier
    ],
)
def test_supports_item_retrieval_resolves_the_id_field(config, key, expected):
    tasks = _mk_tasks(key, ["a", "b"])
    loader = _ListLoader(config, tasks)
    assert loader.supports_item_retrieval(tasks) == expected


@pytest.mark.parametrize(
    "requested,expected_sel,expected_missing",
    [
        # Selection follows the REQUEST order, not the dataset order.
        (["c", "a"], ["c", "a"], []),
        ([" a ", "a", "  "], ["a"], []),   # deduped, stripped, blanks dropped
        (["a", "zzz"], ["a"], ["zzz"]),    # unknown ids reported, not silently lost
    ],
)
def test_filter_by_items(requested, expected_sel, expected_missing):
    tasks = _mk_tasks("item_id", ["a", "b", "c", "d"])
    loader = _ListLoader({"id_field": "item_id"}, tasks)
    sel, missing = loader.filter_by_items(tasks, requested)
    assert [t.context["item_id"] for t in sel] == expected_sel
    assert missing == expected_missing


def test_filter_by_items_refuses_unsupported_dataset():
    tasks = [Task(query="q", context={"foo": "bar"})]
    loader = _ListLoader({}, tasks)
    with pytest.raises(ValueError):
        loader.filter_by_items(tasks, ["x"])


# ---------------------------------------------------------------------------
# extra_sources: additional data planes, all of them always joined
# ---------------------------------------------------------------------------
def test_every_declared_extra_source_is_active():
    loader = _ListLoader(
        {"extra_sources": [{"name": "a"}, {"name": "b"}]}, []
    )
    assert [s["name"] for s in loader.active_extra_sources()] == ["a", "b"]


def test_no_extra_sources_declared():
    assert _ListLoader({}, []).active_extra_sources() == []


def test_non_dict_extra_source_is_ignored():
    loader = _ListLoader({"extra_sources": [{"name": "a"}, "junk", None]}, [])
    assert [s["name"] for s in loader.active_extra_sources()] == ["a"]

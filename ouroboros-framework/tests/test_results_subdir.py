"""results_subdir: where a dataset's runs land, and the role-model tag."""
import pytest

from ouroboros.core.config import (
    DatasetConfig, OuroborosSettings, RoleLLMConfig, get_results_dir,
    reset_settings, results_model_tag,
)


def _settings(worker, judge=None, manager=None, subdir="group/demo"):
    s = reset_settings().model_copy(deep=True)
    s.llm = s.llm.model_copy(update={"default_model": worker})
    s.role_llm = {}
    for role, model in (("judge", judge), ("manager", manager)):
        if model:
            s.role_llm[role] = RoleLLMConfig(**{**s.llm.model_dump(), "default_model": model})
    s.model_labels = {"ep-x": "seed-2.0-lite"}
    s.datasets = {"demo": DatasetConfig(results_subdir=subdir), "plain": DatasetConfig()}
    return s


def test_single_model_tag_uses_label():
    assert results_model_tag(_settings("ep-x")) == "seed-2.0-lite"


def test_judge_only_split():
    tag = results_model_tag(_settings("ep-x", judge="gemini-3.8-flash"))
    assert tag == "exec-mgr-seed-2.0-lite_judge-gemini-3.8-flash"


def test_three_way_split():
    tag = results_model_tag(_settings("a", judge="b", manager="c"))
    assert tag == "exec-a_judge-b_mgr-c"


def test_results_dir_with_and_without_subdir(tmp_path):
    s = _settings("ep-x", judge="g")
    assert get_results_dir("demo", s, tmp_path) == (
        tmp_path / "results/group/demo/exec-mgr-seed-2.0-lite_judge-g")
    assert get_results_dir("plain", s, tmp_path) == tmp_path / "results/plain"
    assert get_results_dir("unregistered", s, tmp_path) == tmp_path / "results/unregistered"


@pytest.mark.parametrize("bad", ["/abs/path", "group/../x"])
def test_subdir_must_stay_inside_results(bad):
    with pytest.raises(ValueError):
        DatasetConfig(results_subdir=bad)

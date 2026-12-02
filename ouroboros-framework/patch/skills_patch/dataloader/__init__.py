"""SkillsBench dataloader.

Discovered dynamically by run_eval via the ``dataloader:`` module path in
configs/datasets.yaml (``skills_patch.dataloader.skills_loader``). Exposes a
single BaseDataLoader subclass.
"""

from patch.skills_patch.dataloader.skills_loader import SkillsBenchLoader

__all__ = ["SkillsBenchLoader"]

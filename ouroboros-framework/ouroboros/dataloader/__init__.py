"""Ouroboros Dataloader - pluggable dataset loading for evaluation and training.

Only the task-agnostic BaseDataLoader lives in the core. Domain-specific
loaders (e.g. lifelong / skills) ship in their patch package (e.g.
``lifelong_patch.dataloader``) and are discovered dynamically via the
``dataloader:`` module path in ``configs/datasets.yaml``.
"""

from ouroboros.dataloader.base import BaseDataLoader

__all__ = ["BaseDataLoader"]

"""LifelongAgentBench dataloader.

Discovered dynamically by run_eval via the ``dataloader:`` module path in
configs/datasets.yaml (``lifelong_patch.dataloader.lifelong_loader``). Exposes a
single BaseDataLoader subclass.
"""

from patch.lifelong_patch.dataloader.lifelong_loader import LifelongAgentBenchLoader

__all__ = ["LifelongAgentBenchLoader"]

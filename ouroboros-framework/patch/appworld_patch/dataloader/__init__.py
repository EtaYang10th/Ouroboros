"""AppWorld dataloader package.

Re-exports the loader class so ``run_eval``'s module-level lookup finds exactly
one ``BaseDataLoader`` subclass here.
"""

from patch.appworld_patch.dataloader.appworld_loader import AppWorldLoader

__all__ = ["AppWorldLoader"]

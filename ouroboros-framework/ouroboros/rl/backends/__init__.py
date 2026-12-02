"""Training backends for Ouroboros RL.

A backend adapts the backend-agnostic rollout (ouroboros.rl.rollout) + env
(ouroboros.rl.envs) to a concrete trainer. The ONLY backend wired is rLLM
(backend veRL v0.8.0, inference vLLM v0.25.1), per technical_report.md ch.8.

CRITICAL: rLLM/veRL/vLLM are imported LAZILY inside the backend module, never at
package import time. ``import ouroboros.rl.backends`` therefore succeeds even
with none of them installed; the ImportError only surfaces when a caller
actually asks to BUILD the rLLM backend (require_rllm / build_trainer), with a
clear "待环境就绪" message.
"""

from __future__ import annotations

from .rllm_backend import RLLMBackend, rllm_available

__all__ = ["RLLMBackend", "rllm_available"]

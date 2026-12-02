"""Interactive RL environments contributed by the LifelongAgentBench patch.

Each module here implements the core contract
(:class:`ouroboros.rl.envs.InteractiveEnv`) for one of this benchmark's
environments. They are imported LAZILY by the loader in the parent package, so a
run that selects a different env never pays their import cost.
"""

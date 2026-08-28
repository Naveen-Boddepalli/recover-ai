"""Determinism (plan.md §18): seed numpy, stdlib random, and the simulator's
own generator SEPARATELY, so that adding an agent-side random draw can never
shift the world the agent is being evaluated in.
"""

from __future__ import annotations

import random

import numpy as np

# Distinct streams derived from one master seed. Changing the agent's draws
# must not perturb the simulator's, or cross-policy comparisons stop being
# like-for-like.
STREAM_WORLD = 1_000_003
STREAM_ORACLE = 2_000_003
STREAM_AGENT = 3_000_003
STREAM_ASSIGN = 4_000_003  # arm assignment — held fixed across policies


def substream(seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng([seed, stream])


def seed_everything(seed: int) -> None:
    """Global seeding for anything that reaches for a module-level RNG."""
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))

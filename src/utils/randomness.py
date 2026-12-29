"""Derive reproducible, independent random streams from one run seed."""

from enum import IntEnum

import numpy as np


class RandomStream(IntEnum):
    # These IDs are part of the seed mapping. Keep them stable across releases.
    COPY_COUNTS = 0
    DROPOUT = 1
    EVENT_BUDGETS = 2
    CHUNK_EVENTS = 3
    SHUFFLE = 4


def rng_for(seed: int, stream: RandomStream, *indices: int) -> np.random.Generator:
    """Return the generator for a stage or for one stable chunk or window ID."""
    sequence = np.random.SeedSequence(seed, spawn_key=(int(stream), *indices))
    return np.random.default_rng(sequence)

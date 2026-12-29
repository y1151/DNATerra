"""Common interface for a prepared, worker-serializable event source."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..planning.partition_processing_range import ChunkTask


@dataclass(frozen=True)
class ChunkEvents:
    """Edit candidates and provenance counts for one chunk attempt."""

    events: np.ndarray
    kmer_fallback_substitutions: int = 0
    kmer_fallback_insertions: int = 0


class EventSource(Protocol):
    def events_for_chunk(
        self, task: ChunkTask, references: np.ndarray, rng: np.random.Generator
    ) -> ChunkEvents:
        """Return edit rows with local read index, reference position, kind and base."""
        ...

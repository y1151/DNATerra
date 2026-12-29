"""Sample compact edit events from a compiled profile and one chunk's budget."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np

from ..planning.event_budgets import EventBudgets
from ..model.profile import CompiledProfile
from .event_source import ChunkEvents


_SUBSTITUTION = 0
_INSERTION = 1
_BASES = np.frombuffer(b"ATCG", dtype=np.uint8)
_BASE_INDICES = np.full(256, -1, dtype=np.int8)
_BASE_INDICES[_BASES] = np.arange(4)


def _base_indices(bases: np.ndarray) -> np.ndarray:
    if not np.issubdtype(bases.dtype, np.integer) or np.any((bases < 0) | (bases > 255)):
        raise ValueError("Reference context must use uppercase ASCII A/T/C/G")
    indices = _BASE_INDICES[bases]
    if np.any(indices < 0):
        raise ValueError("Reference context must use uppercase ASCII A/T/C/G")
    return indices


def _choose_categories(cdf: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    totals = cdf[..., -1]
    # Rounding the scaled draw to the final CDF value would select a zero-weight
    # alternative when the last one or more categories are absent.
    limits = np.nextafter(totals, 0)
    draws = np.minimum(rng.random(totals.shape) * totals, limits)
    return np.sum(draws[..., None] >= cdf, axis=-1)


def _sample_positions_and_types(
    n_reads: int, quotas: np.ndarray, type_cdf: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    if quotas.shape != (len(type_cdf),) or np.any((quotas < 0) | (quotas > n_reads)):
        raise ValueError("Invalid position event budget for this chunk")
    events = np.zeros((int(quotas.sum(dtype=np.uint64)), 4), dtype=np.int64)
    start = 0
    for position in np.flatnonzero(quotas):
        count = int(quotas[position])
        cdf = type_cdf[position]
        if cdf[-1] <= 0:
            raise ValueError(f"Position {position} has a budget but no event types")
        end = start + count
        events[start:end, 0] = rng.choice(n_reads, size=count, replace=False)
        events[start:end, 1] = position
        events[start:end, 2] = _choose_categories(np.broadcast_to(cdf, (count, 3)), rng)
        start = end
    return events


def _draw_bases(
    cdf: np.ndarray,
    profile_id: str,
    kind: str,
    contexts: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    empty = cdf[:, -1] == 0
    if np.any(empty):
        context = contexts[np.flatnonzero(empty)[0]].astype(np.uint8).tobytes().decode("ascii")
        message = (
            f"Profile {profile_id!r} has no {kind} probabilities for context "
            f"{context!r} ({int(empty.sum())} selected events have missing probabilities)"
        )
        warnings.warn(message, RuntimeWarning, stacklevel=3)
        raise ValueError(message)
    return _BASES[_choose_categories(cdf, rng)]


def _select_context_cdf(table: np.ndarray, contexts: np.ndarray) -> np.ndarray:
    indices = _base_indices(contexts).astype(np.intp)
    keys = 16 * indices[:, 0] + 4 * indices[:, 1] + indices[:, 2]
    return table[keys, indices[:, 3]]


def _sample_substitution_bases(
    events: np.ndarray, references: np.ndarray, profile: CompiledProfile, rng: np.random.Generator
) -> int:
    selected = np.flatnonzero(events[:, 2] == _SUBSTITUTION)
    reads = events[selected, 0]
    positions = events[selected, 1]
    context_mask = positions >= 3 if profile.use_kmer else np.zeros(len(positions), dtype=bool)

    single = ~context_mask
    if np.any(single):
        bases = references[reads[single], positions[single]]
        cdf = profile.substitution_cdf[_base_indices(bases)]
        events[selected[single], 3] = _draw_bases(
            cdf, profile.profile_id, "single-base substitution", bases[:, None], rng
        )
    if not np.any(context_mask):
        return 0

    contexts = references[
        reads[context_mask, None],
        positions[context_mask, None] + np.arange(-3, 1),
    ]
    cdf = _select_context_cdf(profile.kmer_substitution_cdf, contexts)
    empty = cdf[:, -1] == 0
    fallback_count = int(np.count_nonzero(empty))
    if fallback_count:
        cdf[empty] = profile.substitution_cdf[_base_indices(contexts[empty, -1])]
    events[selected[context_mask], 3] = _draw_bases(
        cdf, profile.profile_id, "k-mer or single-base substitution", contexts, rng
    )
    return fallback_count


def _sample_insertion_bases(
    events: np.ndarray, references: np.ndarray, profile: CompiledProfile, rng: np.random.Generator
) -> int:
    selected = np.flatnonzero(events[:, 2] == _INSERTION)
    reads = events[selected, 0]
    gaps = events[selected, 1]
    context_mask = gaps >= 4 if profile.use_kmer else np.zeros(len(gaps), dtype=bool)

    single = ~context_mask
    if np.any(single):
        cdf = np.broadcast_to(profile.insertion_cdf, (int(single.sum()), 4))
        contexts = np.full((len(cdf), 1), ord("-"), dtype=np.uint8)
        events[selected[single], 3] = _draw_bases(
            cdf, profile.profile_id, "single-base insertion", contexts, rng
        )
    if not np.any(context_mask):
        return 0

    contexts = references[
        reads[context_mask, None],
        gaps[context_mask, None] + np.arange(-4, 0),
    ]
    cdf = _select_context_cdf(profile.kmer_insertion_cdf, contexts)
    empty = cdf[:, -1] == 0
    fallback_count = int(np.count_nonzero(empty))
    if fallback_count:
        cdf[empty] = profile.insertion_cdf
    events[selected[context_mask], 3] = _draw_bases(
        cdf, profile.profile_id, "k-mer or single-base insertion", contexts, rng
    )
    return fallback_count


def sample_chunk_events(
    references: np.ndarray,
    quotas: np.ndarray,
    profile: CompiledProfile,
    *,
    rng: np.random.Generator,
) -> ChunkEvents:
    """Sample edit candidates and count events using a fallback spectrum."""
    if references.ndim != 2 or references.shape[1] != profile.seq_length:
        raise ValueError("Reference block shape does not match the compiled profile")
    events = _sample_positions_and_types(len(references), quotas, profile.type_cdf, rng)
    if not len(events):
        return ChunkEvents(events)
    return ChunkEvents(
        events,
        kmer_fallback_substitutions=_sample_substitution_bases(events, references, profile, rng),
        kmer_fallback_insertions=_sample_insertion_bases(events, references, profile, rng),
    )


@dataclass(frozen=True)
class ProfileEventSource:
    profile: CompiledProfile
    budgets: EventBudgets

    def events_for_chunk(self, task, references: np.ndarray, rng: np.random.Generator) -> ChunkEvents:
        if len(references) != task.n_reads:
            raise ValueError(f"Reference read count does not match chunk {task.chunk_id}")
        return sample_chunk_events(references, self.budgets.read(task.chunk_id), self.profile, rng=rng)

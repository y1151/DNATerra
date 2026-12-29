"""Assign exact dropout and generate the remaining positive integer counts."""

from dataclasses import dataclass
from math import exp, sqrt
from pathlib import Path

import numpy as np

from ..model.positive_read_depth import sample_positive_depth_batch
from ..utils.randomness import RandomStream, rng_for


@dataclass(frozen=True)
class CopyCounts:
    counts: np.ndarray
    covered: int
    cv: float | None


def _draw_dropout_batch_size(
    rng: np.random.Generator, good: int, bad: int, sample_size: int
) -> int:
    if max(good, bad) < 1_000_000_000:
        return int(rng.hypergeometric(good, bad, sample_size))

    # NumPy's hypergeometric sampler bounds the populations. At that scale
    # our batch is small relative to the library, so a binomial proposal
    # with hypergeometric likelihood-ratio rejection remains efficient.
    population = good + bad
    low = max(0, sample_size - bad)
    high = min(sample_size, good)
    mode = min(high, max(low, (good * (sample_size - 1)) // population + 1))
    while True:
        proposed = int(rng.binomial(sample_size, good / population))
        if not low <= proposed <= high:
            continue
        offsets = np.arange(min(proposed, mode), max(proposed, mode), dtype=np.float64)
        log_ratios = np.log1p(-offsets / good) - np.log1p(-(sample_size - offsets - 1) / bad)
        log_weight = float(log_ratios.sum())
        if proposed < mode:
            log_weight = -log_weight
        if rng.random() < exp(min(log_weight, 0)):
            return proposed


def _covered_indices(size: int, zero: int, rng: np.random.Generator) -> slice | np.ndarray:
    """Select covered references uniformly within a batch."""
    if zero == 0:
        return slice(None)
    if size - zero < zero:
        return rng.choice(size, size=size - zero, replace=False)
    mask = np.ones(size, dtype=bool)
    mask[rng.choice(size, size=zero, replace=False)] = False
    return mask


def build_copy_counts(
    n_refs: int, profile, *, seed: int, work_dir: Path, batch_size: int
) -> CopyCounts:
    """Return copy counts and realized covered-depth moments without a second scan."""
    if n_refs < 0:
        raise ValueError("Reference count cannot be negative")
    if batch_size < 1:
        raise ValueError("Copy count batch size must be positive")
    if n_refs == 0:
        return CopyCounts(np.empty(0, dtype=np.uint64), 0, None)

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    counts = np.memmap(work_dir / "copy_counts.bin", dtype=np.uint64, mode="w+", shape=(n_refs,))
    remaining_zero = profile.target_dropout_count(n_refs)
    covered_count, mean, m2 = 0, 0.0, 0.0
    sample_rng = rng_for(seed, RandomStream.COPY_COUNTS)
    dropout_rng = rng_for(seed, RandomStream.DROPOUT)
    for start in range(0, n_refs, batch_size):
        stop = min(n_refs, start + batch_size)
        size = stop - start
        remaining = n_refs - start
        if remaining_zero == 0:
            zero = 0
        elif remaining_zero == remaining:
            break  # A new writable mapping is initialized to zero.
        elif size == remaining:
            zero = remaining_zero
        else:
            zero = _draw_dropout_batch_size(dropout_rng, remaining_zero, remaining - remaining_zero, size)
        remaining_zero -= zero
        covered = size - zero
        if covered:
            indices = _covered_indices(size, zero, dropout_rng)
            values = sample_positive_depth_batch(profile.depth_distribution, sample_rng, covered)
            counts[start:stop][indices] = values
            batch_mean = float(values.mean())
            deviation = batch_mean - mean
            total = covered_count + covered
            # Combine population moments without rereading all copy counts.
            m2 += covered * float(values.var()) + deviation**2 * covered_count * covered / total
            mean += deviation * covered / total
            covered_count = total

    counts.flush()
    cv = sqrt(m2 / covered_count) / mean if covered_count else None
    return CopyCounts(counts, covered_count, cv)

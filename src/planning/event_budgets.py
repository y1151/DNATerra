"""Allocate per-position event budgets across the ordered generation plan."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..utils.randomness import RandomStream, rng_for

_HYPERGEOMETRIC_LIMIT = 1_000_000_000
_BUDGET_DTYPE = np.dtype("<u4")


@dataclass(frozen=True)
class EventBudgets:
    path: Path
    n_chunks: int
    seq_length: int
    hypergeometric_positions: int
    binomial_positions: int

    def read(self, chunk_id: int) -> np.ndarray:
        if not 0 <= chunk_id < self.n_chunks:
            raise IndexError(f"Event budget chunk ID out of range: {chunk_id}")
        with self.path.open("rb") as stream:
            stream.seek(chunk_id * self.seq_length * _BUDGET_DTYPE.itemsize)
            counts = np.fromfile(stream, dtype=_BUDGET_DTYPE, count=self.seq_length)
        if len(counts) != self.seq_length:
            raise ValueError(f"Event budget is incomplete for chunk {chunk_id}")
        return counts


def _select_position_methods(
    total_reads: int, rates: np.ndarray, binomial_read_threshold: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positive_positions = rates > 0
    if total_reads >= binomial_read_threshold:
        return np.zeros(len(rates), dtype=bool), positive_positions, np.zeros(0, dtype=np.int64)

    targets = np.rint(total_reads * rates).astype(np.int64)
    too_large = (targets >= _HYPERGEOMETRIC_LIMIT) | (
        total_reads - targets >= _HYPERGEOMETRIC_LIMIT
    )
    binomial = positive_positions & ((targets == 0) | too_large)
    fixed = positive_positions & ~binomial
    return fixed, binomial, targets[fixed]


def prepare_event_budgets(
    plan,
    total_rates: np.ndarray,
    *,
    seed: int,
    work_dir: Path,
    binomial_read_threshold: int,
) -> EventBudgets:
    """Allocate counts in plan order and write one compact row per chunk."""
    if binomial_read_threshold < 1:
        raise ValueError("Binomial read threshold must be positive")
    rates = np.asarray(total_rates, dtype=np.float64)
    if rates.ndim != 1 or not rates.size:
        raise ValueError("Position event probabilities must be a nonempty vector")
    if not np.all(np.isfinite(rates)) or np.any((rates < 0) | (rates > 1)):
        raise ValueError("Position event probabilities must be finite and in [0, 1]")

    n_chunks, total_reads = int(plan.n_chunks), int(plan.total_reads)
    if n_chunks < 0 or total_reads < 0 or (n_chunks == 0) != (total_reads == 0):
        raise ValueError("Inconsistent plan chunk count and total reads")

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / "event_budgets.bin"
    if not n_chunks:
        path.write_bytes(b"")
        return EventBudgets(path, 0, len(rates), 0, 0)

    fixed, binomial, remaining_good = _select_position_methods(
        total_reads, rates, binomial_read_threshold
    )
    remaining_bad = total_reads - remaining_good
    binomial_rates = rates[binomial]
    rng = rng_for(seed, RandomStream.EVENT_BUDGETS)
    written_rows = 0
    written_reads = 0

    with path.open("wb") as stream:
        for size in plan.iter_sizes():
            size = int(size)
            if not 0 < size <= np.iinfo(_BUDGET_DTYPE).max:
                raise ValueError(f"Invalid size for event budget chunk {written_rows}: {size}")
            if written_rows >= n_chunks or written_reads + size > total_reads:
                raise ValueError("Chunk sizes exceed the plan's declared totals")
            row = np.zeros(len(rates), dtype=_BUDGET_DTYPE)
            if remaining_good.size:
                allocated = rng.hypergeometric(remaining_good, remaining_bad, size)
                row[fixed] = allocated
                remaining_good -= allocated
                remaining_bad -= size - allocated
            if binomial_rates.size:
                row[binomial] = rng.binomial(size, binomial_rates)
            row.tofile(stream)
            written_rows += 1
            written_reads += size

    if written_rows != n_chunks or written_reads != total_reads or np.any(remaining_good):
        raise ValueError("Event budgets do not match the plan's declared totals")
    return EventBudgets(path, n_chunks, len(rates), int(fixed.sum()), int(binomial.sum()))

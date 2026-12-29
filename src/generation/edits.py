"""Validate reference-coordinate edits and apply them while writing FASTA."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

SUBSTITUTION = 0
INSERTION = 1
DELETION = 2


@dataclass(frozen=True)
class EffectiveEdits:
    substitutions: np.ndarray
    indels: np.ndarray
    indel_reads: np.ndarray
    indel_ends: np.ndarray
    insertions: int
    deletions: int


@dataclass(frozen=True)
class BatchWriteCounts:
    reads: int
    bases: int
    substitutions: int
    insertions: int
    deletions: int


def _validate_and_order(events: np.ndarray, n_reads: int, seq_length: int) -> np.ndarray:
    if n_reads < 0 or seq_length < 1:
        raise ValueError("Expected a nonnegative read count and a positive reference length")
    if events.ndim != 2 or events.shape[1] != 4 or events.dtype.kind not in "iu":
        raise ValueError("Events must be an integer array with shape (n_events, 4)")
    if not len(events):
        return events.astype(np.int64, copy=False)

    read_ids, positions, kinds, bases = events.T
    bad_read = (read_ids < 0) | (read_ids >= n_reads)
    bad_position = (positions < 0) | (positions >= seq_length)
    bad_kind = (kinds < SUBSTITUTION) | (kinds > DELETION)
    is_base = (bases == 65) | (bases == 84) | (bases == 67) | (bases == 71)
    bad_base = np.where(kinds == DELETION, bases != 0, ~is_base)
    invalid = bad_read | bad_position | bad_kind | bad_base
    if np.any(invalid):
        index = int(np.argmax(invalid))
        read_id, position, kind, base = events[index]
        raise ValueError(
            f"Invalid event row {index + 1}: local read {read_id}, position {position}, "
            f"kind {kind}, base {base}; expected 0 <= read < {n_reads}, "
            f"0 <= position < {seq_length}, and S/I with ASCII A/T/C/G or D with base 0"
        )

    # A signed position key keeps coordinate zero last within each read.
    order = np.lexsort((-positions.astype(np.int64, copy=False), read_ids))
    ordered = events[order].astype(np.int64, copy=False)
    repeated = (ordered[1:, 0] == ordered[:-1, 0]) & (ordered[1:, 1] == ordered[:-1, 1])
    if np.any(repeated):
        left = int(np.argmax(repeated))
        read_id, position = ordered[left, :2]
        raise ValueError(
            f"Conflicting edits for local read {read_id} at reference position {position} "
            f"(event rows {order[left] + 1} and {order[left + 1] + 1})"
        )

    deleted_reads = ordered[ordered[:, 2] == DELETION, 0]
    if len(deleted_reads) >= seq_length:
        starts = np.r_[0, np.flatnonzero(deleted_reads[1:] != deleted_reads[:-1]) + 1]
        counts = np.diff(np.r_[starts, len(deleted_reads)])
        fully_deleted = np.flatnonzero(counts == seq_length)
        if len(fully_deleted):
            read_id = deleted_reads[starts[fully_deleted[0]]]
            raise ValueError(f"All {seq_length} reference bases would be deleted for local read {read_id}")
    return ordered


def validate_event_batch(events: np.ndarray, n_reads: int, seq_length: int) -> None:
    """Check positions, payloads and conflicts using the original reference coordinates."""
    _validate_and_order(events, n_reads, seq_length)


def compile_effective_edits(references: np.ndarray, events: np.ndarray) -> EffectiveEdits:
    """Prepare one event batch for both editing and true edit annotations."""
    ordered = _validate_and_order(events, *references.shape)
    substitution_mask = ordered[:, 2] == SUBSTITUTION
    substitutions = ordered[substitution_mask]
    changed = references[substitutions[:, 0], substitutions[:, 1]] != substitutions[:, 3]
    substitutions = substitutions[changed]

    indels = ordered[~substitution_mask]
    if len(indels):
        indel_ends = np.r_[np.flatnonzero(indels[1:, 0] != indels[:-1, 0]) + 1, len(indels)]
        indel_reads = indels[indel_ends - 1, 0]
        insertions = int(np.count_nonzero(indels[:, 2] == INSERTION))
    else:
        indel_ends = indel_reads = np.empty(0, dtype=np.intp)
        insertions = 0
    return EffectiveEdits(
        substitutions, indels, indel_reads, indel_ends, insertions, len(indels) - insertions
    )


def _apply_substitutions_in_place(references: np.ndarray, substitutions: np.ndarray) -> None:
    references[substitutions[:, 0], substitutions[:, 1]] = substitutions[:, 3]


def _apply_sorted_indels(sequence: bytearray, indels: np.ndarray, start: int, end: int) -> None:
    for index in range(start, end):
        _, position, kind, base = indels[index]
        if kind == INSERTION:
            sequence.insert(int(position), int(base))
        else:
            del sequence[position]


def apply_and_write_batch(
    references: np.ndarray,
    effective_edits: EffectiveEdits,
    first_read_id: int,
    write_fasta_bytes: Callable[[bytearray], None],
    *,
    buffer_bytes: int,
) -> BatchWriteCounts:
    """Apply one compiled batch in place and emit bounded batches of FASTA bytes."""
    substitutions = effective_edits.substitutions
    if len(substitutions):
        _apply_substitutions_in_place(references, substitutions)

    n_reads, seq_length = references.shape
    bases_written = n_reads * seq_length
    indel_start = 0
    group = 0
    indel_reads = effective_edits.indel_reads
    next_edited_read = int(indel_reads[0]) if len(indel_reads) else n_reads
    buffer = bytearray()

    for local_read_idx in range(n_reads):
        sequence = memoryview(references[local_read_idx])
        if local_read_idx == next_edited_read:
            sequence = bytearray(sequence)
            indel_end = int(effective_edits.indel_ends[group])
            _apply_sorted_indels(sequence, effective_edits.indels, indel_start, indel_end)
            bases_written += len(sequence) - seq_length
            indel_start = indel_end
            group += 1
            next_edited_read = int(indel_reads[group]) if group < len(indel_reads) else n_reads

        buffer.extend(b">seq_")
        buffer.extend(str(first_read_id + local_read_idx).encode("ascii"))
        buffer.extend(b"\n")
        buffer.extend(sequence)
        buffer.extend(b"\n")
        if len(buffer) >= buffer_bytes:
            write_fasta_bytes(buffer)
            buffer.clear()

    if buffer:
        write_fasta_bytes(buffer)
    return BatchWriteCounts(
        reads=n_reads,
        bases=bases_written,
        substitutions=len(substitutions),
        insertions=effective_edits.insertions,
        deletions=effective_edits.deletions,
    )

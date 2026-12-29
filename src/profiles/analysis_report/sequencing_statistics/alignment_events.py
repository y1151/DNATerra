"""Encode reference contexts and derive observing events from a CIGAR."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


BASES = ["A", "T", "C", "G"]
BASE_TO_IDX = {base: index for index, base in enumerate(BASES)}
_BASE_CODES = np.full(256, -1, dtype=np.int8)
for base, index in BASE_TO_IDX.items():
    _BASE_CODES[ord(base)] = _BASE_CODES[ord(base.lower())] = index

_PAIRED_OPS = (0, 7, 8)  # M, =, X
_REFERENCE_OPS = (*_PAIRED_OPS, 2, 3)  # D and N also consume reference positions.
_QUERY_OPS = (*_PAIRED_OPS, 1, 4)  # I and S also consume query positions.
_DELETED = -2
_UNOBSERVED = -1


def encode_bases(sequence: str) -> np.ndarray:
    return _BASE_CODES[np.frombuffer(sequence.encode("ascii", errors="replace"), dtype=np.uint8)]


def add_counts(target: np.ndarray, indices: np.ndarray) -> None:
    """Add one count per non-negative, flattened index."""
    if indices.size:
        counts = np.bincount(indices)
        target.reshape(-1)[:counts.size] += counts


def add_opportunities(target: np.ndarray, indices: np.ndarray, weights: np.ndarray) -> None:
    """Transfer exact integer opportunity counts into their context bins."""
    valid = (indices >= 0) & (weights > 0)
    np.add.at(target.reshape(-1), indices[valid], weights[valid])


@dataclass(frozen=True, slots=True)
class ReferenceContext:
    bases: np.ndarray
    left_four: np.ndarray
    deletion_context: np.ndarray


@lru_cache(maxsize=256)
def reference_context(sequence: str) -> ReferenceContext:
    """Index four-base prefixes and five-base deletion contexts in one reference."""
    bases = encode_bases(sequence)
    left_four = np.full(bases.size, -1, dtype=np.int16)
    deletion_context = np.full(bases.size, -1, dtype=np.int16)
    if bases.size >= 4:
        a, b, c, d = (part.astype(np.int16) for part in
                      (bases[:-3], bases[1:-2], bases[2:-1], bases[3:]))
        valid = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
        left_four[3:] = np.where(valid, 64 * a + 16 * b + 4 * c + d, -1)
        valid = (left_four[:-1] >= 0) & (bases[1:] >= 0)
        deletion_context[:-1] = np.where(valid, 4 * left_four[:-1] + bases[1:], -1)
    return ReferenceContext(bases, left_four, deletion_context)


@dataclass(frozen=True, slots=True)
class AlignmentEvents:
    start: int
    stop: int
    reference_bases: np.ndarray
    query_at_reference: np.ndarray
    paired: np.ndarray
    deleted: np.ndarray
    substituted: np.ndarray
    observable: np.ndarray
    observable_gaps: np.ndarray
    insertions: tuple[tuple[int, np.ndarray], ...]


def observe_alignment(
    reference: ReferenceContext,
    read_seq: str,
    start: int,
    cigar_tuples: list[tuple[int, int]],
) -> AlignmentEvents:
    """Return canonical pairs, deletions, and insertions at observed internal gaps."""
    ref_length = 0
    query_length = 0
    for op, length in cigar_tuples:
        if op not in range(9) or length < 1:
            raise ValueError(f"Invalid CIGAR operation {op}:{length}")
        if op in _REFERENCE_OPS:
            ref_length += length
        if op in _QUERY_OPS:
            query_length += length

    stop = start + ref_length
    if start < 0 or stop > reference.bases.size or query_length != len(read_seq):
        raise ValueError("CIGAR runs outside the reference or query sequence length")

    query = encode_bases(read_seq)
    candidates = []
    if len(cigar_tuples) == 1 and cigar_tuples[0][0] in _PAIRED_OPS:
        query_at_reference = query
    else:
        query_at_reference = np.full(ref_length, _UNOBSERVED, dtype=np.int8)
        ref_pos = query_pos = 0
        for op, length in cigar_tuples:
            if op in _PAIRED_OPS:
                query_at_reference[ref_pos:ref_pos + length] = query[query_pos:query_pos + length]
                ref_pos += length
                query_pos += length
            elif op == 1:  # I, before the reference position at ref_pos
                candidates.append((ref_pos, query[query_pos:query_pos + length]))
                query_pos += length
            elif op == 2:  # D
                query_at_reference[ref_pos:ref_pos + length] = _DELETED
                ref_pos += length
            elif op == 3:  # N
                ref_pos += length
            elif op == 4:  # S
                query_pos += length
            # H and P consume neither coordinate.

    ref_bases = reference.bases[start:stop]
    canonical_ref = ref_bases >= 0
    paired = canonical_ref & (query_at_reference >= 0)
    deleted = canonical_ref & (query_at_reference == _DELETED)
    substituted = paired & (ref_bases != query_at_reference)
    observable = paired | deleted
    observable_gaps = observable[:-1] & observable[1:]
    insertions = []
    for position, bases in candidates:
        if 0 < position < ref_length and observable_gaps[position - 1]:
            calls = bases[bases >= 0]
            if calls.size:
                insertions.append((start + position, calls))
    return AlignmentEvents(start, stop, ref_bases, query_at_reference, paired, deleted,
                           substituted, observable, observable_gaps, tuple(insertions))

"""Write headerless source or edit annotations in FASTA record order.

Columns are read_id, reference_id, and, for edit annotations, CIGAR and MD.
Both identifiers use one-based numeric suffixes.
"""

from typing import Callable

import numpy as np

from .edits import DELETION, INSERTION, EffectiveEdits


# IDS table symbol definitions (shared by both modes)
# 0=match, E/F/H/J=substitution, K=insertion, L/O/P/Q=deletion


_IDS_SUBSTITUTE_REVERSE = {ord('E'): b'A', ord('F'): b'T', ord('H'): b'C', ord('J'): b'G'}
_IDS_DELETE_REVERSE = {ord('L'): b'A', ord('O'): b'T', ord('P'): b'C', ord('Q'): b'G'}
_IDS_DELETE_VALUES = set(_IDS_DELETE_REVERSE.keys())

# Forward tables: original base byte -> IDS table code
_IDS_SUBSTITUTE = {b'A': ord('E'), b'T': ord('F'), b'C': ord('H'), b'G': ord('J')}
_IDS_DELETE = {b'A': ord('L'), b'T': ord('O'), b'C': ord('P'), b'G': ord('Q')}


def _ids_table_to_cigar(ids_row: np.ndarray, positions: np.ndarray | None = None) -> str:
    """
    Generate CIGAR string from IDS table row.

    CIGAR rules (consistent with BWA/SAM):
      EFHJ (substitution) -> M (don't break M segment)
      LOPQ (deletion) -> D (break M segment)
      K (insertion)    -> I (break M segment)

    Emit reference matches between indels, then merge adjacent operations.
    Positions, when provided, are the ordered nonzero columns of the IDS row.
    """
    n = len(ids_row)
    if n == 0:
        return ''

    if positions is None:
        positions = np.flatnonzero(ids_row)

    cigar_ops = []
    cumulative_ref = 0
    for pos in positions:
        v = ids_row[pos]
        if v == ord('K'):
            operation = 'I'
        elif v in _IDS_DELETE_VALUES:
            operation = 'D'
        else:
            continue

        if cumulative_ref < pos:
            cigar_ops.append((pos - cumulative_ref, 'M'))
            cumulative_ref = pos

        cigar_ops.append((1, operation))
        if operation == 'D':
            cumulative_ref += 1

    if cumulative_ref < n:
        cigar_ops.append((n - cumulative_ref, 'M'))

    merged = []
    for cnt, op in cigar_ops:
        if merged and merged[-1][1] == op:
            merged[-1] = (merged[-1][0] + cnt, op)
        else:
            merged.append((cnt, op))
    return ''.join(f'{c}{op}' for c, op in merged)


def _ids_table_to_md(ids_row: np.ndarray, positions: np.ndarray | None = None) -> str:
    """
    Generate MD string from IDS table row (consistent with build_cigar_md_from_errors algorithm).

    MD rules:
      EFHJ (substitution) -> write original base (A/T/C/G) —— mismatch
      LOPQ (deletion) -> write ^original base (A/T/C/G) —— deletion
      K (insertion)    -> does not appear in MD

    Nonempty rows produce a match count at both ends and between events.
    A count is 0 when no bases match at that point. Consecutive deletions
    produce one ^bases token.
    """
    n = len(ids_row)
    if n == 0:
        return ''

    if positions is None:
        positions = np.flatnonzero(ids_row)

    # Build position->event type and original base mapping.
    events_by_pos = {}
    orig_base_by_pos = {}
    for pos in positions:
        v = ids_row[pos]
        if v in _IDS_DELETE_VALUES:
            events_by_pos[pos] = 'D'
            orig_base_by_pos[pos] = _IDS_DELETE_REVERSE[v].decode()
        elif v in _IDS_SUBSTITUTE_REVERSE:
            events_by_pos[pos] = 'S'
            orig_base_by_pos[pos] = _IDS_SUBSTITUTE_REVERSE[v].decode()

    if not events_by_pos:
        return str(n)

    md_parts = []
    cumulative_ref = 0
    last_was_event = False
    last_event_type = None
    processed = set()

    for pos in sorted(events_by_pos.keys()):
        if pos in processed:
            continue

        op_type = events_by_pos[pos]
        last_event_type = op_type

        if op_type == 'D':
            match_len = pos - cumulative_ref
            if match_len > 0:
                md_parts.append(str(match_len))
                last_was_event = False
            elif match_len == 0 and (last_was_event or not md_parts):
                md_parts.append('0')
                last_was_event = False

            # Collect consecutive D
            del_bases = orig_base_by_pos[pos]
            cumulative_ref = pos + 1
            processed.add(pos)
            next_pos = pos + 1
            while next_pos in events_by_pos and events_by_pos[next_pos] == 'D':
                del_bases += orig_base_by_pos[next_pos]
                cumulative_ref = next_pos + 1
                processed.add(next_pos)
                next_pos += 1

            md_parts.append('^' + del_bases)
            last_was_event = True

        elif op_type == 'S':
            match_len = pos - cumulative_ref
            if match_len > 0:
                md_parts.append(str(match_len))
                last_was_event = False
            elif match_len == 0 and (last_was_event or not md_parts):
                md_parts.append('0')
                last_was_event = False

            orig_base = orig_base_by_pos[pos]
            md_parts.append(orig_base)
            cumulative_ref = pos + 1
            last_was_event = True

        # I (ord('K')) does not appear in MD, skip

    # Output trailing match
    final_match = n - cumulative_ref
    if final_match > 0:
        md_parts.append(str(final_match))
    elif final_match == 0 and last_event_type in ('D', 'S'):
        md_parts.append('0')

    return ''.join(md_parts)


def _forward_lookup(mapping: dict[bytes, int]) -> np.ndarray:
    lookup = np.zeros(256, dtype=np.uint8)
    for base, code in mapping.items():
        lookup[base[0]] = code
    return lookup


_SUBSTITUTE_CODES = _forward_lookup(_IDS_SUBSTITUTE)
_DELETE_CODES = _forward_lookup(_IDS_DELETE)


def build_ids_table(references: np.ndarray, effective_edits: EffectiveEdits) -> np.ndarray:
    """Build the existing IDS representation from original bases and effective edits."""
    ids = np.zeros(references.shape, dtype=np.uint8)
    substitutions = effective_edits.substitutions
    sub_indices = (substitutions[:, 0], substitutions[:, 1])
    ids[sub_indices] = _SUBSTITUTE_CODES[references[sub_indices]]

    indels = effective_edits.indels
    insertions = indels[indels[:, 2] == INSERTION]
    ids[insertions[:, 0], insertions[:, 1]] = ord("K")

    deletions = indels[indels[:, 2] == DELETION]
    del_indices = (deletions[:, 0], deletions[:, 1])
    ids[del_indices] = _DELETE_CODES[references[del_indices]]
    return ids


def _edit_fields(ids_row: np.ndarray, positions: np.ndarray) -> str:
    cigar = _ids_table_to_cigar(ids_row, positions)
    md = _ids_table_to_md(ids_row, positions)
    return f"\t{cigar}\t{md}"


def write_annotations(
    first_read_id: int,
    ref_ids: np.ndarray,
    ids: np.ndarray | None,
    write_annotation_bytes: Callable[[bytearray], None],
    *,
    buffer_bytes: int,
) -> int:
    """Write two-column source rows or four-column edit rows and return their count."""
    buffer = bytearray()
    unedited_fields = None
    for row, ref_id in enumerate(ref_ids):
        read_id = first_read_id + row
        prefix = f"seq_{read_id}\tref_{int(ref_id) + 1}"
        if ids is not None:
            ids_row = ids[row]
            positions = np.flatnonzero(ids_row)
            if positions.size:
                prefix += _edit_fields(ids_row, positions)
            else:
                if unedited_fields is None:
                    unedited_fields = _edit_fields(ids_row, positions)
                prefix += unedited_fields
        buffer.extend(prefix.encode("ascii"))
        buffer.extend(b"\n")
        if len(buffer) >= buffer_bytes:
            write_annotation_bytes(buffer)
            buffer.clear()

    if buffer:
        write_annotation_bytes(buffer)
    return len(ref_ids)

"""Read-depth and positional IDS statistics from DNATerra's three TSV artifacts."""

import re
from pathlib import Path

import numpy as np

from src.io.settings import Settings

from .sequencing_statistics.errors import ErrorCounts
from .sequencing_statistics.read_depth import calculate_read_depth


_REFERENCE_ID = re.compile(r"ref_([1-9][0-9]*)")
_READ_ID = re.compile(r"seq_([1-9][0-9]*)")
_COPIES = re.compile(r"0|[1-9][0-9]*")
_CIGAR = re.compile(r"(?:[1-9][0-9]*[MID])+")
_CIGAR_OP = re.compile(r"([1-9][0-9]*)([MID])")
_MD = re.compile(r"[0-9]+(?:(?:[ACGT]|\^[ACGT]+)[0-9]+)*")
_MD_OP = re.compile(r"[0-9]+|\^[ACGT]+|[ACGT]")


def _rows(path: Path, columns: int):
    """Read the headerless, uncompressed TSV exported by the simulator."""
    with Path(path).open(encoding="ascii", newline="") as stream:
        for number, line in enumerate(stream, 1):
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != columns or not all(fields):
                raise ValueError(f"{path.name}:{number}: expected {columns} non-empty TSV fields")
            yield number, fields


def _reference_counts(path: Path) -> dict[str, int]:
    counts = {}
    for number, (reference, copies) in _rows(path, 2):
        if reference != f"ref_{number}" or not _COPIES.fullmatch(copies):
            raise ValueError(f"{path.name}:{number}: expected ref_{number} and a non-negative count")
        counts[reference] = int(copies)
    if not counts:
        raise ValueError(f"{path.name}: no reference counts")
    return counts


def _identifiers(read: str, reference: str, total: int, ref_total: int) -> tuple[int, int]:
    read_match = _READ_ID.fullmatch(read)
    ref_match = _REFERENCE_ID.fullmatch(reference)
    if read_match is None or ref_match is None:
        raise ValueError("expected simulator identifiers seq_N and ref_N")
    read_id = int(read_match[1])
    ref_id = int(ref_match[1])
    if read_id > total or ref_id > ref_total:
        raise ValueError(f"{read}/{reference} is outside the reference-count table")
    return read_id, ref_id


def _source_index(path: Path, ref_counts: dict[str, int], total: int) -> np.ndarray:
    # Prevent a bad reference-count table from allocating a larger index than the
    # source file can describe. Each valid source row uses at least 11 bytes.
    if total > path.stat().st_size // len(b"seq_1\tref_1"):
        raise ValueError("The ID mapping has fewer records than required by ref_count.tsv")
    source = np.zeros(total + 1, dtype=np.min_scalar_type(len(ref_counts)))
    copies_by_ref = np.zeros(len(ref_counts) + 1, dtype=np.int64)
    for number, (read, reference) in _rows(path, 2):
        try:
            read_id, ref_id = _identifiers(read, reference, total, len(ref_counts))
            if source[read_id]:
                raise ValueError(f"duplicate read {read}")
        except ValueError as error:
            raise ValueError(f"{path.name}:{number}: {error}") from error
        source[read_id] = ref_id
        copies_by_ref[ref_id] += 1
    for (reference, expected), copies in zip(ref_counts.items(), copies_by_ref[1:], strict=True):
        if copies != expected:
            raise ValueError(f"{path.name}: {reference} has {copies} IDs, expected {expected}")
    return source


def _decode(cigar: str, md: str) -> tuple[int, int, list, list, list]:
    if not _CIGAR.fullmatch(cigar) or not _MD.fullmatch(md):
        raise ValueError("expected DNATerra M/I/D CIGAR and canonical MD")
    reference_nt = query_nt = 0
    insertions = []
    deletions = []
    for length, op in _CIGAR_OP.findall(cigar):
        size = int(length)
        if op == "I":
            insertions.append((reference_nt, size))
            query_nt += size
            continue
        if op == "D":
            deletions.append((reference_nt, size))
        else:
            query_nt += size
        reference_nt += size

    if reference_nt == sum(size for _, size in deletions):
        raise ValueError("CIGAR must retain at least one paired reference base")
    md_nt = 0
    md_deletions = []
    substitutions = []
    for token in _MD_OP.findall(md):
        if token[0].isdigit():
            md_nt += int(token)
        elif token.startswith("^"):
            size = len(token) - 1
            md_deletions.append((md_nt, size))
            md_nt += size
        else:
            substitutions.append(md_nt)
            md_nt += 1
    if md_nt != reference_nt or deletions != md_deletions:
        raise ValueError("CIGAR and MD disagree on reference length or deletions")
    return reference_nt, query_nt, substitutions, insertions, deletions


def analyze_tsv(
    ref_count: Path,
    read_ids: Path,
    cigar_md: Path,
    *,
    depth_settings: Settings,
) -> tuple[dict, list[str]]:
    """Join all three artifacts and report statistics recoverable without sequences."""
    ref_counts = _reference_counts(ref_count)
    total = sum(ref_counts.values())
    source = _source_index(read_ids, ref_counts, total)
    query_nt = observed_reads = terminal_insertions = 0
    reference_length = None
    errors = ErrorCounts(0)
    for number, (read, reference, cigar, md) in _rows(cigar_md, 4):
        try:
            read_id, ref_id = _identifiers(read, reference, total, len(ref_counts))
            if source[read_id] != ref_id:
                raise ValueError(f"{read}/{reference} is duplicated or does not match the ID mapping")
            length, query_length, substitutions, insertions, deletions = _decode(cigar, md)
            if reference_length is None:
                reference_length = length
                errors = ErrorCounts(length)
            if length != reference_length:
                raise ValueError(f"CIGAR spans {length} nt, expected {reference_length} nt")
        except ValueError as error:
            raise ValueError(f"{cigar_md.name}:{number}: {error}") from error

        source[read_id] = 0
        observed_reads += 1
        query_nt += query_length
        for position in substitutions:
            errors.substitution_count[position] += 1
        for position, size in deletions:
            errors.deletion_count[position:position + size] += 1
        for position, size in insertions:
            if 0 < position < length:
                errors.insertion_count[position] += size
            else:
                terminal_insertions += size

    if observed_reads != total:
        raise ValueError(f"{cigar_md.name}: found tags for {observed_reads} reads, expected {total}")

    # Native simulator references and generated reads contain canonical bases.
    # Every reference position on a tagged read is paired or explicitly deleted.
    errors.coverage.fill(total)
    errors.paired_reference_count[:] = errors.coverage - errors.deletion_count
    errors.insertion_opportunity_count[1:] = total
    notes = [
        "Read IDs come from simulator ground truth. No read-alignment rate is measured.",
        "The TSVs do not contain full nucleotide sequences. Substitution and insertion identities "
        "and sequence-context bias are unavailable.",
    ]
    if terminal_insertions:
        notes.append(f"Excluded {terminal_insertions:,} terminal inserted nucleotides from positional rates.")
    if not observed_reads:
        notes.append("The input contains no reads. Reference length and positional rates are unavailable.")
    return {
        "read_depth": calculate_read_depth(ref_counts, len(ref_counts), depth_settings=depth_settings),
        "position_error": errors.position_rates(),
        "summary": {
            "total_reads": total,
            "mapped_reads": total,
            "primary_mapped_reads": total,
            "analysed_primary_reads": observed_reads,
            "excluded_nonprimary_mapped_reads": 0,
            "mapping_rate": None,
            "total_bases_all": query_nt,
            "total_bases_mapped": query_nt,
            "seq_length": reference_length,
            **errors.totals(),
        },
    }, notes

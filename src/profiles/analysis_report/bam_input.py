"""Analyse BAM without requiring a separate reference FASTA."""

import re

import pysam

from .sequencing_statistics.errors import ErrorCounts
from .sequencing_statistics.read_depth import calculate_read_depth

_PAIRED = (0, 7, 8)  # M, =, X
_MD_PATTERN = re.compile(rb"[0-9]+(?:(?:[A-Z]|\^[A-Z]+)[0-9]+)*")
_MD_TOKEN = re.compile(rb"[0-9]+|\^[A-Z]+|[A-Z]")
_CANONICAL = b"ACGT"
_QUERY_EVIDENCE = bytes(base if base in _CANONICAL else 0 for base in range(256))


def _usable_primary(record):
    return (
        not (record.is_unmapped or record.is_secondary or record.is_supplementary)
        and record.reference_id >= 0
        and record.reference_start >= 0
        and bool(record.query_sequence)
        and bool(record.cigartuples)
    )


def _has_reference_evidence(record):
    return record.has_tag("MD") or all(op not in (0, 2, 8) for op, _ in record.cigartuples)


def _reference_blocks(record):
    """Reconstruct only reference coordinates described by this alignment."""
    query = record.query_sequence.upper().encode("ascii")
    query_pos = 0
    reference_pos = record.reference_start
    evidence = bytearray()
    blocks = []
    for op, length in record.cigartuples:
        if op not in range(9) or length < 1:
            raise ValueError("Unsupported CIGAR operation")
        if op in _PAIRED or op == 2:  # a deletion carries bases in the MD tag
            block_start = len(evidence)
            if op == 2:
                evidence.extend(b"-" * length)
            else:
                evidence.extend(query[query_pos:query_pos + length].translate(_QUERY_EVIDENCE))
                query_pos += length
            blocks.append((reference_pos, block_start, length))
            reference_pos += length
        elif op in (1, 4):  # insertion or soft clipping
            query_pos += length
        elif op == 3:  # skipped reference region has no MD evidence
            reference_pos += length
        # H and P consume neither read nor reference.
    if query_pos != len(query):
        raise ValueError("CIGAR length disagrees with BAM SEQ length")

    if record.has_tag("MD"):
        _apply_md(evidence, record.get_tag("MD"))

    for position, start, length in blocks:
        yield position, evidence[start:start + length]


def _apply_md(evidence, md):
    if not isinstance(md, str):
        raise ValueError("MD must be a string tag")
    tag = md.upper().encode("ascii")
    if not _MD_PATTERN.fullmatch(tag):
        raise ValueError("Malformed MD tag")

    offset = 0
    for token in _MD_TOKEN.findall(tag):
        if token.isdigit():
            stop = offset + int(token)
            if stop > len(evidence) or b"-" in evidence[offset:stop]:
                raise ValueError("MD match run disagrees with CIGAR")
            offset = stop
        elif token.startswith(b"^"):
            deleted = token[1:]
            stop = offset + len(deleted)
            if evidence[offset:stop] != b"-" * len(deleted):
                raise ValueError("MD deletion disagrees with CIGAR")
            evidence[offset:stop] = deleted
            offset = stop
        else:
            if offset >= len(evidence) or evidence[offset] == ord("-"):
                raise ValueError("MD substitution disagrees with CIGAR")
            evidence[offset] = token[0]
            offset += 1
    if offset != len(evidence):
        raise ValueError("MD length disagrees with CIGAR")


def _merge_reference(reference, start, evidence):
    stop = start + len(evidence)
    previous = reference[start:stop]
    if previous == evidence:
        return
    if not any(previous):
        reference[start:stop] = evidence
        return
    for position, (old, observed) in enumerate(zip(previous, evidence, strict=True), start):
        if observed:
            if old and old != observed:
                raise ValueError(f"Conflicting BAM reference bases at position {position + 1}")
            reference[position] = observed


def _read_bam_only(bam):
    """Collect BAM counts and reconstruct reference evidence across primary reads."""
    with pysam.AlignmentFile(str(bam), "rb", check_sq=False) as source:
        if not source.is_bam:
            raise ValueError("BAM input requires a binary BAM file")
        lengths = dict(zip(source.references, source.lengths, strict=True))
        if not lengths or len(lengths) != source.nreferences or min(lengths.values()) < 1:
            raise ValueError("BAM must contain a valid @SQ reference dictionary")
        counts = dict.fromkeys(lengths, 0)
        reconstructed = {}
        totals = dict.fromkeys((
            "total_reads", "mapped_reads", "primary_mapped_reads", "analysed_primary_reads",
            "total_bases_all", "total_bases_mapped", "reads_without_reference_evidence",
        ), 0)
        for read in source.fetch(until_eof=True):
            totals["total_reads"] += 1
            totals["total_bases_all"] += read.query_length
            if read.is_unmapped:
                continue
            totals["mapped_reads"] += 1
            if read.is_secondary or read.is_supplementary:
                continue
            totals["primary_mapped_reads"] += 1
            if not _usable_primary(read):
                continue

            name = read.reference_name
            length = lengths[name]
            if read.reference_end is None or read.reference_end > length:
                raise ValueError(f"Alignment {read.query_name} extends beyond @SQ length for {name}")
            counts[name] += 1
            totals["analysed_primary_reads"] += 1
            totals["total_bases_mapped"] += read.query_length
            if not _has_reference_evidence(read):
                totals["reads_without_reference_evidence"] += 1
                continue

            reference = reconstructed.get(name)
            if reference is None:
                reference = reconstructed[name] = bytearray(length)
            try:
                for position, evidence in _reference_blocks(read):
                    _merge_reference(reference, position, evidence)
            except (UnicodeError, ValueError) as error:
                raise ValueError(f"Invalid BAM evidence for {read.query_name} on {name}: {error}") from error

    known = sum(
        sum(sequence.count(base) for base in _CANONICAL)
        for sequence in reconstructed.values()
    )
    references = {name: sequence.decode("ascii") for name, sequence in reconstructed.items()}
    return lengths, counts, references, totals, known


def analyze_bam_only(bam, *, depth_settings):
    """Return the shared statistics, report notes, and IDS availability."""
    lengths, counts, references, totals, known = _read_bam_only(bam)
    errors = ErrorCounts(max(lengths.values()))
    if references:
        with pysam.AlignmentFile(str(bam), "rb") as source:
            for read in source.fetch(until_eof=True):
                if _usable_primary(read) and _has_reference_evidence(read):
                    errors.observe(references[read.reference_name], read.query_sequence,
                                   read.reference_start, read.cigartuples)

    notes = [
        "Read depth and dropout use the references listed in the BAM @SQ header.",
        f"The BAM recovered A/C/G/T at {known:,} of {sum(lengths.values()):,} reference positions. "
        "Context statistics use positions with all required reference bases available.",
    ]
    skipped = totals["reads_without_reference_evidence"]
    if skipped:
        notes.append(f"{skipped:,} primary alignments lack MD and need it to infer reference bases. "
                     "Those alignments contribute to read depth only.")
    totals["excluded_nonprimary_mapped_reads"] = totals["mapped_reads"] - totals["primary_mapped_reads"]
    totals["mapping_rate"] = 100 * totals["mapped_reads"] / totals["total_reads"] if totals["total_reads"] else 0
    totals["seq_length"] = max(lengths.values())
    totals.update(errors.totals())
    has_errors = bool(totals["observable_reference_count"])
    if not has_errors:
        notes.append("Error statistics are unavailable because no canonical reference observations were recovered.")
    return {
        "read_depth": calculate_read_depth(counts, len(lengths), depth_settings=depth_settings),
        "position_error": errors.position_rates(),
        "error_bias": errors.base_counts(),
        "summary": totals,
        "error_bias_kmer": errors.kmer_summary(),
    }, notes, has_errors

"""Trim exact assay primers near read ends without disrupting FASTQ pairs."""

from collections import Counter
from contextlib import ExitStack
import gzip
from itertools import zip_longest
from pathlib import Path

from .inputs import PrimerTrim, open_sequence


_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def _reverse_complement(sequence: str) -> str:
    return sequence.translate(_COMPLEMENT)[::-1]


def _end_match(sequence: str, motifs: tuple[str, str], overhang: int, *, five_prime: bool):
    """Return the orientation and clip index, and flag multiple exact matches."""
    match = None
    for orientation, motif in enumerate(motifs):
        if five_prime:
            start, stop = 0, len(motif) + overhang
        else:
            start, stop = max(0, len(sequence) - len(motif) - overhang), len(sequence)
        position = sequence.find(motif, start, stop)
        if position < 0:
            continue
        if match is not None or sequence.find(motif, position + 1, stop) >= 0:
            return None, True
        clip_index = position + len(motif) if five_prime else position
        match = orientation, clip_index
    return match, False


def _clip(sequence: str, left_motifs: tuple[str, str], right_motifs: tuple[str, str],
          trim: PrimerTrim) -> tuple[int, int, str]:
    upper = sequence.upper()
    left, left_ambiguous = _end_match(
        upper, left_motifs, trim.max_5prime_overhang, five_prime=True
    )
    right, right_ambiguous = _end_match(
        upper, right_motifs, trim.max_3prime_overhang, five_prime=False
    )
    if left_ambiguous or right_ambiguous:
        return 0, len(sequence), "ambiguous"
    if left is not None and right is not None:
        if left[0] == right[0] and left[1] <= right[1]:
            return left[1], right[1], "both_ends"
        return 0, len(sequence), "ambiguous"
    if left is not None:
        return left[1], len(sequence), "one_end"
    if right is not None:
        return 0, right[1], "one_end"
    return 0, len(sequence), "unmatched"


def _fastq_records(stream, path: Path):
    for number, header in enumerate(stream, 1):
        sequence = stream.readline().rstrip("\r\n")
        separator = stream.readline()
        quality_line = stream.readline()
        quality = quality_line.rstrip("\r\n")
        if (not header.startswith("@") or not header[1:].strip() or
                not separator.startswith("+") or not quality_line or len(sequence) != len(quality)):
            raise ValueError(f"Invalid FASTQ record {number:,} in {path}")
        yield header, sequence, separator, quality


def _pair_name(header: str, mate: int) -> str:
    return header.split(maxsplit=1)[0].removesuffix(f"/{mate}")


def trim_reads(reads: tuple[Path, ...], directory: Path, trim: PrimerTrim) -> tuple[tuple[Path, ...], dict]:
    """Write synchronized trimmed FASTQ files and count read-level decisions."""
    outputs = tuple(directory / f"trimmed_{mate}.fastq.gz" for mate in range(1, len(reads) + 1))
    left_motifs = trim.reference_5prime, _reverse_complement(trim.reference_3prime)
    right_motifs = trim.reference_3prime, _reverse_complement(trim.reference_5prime)
    counts = [Counter(both_ends=0, one_end=0, unmatched=0, ambiguous=0, empty=0) for _ in reads]
    paired = len(reads) == 2
    records_in = records_out = 0

    with ExitStack() as stack:
        readers = [_fastq_records(stack.enter_context(open_sequence(path)), path) for path in reads]
        writers = [stack.enter_context(gzip.open(path, "wt", compresslevel=1, encoding="utf-8"))
                   for path in outputs]
        for records in zip_longest(*readers):
            records_in += 1
            if paired and (None in records or
                           _pair_name(records[0][0], 1) != _pair_name(records[1][0], 2)):
                raise ValueError(f"Primer trimming found inconsistent mates at FASTQ pair {records_in:,}")

            clipped = []
            for record, mate_counts in zip(records, counts, strict=True):
                header, sequence, separator, quality = record
                start, stop, status = _clip(sequence, left_motifs, right_motifs, trim)
                mate_counts[status] += 1
                mate_counts["empty"] += start == stop
                clipped.append((header, sequence[start:stop], separator, quality[start:stop]))
            if any(not record[1] for record in clipped):
                continue
            for writer, (header, sequence, separator, quality) in zip(writers, clipped, strict=True):
                writer.write(f"{header}{sequence}\n{separator}{quality}\n")
            records_out += 1

    return outputs, {
        "unit": "read_pairs" if paired else "reads",
        "input_records": records_in,
        "output_records": records_out,
        "discarded_empty_records": records_in - records_out,
        "per_mate": {f"R{mate}": dict(values) for mate, values in enumerate(counts, 1)},
    }

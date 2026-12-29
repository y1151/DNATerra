"""Read a reference library and assemble statistics from a single BAM pass."""

import pysam

from src.io.settings import Settings

from .errors import ErrorCounts
from .read_depth import calculate_read_depth


def _load_references(ref_fasta):
    if not ref_fasta:
        return {}
    with pysam.FastaFile(ref_fasta) as fasta:
        return {name: fasta.fetch(name).upper() for name in fasta.references}


class _BamStatistics:
    """Collect BAM totals and forward aligned reads to the error counters."""

    def __init__(self, references):
        self.references = references
        self.seq_length = max(map(len, references.values()), default=0)
        self.ref_read_counts = dict.fromkeys(references, 0)
        self.total_reads = 0
        self.mapped_reads = 0
        self.primary_mapped_reads = 0
        self.analysed_primary_reads = 0
        self.total_bases_all = 0
        self.total_bases_mapped = 0
        self.errors = ErrorCounts(self.seq_length)

    def observe(self, read, bam):
        self.total_reads += 1
        self.total_bases_all += read.query_length or len(read.query_sequence or "")

        if read.is_unmapped:
            return
        self.mapped_reads += 1
        if read.is_secondary or read.is_supplementary:
            return
        self.primary_mapped_reads += 1
        if read.reference_id < 0:
            return

        ref_name = bam.get_reference_name(read.reference_id)
        ref_seq = self.references.get(ref_name)
        if ref_seq is None:
            return

        read_seq = read.query_sequence
        if not read_seq or read.reference_start < 0 or not read.cigartuples:
            return

        self.analysed_primary_reads += 1
        self.total_bases_mapped += len(read_seq)
        self.ref_read_counts[ref_name] += 1
        self.errors.observe(ref_seq, read_seq, read.reference_start, read.cigartuples)

    def summarize(self, *, depth_settings: Settings):
        return {
            "read_depth": calculate_read_depth(
                self.ref_read_counts, len(self.references) or None, depth_settings=depth_settings
            ),
            "position_error": self.errors.position_rates(),
            "error_bias": self.errors.base_counts(),
            "summary": self.summary_totals(),
            "error_bias_kmer": self.errors.kmer_summary(),
        }

    def summary_totals(self):
        return {
            'total_reads': self.total_reads,
            'mapped_reads': self.mapped_reads,
            'primary_mapped_reads': self.primary_mapped_reads,
            'analysed_primary_reads': self.analysed_primary_reads,
            'excluded_nonprimary_mapped_reads': self.mapped_reads - self.primary_mapped_reads,
            'mapping_rate': 100.0 * self.mapped_reads / self.total_reads if self.total_reads > 0 else 0,
            'total_bases_all': self.total_bases_all,
            'total_bases_mapped': self.total_bases_mapped,
            'seq_length': self.seq_length,
            **self.errors.totals(),
        }


def analyze_bam(bam_file: str, ref_fasta: str, *, depth_settings: Settings) -> dict:
    """Collect read depth, error rates and error bias from an alignment."""
    statistics = _BamStatistics(_load_references(ref_fasta))
    with pysam.AlignmentFile(bam_file, "rb") as bam:
        for read in bam:
            statistics.observe(read, bam)
    return statistics.summarize(depth_settings=depth_settings)

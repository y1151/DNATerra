"""Per-position and single-base statistics from canonical CIGAR events."""

import numpy as np

from .alignment_events import (
    AlignmentEvents, ReferenceContext, add_counts, add_opportunities, observe_alignment, reference_context,
)
from .kmer import KmerErrorCounts


class ErrorCounts:
    """Collect position and context statistics from the same read observations."""

    def __init__(self, seq_length):
        self.coverage = np.zeros(seq_length, dtype=np.int64)
        self.paired_reference_count = np.zeros(seq_length, dtype=np.int64)
        self.insertion_opportunity_count = np.zeros(seq_length, dtype=np.int64)
        self.substitution_count = np.zeros(seq_length, dtype=np.int64)
        self.insertion_count = np.zeros(seq_length, dtype=np.int64)
        self.deletion_count = np.zeros(seq_length, dtype=np.int64)

        self.sub_mat = np.zeros((4, 4), dtype=np.int64)
        self.ins_mat = np.zeros(4, dtype=np.int64)
        self.del_mat = np.zeros(4, dtype=np.int64)
        self.substitution_opportunities = np.zeros(4, dtype=np.int64)
        self.deletion_opportunities = np.zeros(4, dtype=np.int64)
        self._kmer = KmerErrorCounts()

        # The workflow BAM is sorted. Flush opportunities once per reference,
        # so the read loop only updates local positions and observed edits.
        self._active_reference = None
        self._reference_paired = np.zeros(seq_length, dtype=np.int64)
        self._reference_observable = np.zeros(seq_length, dtype=np.int64)
        self._reference_gaps = np.zeros(seq_length, dtype=np.int64)

    def _flush_reference_opportunities(self):
        reference = self._active_reference
        if reference is None:
            return

        stop = reference.bases.size
        paired = self._reference_paired[:stop]
        observable = self._reference_observable[:stop]
        gaps = self._reference_gaps[:stop]
        add_opportunities(self.substitution_opportunities, reference.bases, paired)
        add_opportunities(self.deletion_opportunities, reference.bases, observable)
        self._kmer.add_opportunities(reference, paired, observable, gaps)
        paired.fill(0)
        observable.fill(0)
        gaps.fill(0)
        self._active_reference = None

    def observe(self, ref_seq, read_seq, ref_start, cigar_tuples, md_tag=None):
        """Accumulate counts from the reference, query, and CIGAR."""
        if not cigar_tuples:
            return
        reference = reference_context(ref_seq)
        events = observe_alignment(reference, read_seq, ref_start, cigar_tuples)
        self.observe_events(reference, events)

    def observe_events(self, reference: ReferenceContext, events: AlignmentEvents):
        """Accumulate an alignment already parsed against the supplied reference."""
        if events.start == events.stop:
            return

        if self._active_reference is not reference:
            self._flush_reference_opportunities()
            self._active_reference = reference

        positions = slice(events.start, events.stop)
        gaps = slice(events.start + 1, events.stop)
        self.paired_reference_count[positions] += events.paired
        self.coverage[positions] += events.observable
        self.insertion_opportunity_count[gaps] += events.observable_gaps
        self.substitution_count[positions] += events.substituted
        self.deletion_count[positions] += events.deleted

        self._reference_paired[positions] += events.paired
        self._reference_observable[positions] += events.observable
        self._reference_gaps[gaps] += events.observable_gaps

        substitutions = np.flatnonzero(events.substituted)
        deletions = np.flatnonzero(events.deleted)
        if substitutions.size:
            ref_codes = events.reference_bases[substitutions]
            read_codes = events.query_at_reference[substitutions]
            add_counts(self.sub_mat, 4 * ref_codes + read_codes)
        if deletions.size:
            add_counts(self.del_mat, events.reference_bases[deletions])
        for position, bases in events.insertions:
            self.insertion_count[position] += bases.size
            add_counts(self.ins_mat, bases)

        self._kmer.observe(reference, events, substitutions, deletions)

    def position_rates(self):
        """Return nucleotide edit rates and their observable reference exposure."""
        observed = self.coverage > 0

        def rate(count):
            return np.divide(count, self.coverage, out=np.full(self.coverage.shape, np.nan),
                             where=observed)

        total = self.substitution_count + self.insertion_count + self.deletion_count
        return {
            'total_error_rate': rate(total),
            'substitution_rate': rate(self.substitution_count),
            'insertion_rate': rate(self.insertion_count),
            'deletion_rate': rate(self.deletion_count),
            'coverage': self.coverage,
            'paired_reference_count': self.paired_reference_count,
            'observable_reference_count': self.coverage,
            'insertion_opportunity_count': self.insertion_opportunity_count,
            'substitution_count': self.substitution_count,
            'insertion_count': self.insertion_count,
            'deletion_count': self.deletion_count,
        }

    def base_counts(self):
        """Return single-base counts and their event-specific opportunities."""
        self._flush_reference_opportunities()
        return {
            'substitution': self.sub_mat,
            'insertion': self.ins_mat,
            'deletion': self.del_mat,
            'substitution_opportunities': self.substitution_opportunities,
            'insertion_opportunities': int(self.insertion_opportunity_count.sum()),
            'deletion_opportunities': self.deletion_opportunities,
        }

    def totals(self):
        """Summarize global edit densities per observable reference nucleotide."""
        sub_total = int(self.substitution_count.sum())
        ins_total = int(self.insertion_count.sum())
        del_total = int(self.deletion_count.sum())
        total_errors = sub_total + ins_total + del_total
        total_bases = int(self.coverage.sum())

        def rate(count):
            return count / total_bases if total_bases else np.nan

        return {
            'sub_total': sub_total,
            'ins_total': ins_total,
            'del_total': del_total,
            'total_errors': total_errors,
            'total_bases': total_bases,
            'paired_reference_count': int(self.paired_reference_count.sum()),
            'observable_reference_count': total_bases,
            'insertion_opportunity_count': int(self.insertion_opportunity_count.sum()),
            'overall_error_rate': rate(total_errors),
            'sub_error_rate': rate(sub_total),
            'ins_error_rate': rate(ins_total),
            'del_error_rate': rate(del_total),
        }

    def kmer_summary(self):
        self._flush_reference_opportunities()
        return self._kmer.summarize()

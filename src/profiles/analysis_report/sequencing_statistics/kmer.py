"""Context-specific event counts, opportunities, and conditional composition."""

import numpy as np

from .alignment_events import AlignmentEvents, ReferenceContext, add_counts, add_opportunities


DELETION_CONTEXT_LAYOUT = "upstream3_deleted_following"


def conditional_composition(counts: np.ndarray) -> np.ndarray:
    """Normalize observed event counts in each row, leaving empty rows at zero."""
    totals = counts.sum(axis=-1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros(counts.shape, dtype=np.float64),
                     where=totals > 0)


class KmerErrorCounts:
    """Collect context counts from already accepted alignment events."""

    def __init__(self):
        # Last two axes are reference/read, preceding/inserted, and deleted/following.
        self.kmer_sub_counts = np.zeros((64, 4, 4), dtype=np.int64)
        self.kmer_ins_counts = np.zeros((64, 4, 4), dtype=np.int64)
        self.kmer_del_counts = np.zeros((64, 4, 4), dtype=np.int64)
        self.substitution_opportunities = np.zeros((64, 4), dtype=np.int64)
        self.insertion_opportunities = np.zeros((64, 4), dtype=np.int64)
        self.deletion_opportunities = np.zeros((64, 4, 4), dtype=np.int64)

    def add_opportunities(self, reference: ReferenceContext, paired: np.ndarray,
                          observable: np.ndarray, gaps: np.ndarray) -> None:
        add_opportunities(self.substitution_opportunities, reference.left_four, paired)
        add_opportunities(self.deletion_opportunities, reference.deletion_context, observable)
        add_opportunities(self.insertion_opportunities, reference.left_four[:-1], gaps[1:])

    def observe(self, reference: ReferenceContext, events: AlignmentEvents,
                substitutions: np.ndarray, deletions: np.ndarray) -> None:
        if substitutions.size:
            contexts = reference.left_four[events.start + substitutions]
            valid = contexts >= 0
            calls = events.query_at_reference[substitutions[valid]]
            add_counts(self.kmer_sub_counts, 4 * contexts[valid] + calls)
        if deletions.size:
            contexts = reference.deletion_context[events.start + deletions]
            add_counts(self.kmer_del_counts, contexts[contexts >= 0])
        for position, bases in events.insertions:
            context = reference.left_four[position - 1]
            if context >= 0:
                add_counts(self.kmer_ins_counts, 4 * context + bases.astype(np.int16))

    def summarize(self):
        return {
            'substitution_counts': self.kmer_sub_counts,
            'substitution_probs': conditional_composition(self.kmer_sub_counts),
            'substitution_opportunities': self.substitution_opportunities,
            'insertion_counts': self.kmer_ins_counts,
            'insertion_probs': conditional_composition(self.kmer_ins_counts),
            'insertion_opportunities': self.insertion_opportunities,
            'deletion_counts': self.kmer_del_counts,
            'deletion_probs': conditional_composition(self.kmer_del_counts),
            'deletion_opportunities': self.deletion_opportunities,
        }

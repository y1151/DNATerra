"""Check insertion coordinates in the common event model."""

from io import BytesIO
from types import SimpleNamespace
import unittest

import numpy as np

from src.generation.edits import INSERTION, apply_and_write_batch, compile_effective_edits
from src.generation.sampling import sample_chunk_events
from src.model.position_rates import compile_position_rates


class PositionRateTests(unittest.TestCase):
    def test_one_base_reference_keeps_the_leading_insertion_gap(self):
        zeros = np.zeros(2)
        observed_insertions = np.array([0.2, 0.8])
        columns = (zeros, observed_insertions, zeros)

        totals, _ = compile_position_rates("toy", columns, observed_insertions, 1, None)
        np.testing.assert_array_equal(totals, [0.2])

        totals, types = compile_position_rates(
            "toy", columns, observed_insertions, 1, (0.0, 1.0, 0.0),
        )
        np.testing.assert_array_equal(totals, [1.0])
        profile = SimpleNamespace(
            profile_id="toy",
            seq_length=1,
            type_cdf=types,
            use_kmer=True,
            insertion_cdf=np.array([0.0, 1.0, 1.0, 1.0]),
        )
        references = np.array([[ord("A")]], dtype=np.uint8)
        sampled = sample_chunk_events(
            references, np.array([1]), profile, rng=np.random.default_rng(4),
        )
        explicit = np.array([[0, 0, INSERTION, ord("T")]])
        np.testing.assert_array_equal(sampled.events, explicit)
        self.assertEqual(sampled.kmer_fallback_insertions, 0)

        for events in (sampled.events, explicit):
            fasta = BytesIO()
            counts = apply_and_write_batch(
                references, compile_effective_edits(references, events), 1, fasta.write,
                buffer_bytes=1024,
            )
            self.assertEqual(fasta.getvalue(), b">seq_1\nTA\n")
            self.assertEqual((counts.reads, counts.bases, counts.insertions), (1, 2, 1))

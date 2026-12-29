"""Exercise explicit event indexing at chunk boundaries and source lines."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.generation.edits import validate_event_batch
from src.generation.explicit_events import ExplicitEventSource, index_events_by_chunk
from src.io.reference import scan_reference
from src.planning.partition_processing_range import build_sparse_chunk_plan


class ExplicitEventIndexTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        fasta = self.root / "reference.fasta"
        fasta.write_text(">ref_1\nACGTAC\n")
        self.reference = scan_reference(fasta, 1)
        self.plan = build_sparse_chunk_plan([(0, 6)], 2, self.root)
        self.events = self.root / "events.tsv"

    def write_events(self, rows):
        self.events.write_text("read_id\tposition\ttype\tbase\n" + rows)

    def test_checks_one_batch_per_nonempty_chunk(self):
        self.write_events(
            "1\t4\tD\t.\n"
            "1\t0\tI\tT\n"
            "2\t1\tS\tA\n"
            "5\t5\tS\tG\n"
            "6\t3\tI\tC\n"
        )
        with patch("src.generation.explicit_events.validate_event_batch", wraps=validate_event_batch) as validate:
            index = index_events_by_chunk(self.plan, self.reference, self.events, self.root)
        self.assertEqual([len(call.args[0]) for call in validate.call_args_list], [3, 2])
        source = ExplicitEventSource(index)
        chunks = [source.events_for_chunk(task, None, None).events for task in self.plan.iter_tasks()]
        for actual, expected in zip(chunks, (
            [(0, 4, 2, 0), (0, 0, 1, ord("T")), (1, 1, 0, ord("A"))],
            [],
            [(0, 5, 0, ord("G")), (1, 3, 1, ord("C"))],
        ), strict=True):
            np.testing.assert_array_equal(actual, np.asarray(expected, dtype=np.int64).reshape(-1, 4))

    def test_reports_lines_of_offending_read_inside_chunk(self):
        self.write_events(
            "1\t0\tI\tT\n"
            "2\t3\tD\t.\n"
            "\n"
            "2\t3\tS\tA\n"
        )
        with self.assertRaisesRegex(ValueError, r"events\.tsv:3-5: read_id 2: Conflicting edits"):
            index_events_by_chunk(self.plan, self.reference, self.events, self.root)


if __name__ == "__main__":
    unittest.main()

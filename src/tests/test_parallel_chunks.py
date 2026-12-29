import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.planning import parallel_chunks
from src.planning.partition_processing_range import build_sparse_chunk_plan


class DensePlanTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def assert_compatible(self, counts, block_size, *, tile_refs=3, processes=1):
        counts = np.asarray(counts)
        if counts.size:
            values = np.memmap(self.directory / "copy.bin", mode="w+", dtype=counts.dtype,
                               shape=counts.shape)
            values[:] = counts
            values.flush()
        else:
            values = counts
        expected = build_sparse_chunk_plan(enumerate(values), block_size, self.directory)
        layout = parallel_chunks.prepare_dense_plan(
            values, block_size, self.directory, tile_refs=tile_refs,
        )
        layout = json.loads(json.dumps(layout))
        parallel_chunks.encode_dense_tiles(layout, layout["tasks"][::-1], workers=processes)
        actual = parallel_chunks.finish_dense_plan(layout)
        self.assertEqual(actual.total_reads, expected.total_reads)
        self.assertEqual(actual.n_chunks, expected.n_chunks)
        self.assertEqual(actual.chunks_path.read_bytes(), expected.chunks_path.read_bytes())
        self.assertEqual(actual.ranges_path.read_bytes(), expected.ranges_path.read_bytes())
        self.assertFalse(Path(layout["chunk_ends_path"]).exists())
        self.assertFalse(Path(layout["completed_tiles_path"]).exists())

    def test_processes_preserve_interleaved_zeros_and_chunk_boundary(self):
        rng = np.random.default_rng(341)
        counts = rng.integers(0, 90, size=413, dtype=np.uint64)
        counts[::4] = 0
        counts[3] = 300
        self.assert_compatible(counts, 7, tile_refs=23, processes=4)

    def test_empty_and_all_dropout(self):
        for counts in (np.empty(0, dtype=np.uint64), np.zeros(10, dtype=np.uint64)):
            self.assert_compatible(counts, 17)

    def test_uint64_count_edges(self):
        limit = int(np.iinfo(np.int64).max)
        self.assert_compatible(np.array([0, limit - 1, 1, 0], dtype=np.uint64), limit - 2,
                               tile_refs=2)

    def test_signed_count_edges_and_multiple_row_batches(self):
        with patch.object(parallel_chunks, "_ROW_BATCH", 8):
            self.assert_compatible(np.array([0, 45, 2, 0, 3, 18, 0], dtype=np.int16), 1)

    def test_negative_overflow_and_incomplete_writes_rejected(self):
        values = np.memmap(self.directory / "invalid.bin", mode="w+", dtype=np.int64, shape=(4,))
        values[:] = [2, -1, 3, 0]
        with self.assertRaises(ValueError):
            parallel_chunks.prepare_dense_plan(values, 3, self.directory)
        values[:] = [np.iinfo(np.int64).max, 1, 0, 0]
        with self.assertRaises(ValueError):
            parallel_chunks.prepare_dense_plan(values, 3, self.directory)
        values[:] = [np.iinfo(np.int64).max] * 3 + [0]
        with self.assertRaises(ValueError):
            parallel_chunks.prepare_dense_plan(values, 3, self.directory)
        values[:] = [2, 1, 3, 0]
        layout = parallel_chunks.prepare_dense_plan(values, 3, self.directory, tile_refs=2)
        with self.assertRaisesRegex(ValueError, "did not finish"):
            parallel_chunks.finish_dense_plan(layout)
        for tile in layout["tasks"]:
            parallel_chunks.write_dense_tile(layout, tile)
        plan = parallel_chunks.finish_dense_plan(layout)
        self.assertEqual(plan.total_reads, 6)

    def test_local_planner_matches_sparse_plan_with_multiple_tiles(self):
        size = 2 * parallel_chunks._TILE_REFS + 1
        values = np.memmap(self.directory / "local.bin", mode="w+", dtype=np.uint64, shape=(size,))
        positions = (0, parallel_chunks._TILE_REFS, size - 1)
        counts = (5, 13, 7)
        values[list(positions)] = counts
        values.flush()
        expected = build_sparse_chunk_plan(zip(positions, counts), 11, self.directory)
        actual = parallel_chunks.build_dense_chunk_plan(values, 11, self.directory, workers=2)
        self.assertEqual(actual.chunks_path.read_bytes(), expected.chunks_path.read_bytes())
        self.assertEqual(actual.ranges_path.read_bytes(), expected.ranges_path.read_bytes())

    def test_memmap_nonzero_source_offset(self):
        values = np.memmap(self.directory / "offset.bin", mode="w+", dtype=np.uint64, shape=(8,))
        values[:] = [100, 100, 2, 5, 0, 7, 0, 100]
        values.flush()
        section = values[2:-1]
        expected = build_sparse_chunk_plan(enumerate(section), 4, self.directory)
        layout = parallel_chunks.prepare_dense_plan(section, 4, self.directory, tile_refs=2)
        for tile in layout["tasks"]:
            parallel_chunks.write_dense_tile(layout, tile)
        actual = parallel_chunks.finish_dense_plan(layout)
        self.assertEqual(actual.chunks_path.read_bytes(), expected.chunks_path.read_bytes())
        self.assertEqual(actual.ranges_path.read_bytes(), expected.ranges_path.read_bytes())


if __name__ == "__main__":
    unittest.main()


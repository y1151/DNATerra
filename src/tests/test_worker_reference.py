"""Regression checks for worker-owned FASTA streams."""

import errno
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.generation.chunk import _assemble_reference_reads
from src.io.parameters import ExplicitSpec, OutputOptions, RunSpec
from src.io.reference import ReferenceReader, scan_reference
from src.mode.simple_mode import run_simple
from src.planning.partition_processing_range import ChunkTask


WRAPPED = (
    b">r1 first reference\r\naCgTa\r\ncgT\r\n"
    b">second\nAGAGAGAG\n"
    b">record three has a long header\nTT\nCCGG\nAA\n"
    b">r4\r\nTGCATGCA\r\n"
    b">r5\nGGGGCCCC\n"
    b">last mixed case\ncCcC\ngggg"
)


def artifact_bytes(output):
    artifacts = output / "artifacts"
    return {p.relative_to(artifacts): p.read_bytes()
            for p in artifacts.rglob("*") if p.is_file()}


class WorkerReferenceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.fasta = self.root / "reference.fasta"
        self.copies = self.root / "copies.tsv"
        self.events = self.root / "events.tsv"

    def test_worker_local_reader_can_skip_and_revisit_wrapped_records(self):
        self.fasta.write_bytes(WRAPPED)
        ref = scan_reference(self.fasta, 6)
        self.assertEqual(ref.n_records, 6)
        self.assertEqual(ref.seq_length, 8)
        with ReferenceReader(ref) as reader:
            self.assertEqual(reader.read_bases(0), b"ACGTACGT")
            self.assertEqual(reader.read_bases(3), b"TGCATGCA")
            self.assertEqual(reader.read_bases(5), b"CCCCGGGG")
            self.assertEqual(reader.read_bases(5), b"CCCCGGGG")
            self.assertEqual(reader.read_bases(2), b"TTCCGGAA")
            self.assertEqual(reader.read_bases(5), b"CCCCGGGG")

    def test_position_starts_and_rewinds_at_the_same_record(self):
        self.fasta.write_bytes(WRAPPED)
        reference = scan_reference(self.fasta, 6)
        position = ReferenceReader.locate(reference, 3)
        self.assertEqual((position.ref_id, position.byte_offset), (3, WRAPPED.index(b">r4")))
        with ReferenceReader(reference, position) as reader:
            with patch.object(reader, "_seek_reference", side_effect=AssertionError("unexpected rescan")):
                self.assertEqual(reader.read_bases(3), b"TGCATGCA")
                self.assertEqual(reader.read_bases(4), b"GGGGCCCC")
                self.assertEqual(reader.read_bases(3), b"TGCATGCA")
                with self.assertRaisesRegex(ValueError, "outside the reader range"):
                    reader.read_bases(2)

    def test_reference_assembly_only_allocates_requested_source_ids(self):
        self.fasta.write_bytes(WRAPPED)
        reference = scan_reference(self.fasta, 6)
        task = ChunkTask(0, 3, 1, np.array([[0, 0, 2], [3, 0, 1]]))

        with ReferenceReader(reference) as reader:
            with patch("src.generation.chunk.np.empty", wraps=np.empty) as allocate:
                fasta_only, source_ids = _assemble_reference_reads(task, reader, include_source_ids=False)
            allocate.assert_called_once_with((3, 8), dtype=np.uint8)
            self.assertIsNone(source_ids)
            annotated, source_ids = _assemble_reference_reads(task, reader, include_source_ids=True)

        np.testing.assert_array_equal(annotated, fasta_only)
        np.testing.assert_array_equal(source_ids, [0, 0, 3])

    def test_reference_preview_uses_the_supplied_count(self):
        self.fasta.write_bytes(WRAPPED)
        info = scan_reference(self.fasta, 100)
        self.assertEqual(info.n_records, 100)
        self.assertEqual(info.fingerprint.prefix_records, 4)
        with self.assertRaisesRegex(ValueError, "at least 5"):
            scan_reference(self.fasta, 4)

        self.fasta.write_bytes(b">one\nACGT\n>two\nACGT\n")
        with self.assertRaisesRegex(ValueError, "differs from the 2 records"):
            scan_reference(self.fasta, 3)

    def test_large_skip_finds_header_split_across_buffers(self):
        sequences = [
            bytes(b"ACGT"[index >> shift & 3] for shift in range(14, -1, -2))
            for index in range(150)
        ]
        headers = [f">r{index:03d}\r\n".encode("ascii") for index in range(len(sequences))]
        records = [header + sequence + b"\r\n" for header, sequence in zip(headers, sequences)]
        data = b"".join(records)
        self.fasta.write_bytes(data)
        reference = scan_reference(self.fasta, len(records))

        split_record = 71
        block_bytes = 10
        header_offset = sum(map(len, records[:split_record]))
        self.assertEqual(data[header_offset - 1:header_offset + 1], b"\n>")
        self.assertEqual((header_offset - len(headers[0])) % block_bytes, 0)
        with patch.object(ReferenceReader, "_SKIP_BLOCK_BYTES", block_bytes):
            position = ReferenceReader.locate(reference, split_record)
            self.assertEqual(position.byte_offset, header_offset)
            with ReferenceReader(reference, position) as reader:
                self.assertEqual(reader.read_bases(split_record), sequences[split_record])
                self.assertEqual(reader.read_bases(72), sequences[72])
                self.assertEqual(reader.read_bases(140), sequences[140])

    def test_wrapped_fasta_output_is_identical_across_workers(self):
        self.fasta.write_bytes(WRAPPED)
        self.copies.write_text(
            "reference_record_id\tcopy_count\n1\t5\n4\t1\n6\t4\n", encoding="ascii",
        )
        self.events.write_text(
            "read_id\tposition\ttype\tbase\n1\t2\tS\tA\n4\t3\tI\tA\n9\t5\tD\t.\n",
            encoding="ascii",
        )
        expected = None
        for workers in (1, 2, 4):
            with self.subTest(workers=workers):
                output = self.root / f"workers-{workers}"
                result = run_simple(
                    RunSpec(
                        self.fasta, output, reference_count=6, workers=workers, reads_per_chunk=2, seed=42,
                        output_options=OutputOptions(
                            annotations="edits", layout="merged", order="both", ref_counts=True,
                        ),
                    ),
                    ExplicitSpec(self.copies, self.events),
                )
                self.assertEqual(result.reads, 10)
                artifacts = artifact_bytes(output)
                self.assertEqual(len(artifacts), 5)
                if expected is None:
                    expected = artifacts
                else:
                    self.assertEqual(artifacts, expected)

    def test_worker_read_retry_preserves_artifacts(self):
        if multiprocessing.get_start_method() != "fork":
            self.skipTest("worker fault injection needs the fork start method")
        self.fasta.write_bytes(WRAPPED)
        self.copies.write_text(
            "reference_record_id\tcopy_count\n1\t5\n4\t1\n6\t4\n", encoding="ascii",
        )
        options = OutputOptions(layout="merged")
        expected_output = self.root / "expected"
        run_simple(
            RunSpec(self.fasta, expected_output, reference_count=6, workers=1, reads_per_chunk=2,
                    seed=42, output_options=options),
            ExplicitSpec(self.copies),
        )

        marker = self.root / "worker-retry"
        original = ReferenceReader.read_bases

        def fail_once_after_advancing(reader, ref_id):
            bases = original(reader, ref_id)
            if ref_id == 0:
                try:
                    marker.touch(exist_ok=False)
                except FileExistsError:
                    pass
                else:
                    raise OSError(errno.ESTALE, "synthetic stale FASTA read")
            return bases

        retried_output = self.root / "retried"
        with patch.object(ReferenceReader, "read_bases", new=fail_once_after_advancing):
            run_simple(
                RunSpec(self.fasta, retried_output, reference_count=6, workers=2, reads_per_chunk=2,
                        seed=42, output_options=options),
                ExplicitSpec(self.copies),
            )

        self.assertTrue(marker.exists())
        self.assertEqual(artifact_bytes(retried_output), artifact_bytes(expected_output))

    def test_only_preparation_validates_base_alphabet_in_first_four(self):
        self.fasta.write_bytes(
            b">one\nACGT\n>two\nACGT\n>three\nACGT\n>four\nACGT\n>five\nACGN\n",
        )
        self.copies.write_text("reference_record_id\tcopy_count\n5\t2\n", encoding="ascii")
        output = self.root / "fifth"
        run_simple(
            RunSpec(
                self.fasta, output, reference_count=5, workers=2, reads_per_chunk=1,
                output_options=OutputOptions(layout="merged"),
            ),
            ExplicitSpec(self.copies),
        )
        self.assertEqual((output / "artifacts/reads.fasta").read_bytes().splitlines()[1::2],
                         [b"ACGN", b"ACGN"])
        self.fasta.write_bytes(
            b">one\nACGT\n>two\nACGT\n>three\nACGT\n>four\nACGN\n>five\nACGT\n",
        )
        with self.assertRaises(ValueError):
            scan_reference(self.fasta, 5)

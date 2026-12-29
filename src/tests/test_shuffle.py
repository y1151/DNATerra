"""Check buffered shuffle selection and exact window output compatibility."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.generation.chunk_io import ChunkResult
from src.postprocess import shuffle
from src.utils.randomness import RandomStream, rng_for


SEED = 42
BUFFER_BUDGET = 16 * 1024 * 1024
CHUNK_SEQUENCES = (
    (b"ACGT", b"A", b"CCG"),
    (b"TGGACGT",),
    (b"CGT", b"ACCGT"),
    (b"TGACT", b"T", b"CGAT", b"GGACGG"),
    (b"CTGA",),
)


class ShuffleTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def _fixtures(self, annotation_mode):
        source = self.root / f"{annotation_mode}-input"
        source.mkdir()
        chunks = []
        chunk_records = []
        read_id = 101
        for chunk_id, sequences in enumerate(CHUNK_SEQUENCES, start=13):
            directory = source / f"chunk_{chunk_id:08d}"
            directory.mkdir()
            fasta = directory / "reads.fasta"
            annotations = directory / "annotations.tsv" if annotation_mode != "none" else None
            records = []
            for sequence in sequences:
                identifier = b"seq_%d" % read_id
                record = b">" + identifier + b"\n" + sequence + b"\n"
                label = b""
                if annotations is not None:
                    label = identifier + b"\tref_%d" % chunk_id
                    if annotation_mode == "edits":
                        label += b"\t%dM\t%d" % (len(sequence), len(sequence))
                    label += b"\n"
                records.append((record, label))
                read_id += 1
            chunks.append(ChunkResult(
                chunk_id=chunk_id,
                attempt_dir=directory,
                fasta=fasta,
                annotations=annotations,
                reads=len(sequences),
                bases=sum(map(len, sequences)),
                substitutions=0,
                insertions=0,
                deletions=0,
                fasta_bytes=fasta.write_bytes(b"".join(record for record, _ in records)),
                annotations_bytes=(annotations.write_bytes(b"".join(label for _, label in records))
                                   if annotations is not None else 0),
            ))
            chunk_records.append(records)
        return chunks, chunk_records

    def _run(self, chunks, name, budget):
        return list(shuffle.iter_shuffle_windows(
            iter(chunks), SEED, self.root / name, window_chunks=2,
            max_open_input_chunks=1, max_buffered_bytes=budget,
        ))

    def _assert_expected(self, windows, accepted, chunk_records):
        self.assertEqual([len(source) for source, _ in windows], [2, 2, 1])
        for index, (source, outputs) in enumerate(windows):
            start = index * 2
            self.assertEqual(source, accepted[start:start + 2])
            self.assertEqual(len(outputs), len(source))
            records = [record for group in chunk_records[start:start + 2] for record in group]
            order = rng_for(SEED, RandomStream.SHUFFLE, source[0].chunk_id).permutation(len(records))
            first = 0
            for chunk, out in zip(source, outputs):
                self.assertEqual(out.fasta.parent.name, f"chunk_{chunk.chunk_id:08d}")
                chosen = [records[i] for i in order[first:first + chunk.reads]]
                fasta = b"".join(record.replace(b">seq_", b">read_", 1) for record, _ in chosen)
                self.assertEqual(out.fasta.read_bytes(), fasta)
                self.assertEqual(out.fasta_bytes, len(fasta))
                if chunk.annotations is None:
                    self.assertIsNone(out.annotations)
                    self.assertEqual(out.annotations_bytes, 0)
                else:
                    labels = b"".join(label.replace(b"seq_", b"read_", 1) for _, label in chosen)
                    self.assertEqual(out.annotations.read_bytes(), labels)
                    self.assertEqual(out.annotations_bytes, len(labels))
                first += chunk.reads

    def test_both_backends_produce_the_seeded_order_and_exact_record_bytes(self):
        for mode in ("none", "source", "edits"):
            with self.subTest(annotations=mode):
                chunks, records = self._fixtures(mode)
                with (
                    patch.object(shuffle, "_shuffle_window", wraps=shuffle._shuffle_window) as seek,
                    patch.object(shuffle, "_shuffle_window_buffered",
                                 wraps=shuffle._shuffle_window_buffered) as buffered,
                ):
                    for budget in (0, 1, BUFFER_BUDGET):
                        seek.reset_mock()
                        buffered.reset_mock()
                        windows = self._run(chunks, f"{mode}-{budget}", budget)
                        self._assert_expected(windows, chunks, records)
                        expected = (0, 3) if budget == BUFFER_BUDGET else (3, 0)
                        self.assertEqual((seek.call_count, buffered.call_count), expected)

    def test_window_at_buffer_budget_uses_memory_and_larger_window_uses_seeks(self):
        chunks, records = self._fixtures("edits")
        budget = shuffle._buffered_window_bytes(chunks[:2])
        self.assertGreater(shuffle._buffered_window_bytes(chunks[2:4]), budget)
        self.assertLess(shuffle._buffered_window_bytes(chunks[4:]), budget)

        with (
            patch.object(shuffle, "_shuffle_window", wraps=shuffle._shuffle_window) as seek,
            patch.object(shuffle, "_shuffle_window_buffered",
                         wraps=shuffle._shuffle_window_buffered) as buffered,
        ):
            windows = self._run(chunks, "mixed-backends", budget)
        self.assertEqual([call.args[0][0].chunk_id for call in buffered.call_args_list],
                         [chunks[0].chunk_id, chunks[4].chunk_id])
        self.assertEqual([call.args[0][0].chunk_id for call in seek.call_args_list],
                         [chunks[2].chunk_id])
        self._assert_expected(windows, chunks, records)

    def test_both_backends_reject_malformed_or_extra_records(self):
        chunks, _ = self._fixtures("edits")
        source = chunks[0]
        fasta = source.fasta.read_bytes()
        labels = source.annotations.read_bytes()
        first_label, newline, remaining_labels = labels.partition(b"\n")
        no_separator = first_label.replace(b"\t", b" ") + newline + remaining_labels
        self.assertEqual(len(no_separator), len(labels))
        cases = {
            "annotation_without_tabs": (fasta, no_separator),
            "wrong_annotation_id": (fasta, labels.replace(b"seq_101\t", b"seq_999\t", 1)),
            "truncated_fasta": (fasta[:-1], labels),
            "truncated_annotation": (fasta, labels[:-1]),
            "extra_fasta": (fasta + b">seq_999\nA\n", labels),
            "extra_annotation": (fasta, labels + b"seq_999\tref_1\t1M\t1\n"),
        }
        for name, (bad_fasta, bad_labels) in cases.items():
            corrupted = replace(
                source,
                fasta_bytes=source.fasta.write_bytes(bad_fasta),
                annotations_bytes=source.annotations.write_bytes(bad_labels),
            )
            for budget in (0, BUFFER_BUDGET):
                with self.subTest(corruption=name, max_buffered_bytes=budget):
                    with self.assertRaises(ValueError):
                        self._run([corrupted, *chunks[1:]], f"{name}-{budget}", budget)

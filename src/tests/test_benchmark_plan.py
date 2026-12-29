"""Check that disjoint rank intervals reproduce the ordinary global run."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.generation.parallel import run_chunks
from src.io.parameters import OutputOptions, ProfileSpec, RunSpec
from src.io.reference import ReferenceReader
from src.mode.benchmark_plan import open_plan, prepare_plan
from src.mode.normal_mode import run_normal


class BenchmarkPlanTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        reference = self.root / "reference.fasta"
        references = np.random.default_rng(11).choice(list("ACGT"), size=(5, 48))
        reference.write_text(
            "".join(f">ref_{i}\n{''.join(bases)}\n" for i, bases in enumerate(references, 1)),
            encoding="ascii",
        )
        self.common = RunSpec(
            reference, self.root / "ordinary", reference_count=len(references),
            seed=42, workers=1, reads_per_chunk=4, timestamp_suffix=False, progress=False,
            output_options=OutputOptions(annotations="edits", order="planned", layout="chunks"),
        )
        self.profile = ProfileSpec(
            "independent_retrieval_A", "normal", mean=3, cv=0, dropout=0,
            use_kmer=True, error_rates=(0.022, 0.013, 0.011),
        )
        self.plan_directory = self.root / "plan"
        prepare_plan(self.plan_directory, self.common, self.profile)

    def test_split_global_chunks_match_ordinary_run(self):
        ordinary = run_normal(self.common, self.profile)
        self.assertEqual(ordinary.reads, 15)
        self.assertGreater(ordinary.substitutions + ordinary.insertions + ordinary.deletions, 0)
        headers = []
        for rank, (start, stop) in enumerate(((0, 2), (2, 4))):
            spec = replace(self.common, workers=rank + 1)
            reference, plan, source = open_plan(self.plan_directory, spec)
            self.assertEqual(list(plan.iter_sizes()), [4, 4, 4, 3])
            work_dir = self.root / f"rank-{rank}"
            work_dir.mkdir()
            with patch.object(ReferenceReader, "locate", wraps=ReferenceReader.locate) as locate:
                accepted, _ = run_chunks(
                    plan, reference, source, spec, work_dir, chunk_range=(start, stop),
                )
            if rank:
                locate.assert_called_once_with(reference, 2)
            else:
                locate.assert_not_called()
            self.assertEqual([result.chunk_id for result in accepted], list(range(start, stop)))
            for chunk_id in range(start, stop):
                expected = ordinary.output / "artifacts" / f"chunk_{chunk_id:08d}"
                observed = accepted.chunk_directory(chunk_id)
                fasta = (observed / "reads.fasta").read_bytes()
                headers.extend(fasta.splitlines()[::2])
                self.assertEqual(fasta, (expected / "reads.fasta").read_bytes())
                self.assertEqual(
                    (observed / "annotations.tsv").read_bytes(),
                    (expected / "annotations.tsv").read_bytes(),
                )
        self.assertEqual(headers, [f">seq_{i}".encode("ascii") for i in range(1, 16)])

    def test_rejects_changed_seed_or_reference(self):
        with self.assertRaisesRegex(ValueError, "plan parameters differ"):
            open_plan(self.plan_directory, replace(self.common, seed=43))

        reference = self.common.reference
        data = reference.read_bytes()
        position = data.index(b"\n") + 1
        changed = b"C" if data[position:position + 1] == b"A" else b"A"
        reference.write_bytes(data[:position] + changed + data[position + 1:])
        with self.assertRaisesRegex(ValueError, "FASTA differs from the global plan"):
            open_plan(self.plan_directory, self.common)


if __name__ == "__main__":
    unittest.main()

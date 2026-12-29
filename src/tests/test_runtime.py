"""Exercise the two entry points and the empirical model's core contracts."""

from configparser import ConfigParser
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.generation.annotations import write_annotations
from src.generation.sampling import sample_chunk_events
from src.io import settings as simulator_settings
from src.io.parameters import ExplicitSpec, OutputOptions, ProfileSpec, RunSpec
from src.io.profiles import read_profile
from src.io.settings import CONFIG_PATH, Settings, get_settings
from src.mode.simple_mode import run_simple
from src.model.profile import compile_profile
from src.postprocess import merge, publish, shuffle


PROJECT = Path(__file__).resolve().parents[2]
PROFILE = "I16-S2-R1-001"


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.reference = self.root / "reference.fasta"
        rng = np.random.default_rng(75)
        self.references = ["".join(row) for row in rng.choice(list("ATCG"), size=(8, 24))]
        self.reference.write_text(
            "".join(f">ref_{i}\n{seq}\n" for i, seq in enumerate(self.references, 1)),
            encoding="utf-8",
        )

    def _run_cli(self, mode, name, *arguments):
        output = self.root / name
        process = subprocess.run(
            [sys.executable, "-B", "-m", "src.cli", mode, "-i", str(self.reference),
             "--reference-count", str(len(self.references)), "-o", str(output), *map(str, arguments)],
            cwd=PROJECT, text=True, capture_output=True, timeout=90,
        )
        return process, output

    def _manifest(self, process, output):
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        result = json.loads((output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(result["status"], "completed")
        return result

    def test_profile_requires_a_distribution(self):
        process, output = self._run_cli("profile", "missing-distribution", "--profile", PROFILE)
        self.assertEqual(process.returncode, 2)
        self.assertIn("required: --dist", process.stderr)
        self.assertFalse(output.exists())

    def test_one_copy_per_covered_reference_with_exact_dropout(self):
        process, output = self._run_cli(
            "profile", "constant-depth", "--profile", PROFILE, "--dist", "gamma",
            "--mean", 1, "--cv", 0, "--dropout", 0.25, "--error-rate", 0,
            "--ref-counts", "--merge-files",
        )
        record = self._manifest(process, output)
        self.assertEqual(record["reads"], 6)
        self.assertEqual(record["profile"]["realized_dropout"], 0.25)
        self.assertEqual(record["config"]["settings_file"], str(CONFIG_PATH))
        self.assertEqual(record["profile"]["realized_mean_covered"], 1)
        self.assertEqual(record["profile"]["realized_cv_covered"], 0)
        sampler = record["profile"]["coverage_sampler"]
        self.assertEqual(sampler["requested_distribution"], "gamma")
        self.assertEqual(sampler["method"], "constant")
        self.assertEqual(sampler["parameters"], {"copies": 1})
        provenance = record["provenance"]
        self.assertIn("python", provenance["runtime"])
        self.assertRegex(provenance["source"]["tree_sha256"], r"^[a-f0-9]{64}$")
        reference = provenance["inputs"]["reference"]
        raw_reference = self.reference.read_bytes()
        prefix = b"".join(raw_reference.splitlines(keepends=True)[:8])
        stat = self.reference.stat()
        self.assertEqual(reference["prefix_sha256"], hashlib.sha256(prefix).hexdigest())
        self.assertEqual(reference["prefix_bytes"], len(prefix))
        self.assertEqual(reference["prefix_records"], 4)
        self.assertEqual(reference["size_bytes"], len(raw_reference))
        self.assertEqual(reference["n_records"], len(self.references))
        self.assertEqual(reference["mtime_ns"], stat.st_mtime_ns)
        self.assertEqual(reference["ctime_ns"], stat.st_ctime_ns)
        self.assertEqual(reference["count_method"], "provided")
        self.assertEqual(record["config"]["reference_count"], len(self.references))
        self.assertNotIn("sha256", reference)
        self.assertIn("per_position_error_rates", provenance["inputs"]["profile"])
        with (output / "artifacts/ref_count.tsv").open(encoding="utf-8") as stream:
            counts = [int(line.split()[1]) for line in stream]
        self.assertEqual(sorted(counts), [0, 0, 1, 1, 1, 1, 1, 1])

    def test_explicit_cli_applies_all_three_edit_types(self):
        copies = self.root / "copies.tsv"
        copies.write_text("reference_record_id\tcopy_count\n1\t2\n2\t1\n", encoding="utf-8")
        events = self.root / "events.tsv"
        different_base = "A" if self.references[0][2] != "A" else "T"
        events.write_text(
            "read_id\tposition\ttype\tbase\n"
            f"1\t2\tS\t{different_base}\n"
            "2\t4\tI\tC\n"
            "3\t4\tD\t.\n",
            encoding="utf-8",
        )
        process, output = self._run_cli(
            "explicit", "explicit", "--copies", copies, "--events", events,
            "--annotations", "edits", "--merge-files",
        )
        record = self._manifest(process, output)
        self.assertEqual([record[k] for k in ("reads", "substitutions", "insertions", "deletions")],
                         [3, 1, 1, 1])
        self.assertEqual(record["bases"], 3 * 24)
        for label, path in (("copies", copies), ("events", events)):
            actual = record["provenance"]["inputs"][label]
            self.assertEqual(actual["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(actual["size_bytes"], path.stat().st_size)
        observed = (output / "artifacts/reads.fasta").read_text(encoding="ascii").splitlines()[1::2]
        self.assertEqual(observed, [
            self.references[0][:2] + different_base + self.references[0][3:],
            self.references[0][:4] + "C" + self.references[0][4:],
            self.references[1][:4] + self.references[1][5:],
        ])

    def test_python_settings_report_no_ini_file(self):
        copies = self.root / "copies.tsv"
        copies.write_text("reference_record_id\tcopy_count\n1\t1\n", encoding="utf-8")
        defaults = get_settings()
        configurations = {
            "constructed": Settings(**(asdict(defaults) | {"seed": 867})),
            "derived": replace(defaults, seed=113),
        }
        for name, settings in configurations.items():
            with self.subTest(name=name):
                output = self.root / name
                spec = RunSpec(
                    self.reference, output, reference_count=len(self.references), settings=settings,
                    timestamp_suffix=False,
                )
                run_simple(spec, ExplicitSpec(copies))
                record = json.loads((output / "run.json").read_text(encoding="utf-8"))
                config = record["config"]
                self.assertEqual(record["status"], "completed")
                self.assertIsNone(config["settings_file"])
                self.assertEqual(config["settings_defaults"]["seed"], settings.seed)
                self.assertEqual(config["seed"], settings.seed)

    def test_edit_annotations_preserve_existing_tags(self):
        rows = (
            b"\0" * 8,
            b"K\0E\0LO\0J",
            b"\0KK\0\0\0\0\0",
            b"\0" * 8,
            b"Q\0\0\0\0\0\0P",
        )
        ids = np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(len(rows), 8)
        output = bytearray()
        count = write_annotations(41, np.array([0, 0, 2, 1, 3]), ids, output.extend, buffer_bytes=20)
        self.assertEqual(count, len(rows))
        self.assertEqual(output, (
            b"seq_41\tref_1\t8M\t8\n"
            b"seq_42\tref_1\t1I4M2D2M\t2A1^AT1G0\n"
            b"seq_43\tref_3\t1M1I1M1I6M\t8\n"
            b"seq_44\tref_2\t8M\t8\n"
            b"seq_45\tref_4\t1D6M1D\t0^G6^C0\n"
        ))

    def test_worker_count_preserves_artifact_contents(self):
        results = []
        for workers in (1, 2):
            process, output = self._run_cli(
                "profile", f"workers-{workers}", "--profile", PROFILE, "--dist", "gamma",
                "--mean", 9, "--cv", 0.5, "--dropout", 0.25, "--seed", 42,
                "--error-rate", 22, 13, 11, "--use-kmer", "--workers", workers,
                "--reads-per-chunk", 5, "--shuffle", "--keep-ordered", "--merge-files",
                "--annotations", "edits", "--ref-counts",
            )
            record = self._manifest(process, output)
            self.assertEqual(record["workers_used"], workers)
            results.append({p.relative_to(output).as_posix(): p.read_bytes()
                            for p in (output / "artifacts").rglob("*") if p.is_file()})
        self.assertEqual(len(results[0]), 5)
        self.assertEqual(results[0], results[1])


    def test_shuffle_and_merge_use_the_worker_budget_for_paired_outputs(self):
        copies = self.root / "copies.tsv"
        copies.write_text(
            "reference_record_id\tcopy_count\n"
            + "".join(f"{record}\t7\n" for record in range(1, len(self.references) + 1)),
            encoding="ascii",
        )
        events = self.root / "events.tsv"
        events.write_text(
            "read_id\tposition\ttype\tbase\n1\t2\tI\tT\n55\t5\tD\t.\n",
            encoding="ascii",
        )
        mode = ExplicitSpec(copies, events)
        serial = RunSpec(
            self.reference, self.root / "serial", reference_count=len(self.references),
            workers=1, reads_per_chunk=3,
            output_options=OutputOptions(annotations="edits", order="shuffled", layout="merged"),
        )
        parallel = replace(
            serial, output=self.root / "parallel", workers=3,
            settings=replace(get_settings(), merge_max_workers=2),
        )
        run_simple(serial, mode)
        with (
            patch.object(shuffle, "ProcessPoolExecutor", wraps=shuffle.ProcessPoolExecutor) as shuffle_pool,
            patch.object(merge, "ThreadPoolExecutor", wraps=merge.ThreadPoolExecutor) as merge_pool,
        ):
            result = run_simple(parallel, mode)

        self.assertGreater(result.chunks, 2 * serial.output_options.shuffle_window_chunks)
        self.assertEqual(shuffle_pool.call_args.kwargs["max_workers"], parallel.workers)
        self.assertEqual(merge_pool.call_args.kwargs["max_workers"], parallel.settings.merge_max_workers)
        fasta = (parallel.output / "artifacts/reads.fasta").read_bytes()
        annotations = (parallel.output / "artifacts/annotations.tsv").read_bytes()
        self.assertEqual((result.fasta_bytes, result.annotations_bytes), (len(fasta), len(annotations)))
        self.assertEqual(set(fasta.splitlines()[::2]),
                         {b">read_%d" % i for i in range(1, result.reads + 1)})
        self.assertEqual(fasta, (serial.output / "artifacts/reads.fasta").read_bytes())
        self.assertEqual(annotations, (serial.output / "artifacts/annotations.tsv").read_bytes())
        self.assertEqual([header[1:] for header in fasta.splitlines()[::2]],
                         [row.split(b"\t", 1)[0] for row in annotations.splitlines()])


    def test_shuffled_byte_counts_and_numeric_ids(self):
        copies = self.root / "copies.tsv"
        copies.write_text("reference_record_id\tcopy_count\n1\t4\n2\t8\n", encoding="ascii")
        for mode in ("none", "source", "edits"):
            for order in ("shuffled", "both"):
                with self.subTest(mode=mode, order=order):
                    spec = RunSpec(
                        self.reference, self.root / f"{mode}-{order}",
                        reference_count=len(self.references), workers=1, reads_per_chunk=5,
                        output_options=OutputOptions(annotations=mode, order=order, layout="merged"),
                    )
                    result = run_simple(spec, ExplicitSpec(copies))
                    root = result.output / "artifacts"
                    shuffled = root / "shuffled" if order == "both" else root
                    logged = root / "planned" if order == "both" else root
                    fasta = (shuffled / "reads.fasta").read_bytes().splitlines()
                    self.assertEqual(set(fasta[::2]), {b">read_%d" % i for i in range(1, 13)})
                    self.assertEqual(result.fasta_bytes, (logged / "reads.fasta").stat().st_size)
                    if mode == "none":
                        self.assertFalse((shuffled / "annotations.tsv").exists())
                        self.assertEqual(result.annotations_bytes, 0)
                    else:
                        self.assertEqual(result.annotations_bytes, (logged / "annotations.tsv").stat().st_size)
                        labels = (shuffled / "annotations.tsv").read_bytes().splitlines()
                        self.assertEqual([r.split(b"\t")[0] for r in labels], [h[1:] for h in fasta[::2]])
                    if order == "both":
                        planned = (logged / "reads.fasta").read_bytes().splitlines()
                        self.assertEqual(planned[::2], [b">seq_%d" % i for i in range(1, 13)])
                        by_id = dict(zip(planned[::2], planned[1::2]))
                        for h, seq in zip(fasta[::2], fasta[1::2]):
                            self.assertEqual(seq, by_id[h.replace(b">read_", b">seq_", 1)])

    def test_merge_only_applies_ini_worker_cap(self):
        config = ConfigParser(interpolation=None)
        config.read(CONFIG_PATH, encoding="utf-8-sig")
        config.remove_option("merge", "max_workers")
        settings_file = self.root / "config.ini"
        copies = self.root / "copies.tsv"
        copies.write_text("reference_record_id\tcopy_count\n1\t3\n", encoding="ascii")
        options = OutputOptions(order="planned", layout="merged")

        for cap, workers, expected in ((None, 32, 8), (3, 16, 3), (3, 2, 2)):
            with self.subTest(cap=cap, workers=workers):
                if cap is not None:
                    config["merge"]["max_workers"] = str(cap)
                with settings_file.open("w", encoding="utf-8") as stream:
                    config.write(stream)
                with patch.object(simulator_settings, "CONFIG_PATH", settings_file):
                    settings = simulator_settings.get_settings.__wrapped__()

                spec = RunSpec(
                    self.reference, self.root / f"merged-{workers}", reference_count=len(self.references),
                    workers=workers, reads_per_chunk=10, output_options=options,
                    settings=settings, timestamp_suffix=False,
                )
                with patch.object(publish, "merge_chunk_files", wraps=publish.merge_chunk_files) as merged:
                    result = run_simple(spec, ExplicitSpec(copies))

                self.assertEqual(settings.merge_max_workers, 8 if cap is None else cap)
                self.assertEqual(merged.call_args.kwargs["workers"], expected)
                self.assertEqual(result.reads, 3)


class SpectrumTests(unittest.TestCase):
    def test_empty_contexts_use_single_base_rows_and_report_fallback(self):
        raw = read_profile(PROFILE, use_kmer=True)
        settings = get_settings()
        spec = ProfileSpec(PROFILE, "gamma", use_kmer=True).resolve(settings)
        profile = compile_profile(raw, spec, 8, settings=settings)
        references = np.frombuffer(b"ACGTACGT", dtype=np.uint8).reshape(1, 8)
        quotas = np.array([0, 0, 0, 1, 0, 1, 0, 0])
        types = np.zeros((8, 3))
        types[3] = (1, 1, 1)
        types[5] = (0, 1, 1)
        profile = replace(
            profile, type_cdf=types,
            kmer_substitution_cdf=np.zeros((64, 4, 4)),
            kmer_insertion_cdf=np.zeros((64, 4, 4)),
        )
        result = sample_chunk_events(references, quotas, profile, rng=np.random.default_rng(91))
        self.assertEqual(result.kmer_fallback_substitutions, 1)
        self.assertEqual(result.kmer_fallback_insertions, 1)
        self.assertEqual(result.events[:, 2].tolist(), [0, 1])
        self.assertNotEqual(result.events[0, 3], references[0, 3])
        self.assertIn(int(result.events[1, 3]), b"ATCG")

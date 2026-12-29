"""Exercise acceptance retries, interrupted runs, and output publication."""

import csv
from dataclasses import replace
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.cli import main as cli_main
from src.generation import parallel
from src.io.parameters import ExplicitSpec, OutputOptions, ProfileSpec, RunSpec
from src.mode.normal_mode import run_normal
from src.mode.simple_mode import run_simple
from src.mode import workspace
from src.utils.filesystem import cleanup_temporary_directory, remove_temporary_tree


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        root = Path(temporary.name)
        self.reference = root / "reference.fasta"
        self.reference.write_text(">ref_1\nACGTACGT\n", encoding="ascii")
        copies = root / "copies.tsv"
        copies.write_text("reference_record_id\tcopy_count\n1\t4\n", encoding="utf-8")
        self.output = root / "output"
        self.workdir = root / ".output.dnaterra-work"
        self.common = RunSpec(
            self.reference, self.output, reference_count=1, workers=1, reads_per_chunk=1,
            output_options=OutputOptions(annotations="edits", order="both", layout="chunks"),
        )
        self.explicit = ExplicitSpec(copies)
        self.addCleanup(
            cleanup_temporary_directory, temporary, self.common.settings.cleanup_retry_delays_seconds,
        )

    def _assert_failed(self, message):
        record = json.loads((self.workdir / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(record["status"], "failed")
        self.assertIn(message, record["error"])
        self.assertFalse(self.output.exists())

    def _interrupt(self, where):
        code = """
from pathlib import Path
import os
import sys

from src.generation import parallel
from src.io.parameters import ExplicitSpec, OutputOptions, RunSpec
from src.mode.simple_mode import run_simple
from src.mode.workspace import RunWorkspace

reference, counts, output = map(Path, sys.argv[1:4])
where = sys.argv[4]
events = Path(sys.argv[6]) if len(sys.argv) > 6 else None
options = OutputOptions(annotations="edits", order="both", layout="chunks")
common = RunSpec(reference, output, reference_count=int(sys.argv[5]), workers=1,
                 reads_per_chunk=1, output_options=options)
original_publish = RunWorkspace._publish
original_generate = parallel.generate_chunk

def stop_at_publish(run):
    if where == "after_publish":
        original_publish(run)
    os._exit(79)

def stop_during_generation(task, *args, **kwargs):
    if task.chunk_id == 2:
        os._exit(79)
    return original_generate(task, *args, **kwargs)

if where == "generation":
    parallel.generate_chunk = stop_during_generation
else:
    RunWorkspace._publish = stop_at_publish
run_simple(common, ExplicitSpec(counts, events))
"""
        arguments = [str(self.reference), str(self.explicit.copies), str(self.output),
                     where, str(self.common.reference_count)]
        if self.explicit.events is not None:
            arguments.append(str(self.explicit.events))
        process = subprocess.run(
            [sys.executable, "-B", "-c", code, *arguments],
            capture_output=True, text=True, timeout=90,
        )
        self.assertEqual(process.returncode, 79, process.stdout + process.stderr)

    def _artifacts(self, destination):
        root = destination / "artifacts"
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    def test_work_tree_cleanup_ignores_a_disappeared_entry(self):
        directory = self.output.with_name("cleanup")
        directory.mkdir()
        (directory / "disappeared").touch()
        original = os.unlink

        def unlink_with_stale_listing(path, *args, **kwargs):
            original(path, *args, **kwargs)
            if Path(path).name == "disappeared":
                raise FileNotFoundError(errno.ENOENT, "entry already removed")

        with patch.object(os, "unlink", new=unlink_with_stale_listing):
            remove_temporary_tree(directory, ())
        self.assertFalse(directory.exists())

    def test_staging_creation_failure_is_recorded(self):
        original = Path.mkdir

        def fail_preparation(path, *args, **kwargs):
            if path == self.workdir / "prepare":
                raise OSError("staging failure")
            return original(path, *args, **kwargs)

        with patch.object(Path, "mkdir", new=fail_preparation):
            with self.assertRaisesRegex(OSError, "staging failure"):
                run_simple(self.common, self.explicit)
        self._assert_failed("staging failure")

    def test_completed_report_failure_keeps_output_unpublished(self):
        original = workspace.write_run_manifest

        def fail_completed(output, record):
            if record["status"] == "completed":
                raise OSError("completion failure")
            return original(output, record)

        with patch.object(workspace, "write_run_manifest", side_effect=fail_completed):
            with self.assertRaisesRegex(OSError, "completion failure"):
                run_simple(self.common, self.explicit)
        self._assert_failed("completion failure")

    def test_missing_profile_fails_before_reading_the_reference(self):
        with patch("src.mode.normal_mode.scan_reference") as build_index:
            with self.assertRaises(FileNotFoundError):
                run_normal(self.common, ProfileSpec("unavailable-test-profile", "gamma"))
        build_index.assert_not_called()

    def test_acceptance_retries_after_ambiguous_rename_without_regeneration(self):
        original = Path.rename
        interrupted = False

        def rename_then_error(source, target):
            nonlocal interrupted
            result = original(source, target)
            if Path(target).parent.name == "accepted" and not interrupted:
                interrupted = True
                raise OSError(errno.ESTALE, "synthetic stale acceptance")
            return result

        with patch.object(Path, "rename", new=rename_then_error), \
                patch.object(parallel, "generate_chunk", wraps=parallel.generate_chunk) as generate:
            result = run_simple(self.common, self.explicit)
        self.assertTrue(interrupted)
        self.assertEqual(generate.call_count, 4)
        self.assertEqual(result.reads, 4)

    def test_resume_after_interruption_reuses_only_verified_chunks(self):
        self._interrupt("generation")
        count_path = self.explicit.copies
        contents = count_path.read_bytes()
        count_path.write_bytes(contents.replace(b"1\t4", b"1\t3"))
        with self.assertRaisesRegex(ValueError, "differs from checkpoint"):
            run_simple(replace(self.common, resume=True), self.explicit)
        count_path.write_bytes(contents)

        with patch.object(parallel, "generate_chunk", wraps=parallel.generate_chunk) as generate:
            resumed = run_simple(replace(self.common, resume=True), self.explicit)
        original = run_simple(replace(self.common, output=self.output.with_name("complete")), self.explicit)
        self.assertEqual([call.args[0].chunk_id for call in generate.call_args_list], [2, 3])
        self.assertEqual(self._artifacts(resumed.output), self._artifacts(original.output))

    def test_explicit_resume_with_events_checks_contents_and_reuses_annotations(self):
        events = self.output.with_name("events.tsv")
        original = (
            b"read_id\tposition\ttype\tbase\n"
            b"1\t1\tS\tT\n"
            b"2\t0\tI\tT\n"
            b"2\t6\tD\t.\n"
            b"3\t2\tD\t.\n"
            b"4\t4\tI\tG\n"
            b"4\t7\tS\tC\n"
        )
        events.write_bytes(original)
        self.explicit = replace(self.explicit, events=events)
        self._interrupt("generation")

        accepted = self.workdir / "accepted"
        self.assertEqual(sorted(path.name for path in accepted.iterdir()),
                         ["chunk_00000000", "chunk_00000001"])
        for index, fasta, annotation in (
            (0, b">seq_1\nATGTACGT\n", b"seq_1\tref_1\t8M\t1C6\n"),
            (1, b">seq_2\nTACGTACT\n", b"seq_2\tref_1\t1I6M1D1M\t6^G1\n"),
        ):
            chunk = accepted / f"chunk_{index:08d}"
            self.assertEqual((chunk / "reads.fasta").read_bytes(), fasta)
            self.assertEqual((chunk / "annotations.tsv").read_bytes(), annotation)

        resume = [
            "explicit", "-i", str(self.reference), "--reference-count", "1",
            "-o", str(self.output), "--workers", "1", "--reads-per-chunk", "1",
            "--copies", str(self.explicit.copies), "--events", str(events), "--annotations", "edits",
            "--shuffle", "--keep-ordered", "--no-merge-files", "--resume",
        ]
        before = events.stat()
        events.write_bytes(original.replace(b"1\t1\tS\tT", b"1\t1\tS\tA"))
        os.utime(events, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = events.stat()
        self.assertEqual((after.st_size, after.st_mtime_ns), (before.st_size, before.st_mtime_ns))
        with patch.object(parallel, "generate_chunk", side_effect=AssertionError("unexpected generation")):
            with self.assertLogs(level="ERROR"):
                self.assertEqual(cli_main(resume), 1)
        self._assert_failed("differs from checkpoint")

        events.write_bytes(original)
        with patch.object(parallel, "generate_chunk", wraps=parallel.generate_chunk) as generate:
            self.assertEqual(cli_main(resume), 0)
        self.assertEqual([call.args[0].chunk_id for call in generate.call_args_list], [2, 3])
        clean = run_simple(replace(self.common, output=self.output.with_name("complete")), self.explicit)
        self.assertEqual(self._artifacts(self.output), self._artifacts(clean.output))
        root = self.output / "artifacts"
        with (root / "chunk_index.tsv").open(encoding="utf-8", newline="") as index:
            entries = list(csv.DictReader(index, delimiter="\t"))
        self.assertEqual(len(entries), 16)  # four chunks, two orders, FASTA and edits
        for entry in entries:
            data = (root / entry["path"]).read_bytes()
            self.assertEqual(int(entry["bytes"]), len(data))
            prefix = b"seq_" if entry["order"] == "planned" else b"read_"
            self.assertTrue(data.startswith((b">" if entry["kind"] == "fasta" else b"") + prefix))

    def test_resume_rejects_same_size_reference_change_after_fingerprinted_prefix(self):
        prefix = b">r1\nAAAACCCC\n>r2\nCCCCGGGG\n>r3\nGGGGTTTT\n>r4\nTTTTAAAA\n"
        original = prefix + b">r5\nACGTACGT\n"
        modified = prefix + b">r5\nTCGTACGT\n"
        self.assertEqual(len(original), len(modified))
        self.reference.write_bytes(original)
        self.common = replace(self.common, reference_count=5)
        self.explicit.copies.write_text(
            "reference_record_id\tcopy_count\n1\t2\n5\t2\n", encoding="utf-8"
        )
        self._interrupt("generation")

        stat = self.reference.stat()
        self.reference.write_bytes(modified)
        os.utime(self.reference, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
        with patch.object(parallel, "generate_chunk", side_effect=AssertionError("unexpected generation")):
            with self.assertRaisesRegex(ValueError, "differs from checkpoint"):
                run_simple(replace(self.common, resume=True), self.explicit)
        self._assert_failed("differs from checkpoint")

    def test_resume_rejects_changed_automatic_beta_bounds_with_same_read_total(self):
        self.reference.write_text(
            ">r1\nAAAACCCC\n>r2\nCCCCGGGG\n>r3\nGGGGTTTT\n>r4\nTTTTAAAA\n", encoding="ascii"
        )
        original_settings = replace(self.common.settings, default_beta_max_multiplier=4.0)
        changed_settings = replace(original_settings, default_beta_max_multiplier=3.0)
        spec = replace(
            self.common, reference_count=4, seed=10, reads_per_chunk=100, settings=original_settings,
            output_options=OutputOptions(layout="merged", order="planned", annotations="source", ref_counts=True),
        )
        profile = ProfileSpec(
            "Aging_0a_Twist_GCall", "beta", mean=4, cv=0.35, dropout=0,
            error_rates=(0,), use_kmer=False,
        )
        with patch.object(workspace.RunWorkspace, "_publish", side_effect=OSError("stop before publish")):
            with self.assertRaisesRegex(OSError, "stop before publish"):
                run_normal(spec, profile)
        checkpoint = json.loads((self.workdir / "run.json").read_text(encoding="utf-8"))["checkpoint"]
        self.assertEqual(checkpoint["reads"], 22)

        fresh = run_normal(replace(spec, output=self.output.with_name("changed"), settings=changed_settings), profile)
        self.assertEqual(fresh.reads, checkpoint["reads"])
        self.assertEqual(fresh.profile["beta_max"], 12)
        with self.assertRaisesRegex(ValueError, "coverage sampler differs from checkpoint"):
            run_normal(replace(spec, resume=True, settings=changed_settings), profile)
        self.assertFalse(self.output.exists())

        with patch.object(parallel, "generate_chunk", side_effect=AssertionError("unexpected regeneration")):
            resumed = run_normal(replace(spec, resume=True), profile)
        self.assertEqual(resumed.reads, checkpoint["reads"])
        self.assertEqual(resumed.profile["beta_max"], 16)

    def test_interruption_before_publish_reuses_staged_planned_chunks(self):
        self._interrupt("before_publish")
        self.assertFalse(self.output.exists())
        with patch.object(parallel, "generate_chunk", side_effect=AssertionError("unexpected regeneration")):
            result = run_simple(replace(self.common, resume=True), self.explicit)
        self.assertEqual(result.reads, 4)
        self.assertEqual(result.artifact_count, 16)
        self.assertTrue(result.artifact_index.is_file())

    def test_interruption_after_publish_keeps_output_and_record_together(self):
        self._interrupt("after_publish")
        record = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["reads"], 4)
        self.assertTrue((self.output / "artifacts" / "chunk_index.tsv").is_file())
        self.assertEqual(len(self._artifacts(self.output)), 17)

"""Check that Python callers and the CLI can resolve a single configuration."""

from contextlib import redirect_stderr
from dataclasses import replace
from io import StringIO
from pathlib import Path
import unittest

from src.cli import build_parser
from src.io.parameters import OutputOptions, ProfileSpec, RunSpec
from src.io.settings import get_settings


class ConfigurationTests(unittest.TestCase):
    def test_run_spec_uses_the_supplied_settings(self):
        settings = replace(
            get_settings(), seed=867, workers=2, reads_per_chunk=17,
            progress=True, timestamp_suffix=True, annotations="edits", order="both", layout="merged",
        )
        spec = RunSpec(
            Path("reference.fasta"), Path("out"), reference_count=5, settings=settings,
            output_options=OutputOptions(order="planned"),
        )
        self.assertEqual((spec.seed, spec.workers, spec.reads_per_chunk), (867, 2, 17))
        self.assertTrue(spec.progress)
        self.assertTrue(spec.timestamp_suffix)
        self.assertEqual(spec.output_options.annotations, "edits")
        self.assertEqual(spec.output_options.layout, "merged")
        self.assertEqual(spec.output_options.order, "planned")

    def test_reference_count_is_a_required_positive_integer(self):
        with self.assertRaises(TypeError):
            RunSpec(Path("reference.fasta"), Path("out"))
        for count in (True, 0, -1, 2.5, "6", None):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "reference_count"):
                RunSpec(Path("reference.fasta"), Path("out"), reference_count=count)

    def test_both_cli_modes_require_a_positive_reference_count(self):
        parser = build_parser(get_settings())
        for mode, arguments in (
            ("profile", ["--profile", "I16-S2-R1-001", "--dist", "normal"]),
            ("explicit", ["--copies", "copies.tsv"]),
        ):
            base = [mode, "-i", "reference.fasta", "-o", "run", *arguments]
            for count in (None, "0", "-1", "1.5"):
                with self.subTest(mode=mode, count=count), redirect_stderr(StringIO()):
                    args = base if count is None else [*base, "--reference-count", count]
                    with self.assertRaises(SystemExit) as error:
                        parser.parse_args(args)
                    self.assertEqual(error.exception.code, 2)
            self.assertEqual(parser.parse_args([*base, "--reference-count", "123"]).reference_count, 123)

    def test_profile_options_resolve_against_the_same_settings(self):
        settings = replace(get_settings(), profile_mean=9, profile_cv=0.4, profile_use_kmer=True)
        inherited = ProfileSpec("I16-S2-R1-001", "gamma").resolve(settings)
        self.assertEqual(inherited.mean, 9)
        self.assertEqual(inherited.cv, 0.4)
        self.assertTrue(inherited.use_kmer)

        override = ProfileSpec("I16-S2-R1-001", "gamma", mean=None, use_kmer=False).resolve(settings)
        self.assertIsNone(override.mean)
        self.assertEqual(override.cv, 0.4)
        self.assertFalse(override.use_kmer)

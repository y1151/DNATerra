"""Coverage archive and distribution-specific settings contracts."""

from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.io.parameters import ProfileSpec
from src.io.profiles import read_profile
from src.io.settings import get_settings
from src.model.profile import compile_profile, compile_read_depth


PROFILE = "I16-S2-R1-001"


class ProfileDefaultsTests(unittest.TestCase):
    def test_inherits_only_defaults_applicable_to_the_distribution(self):
        settings = replace(
            get_settings(), profile_mean=1, profile_cv=0,
            profile_beta_min=0, profile_beta_max=3,
        )
        raw = read_profile(PROFILE, use_kmer=False)
        for name, expected in (
            ("poisson", (None, None, None)),
            ("exponential", (None, None, None)),
            ("gamma", (0, None, None)),
            ("beta", (0, 0, 3)),
        ):
            with self.subTest(distribution=name):
                spec = ProfileSpec(PROFILE, name).resolve(settings)
                self.assertEqual((spec.cv, spec.beta_min, spec.beta_max), expected)
                model = compile_read_depth(raw, spec, settings=settings)[-1]
                self.assertEqual((model.name, model.mean, model.cv), (name, 1, 0))

    def test_preserves_explicit_values_for_applicability_checks_and_resets(self):
        settings = replace(get_settings(), profile_mean=1, profile_cv=0.25)
        raw = read_profile(PROFILE, use_kmer=False)
        for name, override, message in (
            ("poisson", {"cv": 0}, "determines CV"),
            ("gamma", {"beta_min": 0, "beta_max": 3}, "Beta bounds apply only"),
        ):
            with self.subTest(distribution=name):
                spec = ProfileSpec(PROFILE, name, **override).resolve(settings)
                with self.assertRaisesRegex(ValueError, message):
                    compile_read_depth(raw, spec, settings=settings)
        spec = ProfileSpec(PROFILE, "gamma", cv=None).resolve(settings)
        self.assertIsNone(spec.cv)
        self.assertEqual(compile_read_depth(raw, spec, settings=settings)[-1].cv, 0)

    def test_empirical_dropout_uses_exact_counts_and_explicit_override_wins(self):
        settings = get_settings()
        raw = replace(read_profile(PROFILE, use_kmer=False), covered_references=2, total_references=3)
        for override, expected, zeros in (
            (None, Fraction(1, 3), 1),
            (0.3333333333333333, Fraction("0.3333333333333333"), 0),
        ):
            with self.subTest(dropout=override):
                spec = ProfileSpec(PROFILE, "gamma", mean=1, cv=0, dropout=override).resolve(settings)
                self.assertEqual(compile_read_depth(raw, spec, settings=settings)[1], expected)
                compiled = compile_profile(raw, spec, seq_length=len(raw.measured_total_rates), settings=settings)
                self.assertEqual(compiled.target_dropout_count(3), zeros)

    def test_requires_modern_coverage_archive_with_clear_errors(self):
        with TemporaryDirectory() as temp, patch("src.io.profiles._PROFILE_DIR", Path(temp)):
            with self.assertRaisesRegex(FileNotFoundError, f"{PROFILE}: missing coverage archive"):
                read_profile(PROFILE, use_kmer=False)
            path = Path(temp) / f"read_coverage_depth_{PROFILE}.npz"
            np.savez(path, avg_coverage=1.0, cv=0.0, all_read_depth=np.array([1, 0]))
            with self.assertRaisesRegex(ValueError, f"{PROFILE}: invalid coverage archive.*covered_ref_count"):
                read_profile(PROFILE, use_kmer=False)
            np.savez(path, avg_coverage=1.0, cv=0.0, total_ref_count=1, covered_ref_count=2)
            with self.assertRaisesRegex(ValueError, f"{PROFILE}: invalid coverage archive.*total_ref_count"):
                read_profile(PROFILE, use_kmer=False)

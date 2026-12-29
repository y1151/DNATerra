"""Compile already-loaded empirical inputs into simulation probabilities."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from .base_bias import compile_base_cdf
from .position_rates import compile_position_rates
from .positive_read_depth import PositiveDepthDistribution, fit_positive_depth_distribution
from .read_depth_distribution import FIXED_CV_DISTRIBUTIONS

if TYPE_CHECKING:
    from ..io.parameters import ProfileSpec
    from ..io.profiles import RawProfile
    from ..io.settings import Settings


@dataclass(frozen=True)
class CompiledProfile:
    profile_id: str
    seq_length: int
    mean: float
    dropout: float
    use_kmer: bool
    depth_distribution: PositiveDepthDistribution
    total_rates: np.ndarray
    type_cdf: np.ndarray
    substitution_cdf: np.ndarray
    insertion_cdf: np.ndarray
    kmer_substitution_cdf: np.ndarray | None
    kmer_insertion_cdf: np.ndarray | None
    empirical_mean: float
    empirical_cv: float
    empirical_dropout: float
    _dropout_fraction: Fraction

    @property
    def dist(self) -> str:
        return self.depth_distribution.name

    @property
    def cv(self) -> float:
        """CV of the fitted positive integer read-depth distribution."""
        return self.depth_distribution.cv

    @property
    def effective_cv(self) -> float:
        return self.cv

    def target_dropout_count(self, n_refs: int) -> int:
        fraction = self._dropout_fraction
        return n_refs * fraction.numerator // fraction.denominator


def _resolve_depth_settings(
    raw_profile: RawProfile, profile_spec: ProfileSpec, dist: str
) -> tuple[float, float | None, Fraction, float]:
    mean = raw_profile.empirical_mean if profile_spec.mean is None else profile_spec.mean
    cv = profile_spec.cv
    if dist not in FIXED_CV_DISTRIBUTIONS and cv is None:
        cv = 0.0 if mean == 1 else raw_profile.empirical_cv

    total = raw_profile.total_references
    empirical_dropout = Fraction(total - raw_profile.covered_references, total)
    dropout = profile_spec.dropout
    if dropout is None:
        fraction = empirical_dropout
    elif isfinite(dropout) and 0 <= dropout <= 1:
        fraction = Fraction(str(dropout))
    else:
        raise ValueError(f"{raw_profile.profile_id}: dropout must be finite and in [0, 1]")

    return mean, cv, fraction, float(empirical_dropout)


def compile_read_depth(
    raw_profile: RawProfile, profile_spec: ProfileSpec, *, settings: Settings
) -> tuple[float, Fraction, float, PositiveDepthDistribution]:
    """Resolve the depth and dropout settings used by the runtime."""
    dist = profile_spec.dist
    mean, cv, fraction, empirical_dropout = _resolve_depth_settings(raw_profile, profile_spec, dist)

    beta_min, beta_max = profile_spec.beta_min, profile_spec.beta_max
    if dist == "beta" and beta_min is None and beta_max is None:
        beta_min = settings.default_beta_min
        beta_max = settings.default_beta_max_multiplier * mean
    distribution = fit_positive_depth_distribution(
        dist, mean, cv, beta_min=beta_min, beta_max=beta_max
    )
    return mean, fraction, empirical_dropout, distribution


def compile_profile(
    raw_profile: RawProfile, profile_spec: ProfileSpec, seq_length: int, *, settings: Settings
) -> CompiledProfile:
    """Resolve overrides and calculate read-depth, position and base-bias parameters."""
    profile_id = raw_profile.profile_id
    if profile_spec.profile_id != profile_id:
        raise ValueError(f"Expected profile {profile_spec.profile_id!r}, got {profile_id!r}")
    if seq_length <= 0:
        raise ValueError("Reference length must be positive")

    use_kmer = settings.profile_use_kmer if profile_spec.use_kmer is None else profile_spec.use_kmer
    mean, fraction, empirical_dropout, distribution = compile_read_depth(
        raw_profile, profile_spec, settings=settings,
    )

    total_rates, type_cdf = compile_position_rates(
        profile_id, raw_profile.position_rates, raw_profile.measured_total_rates,
        seq_length, profile_spec.error_rates,
    )
    substitution = compile_base_cdf(raw_profile.substitution_weights, (4, 4), substitution=True)
    insertion = compile_base_cdf(raw_profile.insertion_weights, (4,))
    kmer_sub = kmer_ins = None
    if use_kmer:
        sub_weights = raw_profile.kmer_substitution_weights
        ins_weights = raw_profile.kmer_insertion_weights
        if sub_weights is None or ins_weights is None:
            raise ValueError(f"{profile_id}: k-mer bias data is required when use_kmer is enabled")
        kmer_sub = compile_base_cdf(sub_weights, (64, 4, 4), substitution=True)
        kmer_ins = compile_base_cdf(ins_weights, (64, 4, 4))

    return CompiledProfile(
        profile_id=profile_id,
        seq_length=seq_length,
        mean=mean,
        dropout=float(fraction),
        use_kmer=use_kmer,
        depth_distribution=distribution,
        total_rates=total_rates,
        type_cdf=type_cdf,
        substitution_cdf=substitution,
        insertion_cdf=insertion,
        kmer_substitution_cdf=kmer_sub,
        kmer_insertion_cdf=kmer_ins,
        empirical_mean=raw_profile.empirical_mean,
        empirical_cv=raw_profile.empirical_cv,
        empirical_dropout=empirical_dropout,
        _dropout_fraction=fraction,
    )

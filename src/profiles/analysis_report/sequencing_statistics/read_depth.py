"""Summarize read depth and fit the coverage distributions."""

import logging
from collections.abc import Mapping

import numpy as np

from src.io.settings import Settings
from src.model.read_depth_distribution import (
    DepthDistribution,
    FIXED_CV_DISTRIBUTIONS,
    fit_depth_distribution,
)

from .coverage_fit import MODEL_NAMES, fit_coverage

logger = logging.getLogger(__name__)


def _fit_depth_moments(mean: float, cv: float, settings: Settings) -> dict[str, DepthDistribution]:
    """Fit nominal simulator models to the mean and CV of covered references."""
    if mean <= 0:
        return {}

    beta_min, beta_max = settings.profile_beta_min, settings.profile_beta_max
    if beta_min is None and beta_max is None:
        beta_min = settings.default_beta_min
        beta_max = settings.default_beta_max_multiplier * mean

    models = {}
    for name in MODEL_NAMES:
        target_cv = None if name in FIXED_CV_DISTRIBUTIONS else cv
        bounds = {"beta_min": beta_min, "beta_max": beta_max} if name == "beta" else {}
        try:
            models[name] = fit_depth_distribution(name, mean, target_cv, **bounds)
        except (ValueError, OverflowError) as error:
            logger.warning("Unable to match read-depth moments for %s: %s", name, error)
    return models


def calculate_read_depth(
    ref_read_counts: Mapping[str, int],
    total_ref_count: int | None,
    *,
    depth_settings: Settings,
) -> dict:
    """Measure read depth over covered references and report dropout separately."""
    all_ref_names = list(ref_read_counts)
    all_read_counts = np.fromiter(ref_read_counts.values(), dtype=np.int64, count=len(all_ref_names))
    covered_references = [name for name, count in ref_read_counts.items() if count > 0]
    read_counts_array = all_read_counts[all_read_counts > 0]
    num_with_reads = len(read_counts_array)

    # Zero reads count
    if total_ref_count and total_ref_count > 0:
        zero_reads_count = total_ref_count - num_with_reads
        dropout_rate = zero_reads_count / total_ref_count
    else:
        zero_reads_count = 0
        dropout_rate = 0.0

    # Coverage stats
    avg_coverage = np.mean(read_counts_array) if num_with_reads > 0 else 0
    cv = np.std(read_counts_array) / avg_coverage if avg_coverage > 0 else 0

    moment_models = _fit_depth_moments(avg_coverage, cv, depth_settings)

    coverage_fit = fit_coverage(read_counts_array)

    return {
        'all_ref_names': all_ref_names,
        'all_read_counts': all_read_counts,
        'ref_names': covered_references,
        'read_counts': read_counts_array,
        'total_ref_count': total_ref_count,
        'num_with_reads': num_with_reads,
        'zero_reads_count': zero_reads_count,
        'dropout_rate': dropout_rate,
        'avg_coverage': avg_coverage,
        'min_coverage': np.min(read_counts_array) if num_with_reads > 0 else 0,
        'max_coverage': np.max(read_counts_array) if num_with_reads > 0 else 0,
        'cv': cv,
        'moment_models': moment_models,
        'coverage_fit': coverage_fit,
    }

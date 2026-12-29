"""Preview the positive-integer read depths sampled by DNATerra."""

from math import isfinite
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from ..io.parameters import ProfileSpec
from ..io.profiles import read_observed_depth_histogram, read_profile
from ..io.settings import DEPTH_DISTRIBUTIONS, get_settings
from ..utils.randomness import RandomStream, rng_for
from .positive_read_depth import sample_positive_depth_batch
from .profile import compile_read_depth


_MAX_PREVIEW_DRAWS = 200_000


def _optional_number(value, name, minimum):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be finite") from error
    if not isfinite(number) or number < minimum:
        raise ValueError(f"{name} must be finite and at least {minimum}")
    return number


def _p999_rank(size: int) -> int:
    """Return the one-based inverse CDF rank for the 99.9th percentile."""
    return (999 * size + 999) // 1000


def _tail_start(depths, threshold):
    if threshold > int(depths[-1]):
        return len(depths)
    return int(np.searchsorted(depths, np.uint64(threshold), side="left"))


def _preview_candidate(model, sample, threshold, observed_histogram):
    sample.sort()
    tail = None if threshold is None else len(sample) - _tail_start(sample, threshold)
    ks, scaled_tail = None, None
    if observed_histogram is not None:
        depths, cumulative = observed_histogram
        n = int(cumulative[-1])
        support = np.union1d(sample, depths)
        observed_cdf = cumulative[np.searchsorted(depths, support, side="right")] / n
        sampled_cdf = np.searchsorted(sample, support, side="right") / len(sample)
        ks = float(np.abs(sampled_cdf - observed_cdf).max())
        scaled_tail = tail * n / len(sample)

    return {
        "distribution": model.name,
        "ks": ks,
        "p999": int(sample[_p999_rank(len(sample)) - 1]),
        "sampled_tail_count": tail,
        "tail_count_at_observed_n": scaled_tail,
        "mean": model.mean,
        "cv": model.cv,
    }


def _observed_summary(path, threshold):
    depths, counts = read_observed_depth_histogram(path)
    cumulative = np.cumsum(np.r_[np.uint64(0), counts], dtype=np.uint64)
    n = int(cumulative[-1])
    p999 = int(depths[np.searchsorted(cumulative[1:], np.uint64(_p999_rank(n)))])
    if threshold is None:
        threshold = p999 + 1
    summary = {"n": n, "p999": p999, "tail_count": n - int(cumulative[_tail_start(depths, threshold)])}
    return summary, (depths, cumulative), threshold


def recommend_depth(
    profile_id, *, threshold=None, mean=None, cv=None, observed_depths: Path | None = None
) -> dict:
    """Compare supported samplers, optionally scoring against observed depths."""
    mean = _optional_number(mean, "mean", 1)
    cv = _optional_number(cv, "CV", 0)
    if threshold is not None:
        if isinstance(threshold, bool) or not isinstance(threshold, Integral) or threshold < 1:
            raise ValueError("Threshold must be a positive integer")
        threshold = int(threshold)

    raw_profile = read_profile(profile_id, use_kmer=False)
    observed, observed_histogram = None, None
    if observed_depths is not None:
        observed, observed_histogram, threshold = _observed_summary(observed_depths, threshold)
    positive_count = observed["n"] if observed is not None else raw_profile.covered_references
    sampling_n = min(positive_count, _MAX_PREVIEW_DRAWS)

    settings = get_settings()
    overrides = {}
    if mean is not None:
        overrides["mean"] = mean
    if cv is not None:
        overrides["cv"] = cv
    candidates, unavailable = [], []
    for name in DEPTH_DISTRIBUTIONS:
        spec = ProfileSpec(profile_id, name, **overrides).resolve(settings)
        try:
            _, _, _, model = compile_read_depth(raw_profile, spec, settings=settings)
            rng = rng_for(settings.seed, RandomStream.COPY_COUNTS)
            sample = sample_positive_depth_batch(model, rng, sampling_n)
        except (ValueError, OverflowError, FloatingPointError) as error:
            unavailable.append({"distribution": name, "reason": str(error)})
            continue
        candidates.append(_preview_candidate(model, sample, threshold, observed_histogram))

    if observed is not None:
        candidates.sort(key=lambda row: (row["ks"], abs(row["p999"] - observed["p999"]), row["distribution"]))
    return {
        "profile_id": profile_id,
        "threshold": threshold,
        "observed": observed,
        "sampling_n": sampling_n,
        "seed": settings.seed,
        "candidates": candidates,
        "unavailable": unavailable,
    }

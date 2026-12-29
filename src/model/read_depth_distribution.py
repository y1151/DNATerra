"""Fit and sample the distributions underlying positive read depth."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, log, log1p, pi, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln

FIXED_CV_DISTRIBUTIONS = frozenset({"exponential", "poisson"})


@dataclass(frozen=True)
class DepthDistribution:
    name: str
    mean: float
    cv: float
    params: dict[str, float]


def _weibull_shape(cv: float) -> float:
    # Inverse shape increases monotonically with CV.
    target = log1p(cv * cv) if cv <= 1 else 2 * log(cv) + log1p((1 / cv) ** 2)
    if target == 0:
        raise ValueError("Weibull CV is too small to fit a finite shape")

    def residual(inverse_shape: float) -> float:
        if inverse_shape < 1e-6:
            # Leading term avoids subtracting two nearly equal log-gamma values.
            log_variance_ratio = (pi * inverse_shape) ** 2 / 6
        else:
            log_variance_ratio = (
                gammaln(1 + 2 * inverse_shape) - 2 * gammaln(1 + inverse_shape)
            )
        return log_variance_ratio - target

    upper = max(1.0, target)
    while residual(upper) < 0:
        upper *= 2
    inverse_shape = brentq(residual, 0.0, upper, xtol=np.finfo(float).tiny, maxiter=250)
    return 1 / inverse_shape


def fit_depth_distribution(
    name: str,
    mean: float,
    cv: float | None,
    *,
    beta_min: float | None = None,
    beta_max: float | None = None,
) -> DepthDistribution:
    """Fit the moments of the distribution before clipping, rounding or dropout."""
    if not isfinite(mean) or mean <= 0:
        raise ValueError("Mean read depth must be finite and positive")
    if name != "beta" and (beta_min is not None or beta_max is not None):
        raise ValueError("Beta bounds apply only to the beta read-depth distribution")
    if name in FIXED_CV_DISTRIBUTIONS:
        if cv is not None:
            raise ValueError(f"{name} read depth determines CV from its distribution")
        if name == "exponential":
            return DepthDistribution(name, mean, 1.0, {"scale": mean})
        return DepthDistribution(name, mean, 1 / sqrt(mean), {"lam": mean})

    if cv is None or not isfinite(cv) or cv < 0:
        raise ValueError("Read-depth CV must be finite and nonnegative")
    if cv == 0 and name in {"gamma", "weibull", "beta"}:
        raise ValueError(f"{name} read depth requires a positive CV")

    if name == "lognormal":
        variance = log1p(cv * cv) if cv <= 1 else 2 * log(cv) + log1p((1 / cv) ** 2)
        params = {"mean": log(mean) - variance / 2, "sigma": sqrt(variance)}
    elif name == "gamma":
        variance_ratio = cv * cv
        if variance_ratio == 0:
            raise ValueError("Gamma CV is too small to fit a finite shape")
        params = {"shape": 1 / variance_ratio, "scale": mean * variance_ratio}
    elif name == "normal":
        params = {"loc": mean, "scale": mean * cv}
    elif name == "weibull":
        shape = _weibull_shape(cv)
        params = {"a": shape, "scale": exp(log(mean) - gammaln(1 + 1 / shape))}
    elif name == "uniform":
        half_width = sqrt(3) * mean * cv
        params = {"low": mean - half_width, "high": mean + half_width}
    elif name == "nbinom":
        variance_ratio = cv * cv
        if variance_ratio <= 1 / mean:
            raise ValueError(
                "Negative binomial read depth requires CV² > 1 / mean; "
                "use Poisson for equality"
            )
        params = {"n": 1 / (variance_ratio - 1 / mean), "p": (1 / mean) / variance_ratio}
    elif name == "beta":
        if (beta_min is None) != (beta_max is None):
            raise ValueError("Provide both beta bounds or neither")
        if beta_min is None or beta_max is None:
            raise ValueError("Beta fitting requires explicit bounds")
        low, high = beta_min, beta_max
        if not (isfinite(low) and isfinite(high) and low < mean < high):
            raise ValueError("Finite beta bounds must strictly contain the mean")
        scale = high - low
        center = (mean - low) / scale
        scaled_deviation = (cv * mean) / scale
        variance = scaled_deviation * scaled_deviation
        if not 0 < variance < center * (1 - center):
            raise ValueError("Requested mean and CV are incompatible with the beta bounds")
        concentration = center * (1 - center) / variance - 1
        params = {
            "a": center * concentration,
            "b": (1 - center) * concentration,
            "low": low,
            "scale": scale,
        }
    else:
        raise ValueError(f"Unsupported read-depth distribution: {name!r}")

    if not all(isfinite(value) for value in params.values()):
        raise ValueError(f"Read-depth parameters for {name} must be finite")
    if name == "gamma" and (params["shape"] <= 0 or params["scale"] <= 0):
        raise ValueError("Gamma shape and scale must be positive")
    if name == "weibull" and (params["a"] <= 0 or params["scale"] <= 0):
        raise ValueError("Weibull shape and scale must be positive")
    if name == "nbinom" and (params["n"] <= 0 or not 0 < params["p"] < 1):
        raise ValueError("Negative binomial parameters are outside floating-point limits")
    return DepthDistribution(name, mean, cv, params)


def sample_depth_batch(
    distribution: DepthDistribution, rng: np.random.Generator, size: int
) -> np.ndarray:
    params = distribution.params
    if distribution.name == "weibull":
        return rng.weibull(params["a"], size=size) * params["scale"]
    if distribution.name == "beta":
        return rng.beta(params["a"], params["b"], size=size) * params["scale"] + params["low"]

    generator_name = "negative_binomial" if distribution.name == "nbinom" else distribution.name
    return getattr(rng, generator_name)(size=size, **params)

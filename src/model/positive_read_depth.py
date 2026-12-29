"""Fit and sample the positive integer component of library read depth."""

from dataclasses import dataclass
from math import exp, expm1, floor, isfinite, log, log1p, sqrt

import numpy as np
from scipy import special, stats
from scipy.optimize import brentq, least_squares

from .read_depth_distribution import DepthDistribution, FIXED_CV_DISTRIBUTIONS, fit_depth_distribution, sample_depth_batch


_UINT64_LIMIT = 2**64
_EXACT_BIN_COUNT = 16_384


@dataclass(frozen=True)
class PositiveDepthDistribution(DepthDistribution):
    acceptance: float
    adjacent_mixture: bool = False

    @property
    def sampling_method(self) -> str:
        if self.adjacent_mixture:
            return "constant" if self.mean == floor(self.mean) else "adjacent_integer_mixture"
        if self.name == "exponential":
            return "geometric"
        if self.acceptance >= 0.2:
            return "rejection"
        if self.name == "poisson":
            return "positive_poisson_inverse_cdf"
        return "conditional_inverse_survival"

    def sampler_report(self) -> dict:
        """Describe the algorithm and parameters used to draw covered read depths."""
        method = self.sampling_method
        if method == "constant":
            parameters = {"copies": floor(self.mean)}
        elif method == "adjacent_integer_mixture":
            low = floor(self.mean)
            parameters = {"lower": low, "upper": low + 1, "upper_probability": self.mean - low}
        elif method == "geometric":
            parameters = {"p": 1 / self.mean}
        else:
            parameters = self.params.copy()
        return {"requested_distribution": self.name, "method": method, "parameters": parameters}


def _continuous_law(name, p):
    if name == "gamma":
        return stats.gamma(p["shape"], scale=p["scale"])
    if name == "lognormal":
        return stats.lognorm(p["sigma"], scale=exp(p["mean"]))
    if name == "normal":
        return stats.norm(loc=p["loc"], scale=p["scale"])
    if name == "weibull":
        return stats.weibull_min(p["a"], scale=p["scale"])
    if name == "uniform":
        return stats.uniform(loc=p["low"], scale=p["high"] - p["low"])
    return stats.beta(p["a"], p["b"], loc=p["low"], scale=p["scale"])


def _tail_moments(name, p, threshold, mass):
    """Return the first two unnormalized continuous moments above threshold."""
    if mass == 0:
        return 0.0, 0.0
    if name == "gamma":
        a, s = p["shape"], p["scale"]
        z = threshold / s
        return (a*s*special.gammaincc(a + 1, z),
                a*(a + 1)*s*s*special.gammaincc(a + 2, z))
    if name == "lognormal":
        m, v = p["mean"], p["sigma"]**2
        z = log(threshold)
        return tuple(exp(j*m + j*j*v/2 + special.log_ndtr((m + j*v - z) / sqrt(v))) for j in (1, 2))
    if name == "normal":
        m, s = p["loc"], p["scale"]
        density = stats.norm.pdf((threshold - m) / s)
        return m*mass + s*density, (m*m + s*s)*mass + s*(m + threshold)*density
    if name == "uniform":
        a, b = max(threshold, p["low"]), p["high"]
        return mass*(a + b)/2, mass*(a*a + a*b + b*b)/3
    if name == "weibull":
        a, s = p["a"], p["scale"]
        z = (threshold / s)**a
        return tuple(s**j * special.gamma(1 + j/a) * special.gammaincc(1 + j/a, z) for j in (1, 2))

    a, b, low, s = p["a"], p["b"], p["low"], p["scale"]
    # Use the reflected Beta CDF for compatibility with older SciPy.
    z = np.clip((low + s - threshold) / s, 0, 1)
    tail1 = a / (a + b) * special.betainc(b, a + 1, z)
    tail2 = a*(a + 1) / ((a + b)*(a + b + 1)) * special.betainc(b, a + 2, z)
    return low*mass + s*tail1, low*low*mass + 2*low*s*tail1 + s*s*tail2


def _rounded_moments(name, params):
    law = _continuous_law(name, params)
    positive = law.sf(0.5)
    if not 0 < positive <= 1:
        return np.nan, np.nan, positive
    low = max(1, floor(law.isf(positive * (1 - 1e-12)) + 0.5))
    q_high = law.isf(positive * 1e-12)
    high = min(floor(q_high + 0.5) if isfinite(q_high) else low + _EXACT_BIN_COUNT,
               low + _EXACT_BIN_COUNT - 1)
    k = np.arange(low, high + 1, dtype=float)
    edges = law.sf(np.arange(low, high + 2, dtype=float) - 0.5)
    probabilities = -np.diff(edges) / positive
    tail = edges[-1]
    tail_first, tail_second = _tail_moments(name, params, high + 0.5, tail)
    mean = float(np.sum(k * probabilities) + tail_first / positive)
    # Use centered moments for the exact bins. Continuous moments approximate
    # rounding in the far tail, retaining the mass of long-tailed profiles.
    variance = float(np.sum((k - mean)**2 * probabilities))
    variance += max(0.0, (tail_second - 2*mean*tail_first + mean*mean*tail) / positive)
    return mean, sqrt(variance) / mean, positive


def _nbinom_moments(params):
    n, p = params["n"], params["p"]
    positive = -expm1(n * log(p))
    raw_mean = n * (1 - p) / p
    mean = raw_mean / positive
    variance = mean * (1/p + raw_mean - mean)
    return mean, sqrt(max(0.0, variance)) / mean, positive


def _natural_params(name, vector, mean, bounds):
    a, b = vector
    if name == "normal":
        return {"loc": mean*a, "scale": mean*exp(b)}
    if name == "uniform":
        half_width = exp(b) / 2
        return {"low": mean*(a - half_width), "high": mean*(a + half_width)}
    if name == "lognormal":
        sigma = exp(b)
        return {"mean": log(mean) + a - sigma*sigma/2, "sigma": sigma}
    if name == "gamma":
        return {"shape": exp(-2*b), "scale": mean*exp(a + 2*b)}
    if name == "weibull":
        shape = exp(a)
        return {"a": shape, "scale": mean*exp(b - special.gammaln(1 + 1/shape))}
    if name == "nbinom":
        return {"n": exp(a), "p": float(special.expit(-b))}
    low, high = bounds
    return {"a": exp(a), "b": exp(b), "low": low, "scale": high - low}


def _starting_parameters(name, mean, cv, bounds):
    """Use continuous moments as a starting point for the integer fit."""
    if name == "nbinom":
        # The conditional variance can be below the untruncated Poisson variance.
        ambient_cv2 = max(cv*cv, 1.1/mean)
        return np.array([-log(ambient_cv2 - 1/mean), log(mean*ambient_cv2 - 1)])
    if mean == floor(mean) and (mean*cv)**2 < 0.2:
        # Narrow laws at an integer mean are sensitive to the nearest half-bin.
        # Seed the continuous scale from the probability of leaving that bin.
        variance = (mean*cv)**2
        if name == "uniform":
            cv = 0.5/(sqrt(3)*mean*(1 - variance))
        else:
            cv = 0.5/(mean*stats.norm.isf(variance/2))
    elif (mean*cv)**2 < 0.25:
        cv = max(cv, 0.18/mean)
    if name == "beta":
        low, high = bounds
        center = np.clip((mean - low) / (high - low), 0.01, 0.99)
        variance = (mean * cv / (high - low))**2
        concentration = max(0.25, center*(1 - center) / max(1e-15, variance) - 1)
        return np.log([center*concentration, (1 - center)*concentration])
    p = fit_depth_distribution(name, mean, cv).params
    if name == "normal":
        return np.array([1.0, log(cv)])
    if name == "uniform":
        return np.array([1.0, log((p["high"] - p["low"])/mean)])
    if name == "lognormal":
        return np.array([0.0, log(p["sigma"])])
    if name == "gamma":
        return np.array([0.0, log(cv)])
    return np.array([log(p["a"]), 0.0])


def _fit_fixed_cv(name, mean):
    if name == "exponential":
        return PositiveDepthDistribution(name, mean, sqrt((mean - 1)/mean),
                                         {"scale": -1/log1p(-1/mean)}, 1.0)
    excess = mean - 1
    if excess < 1e-8:
        # Invert the expansion of lambda / (1 - exp(-lambda)) at zero.
        lam = 2 * excess * (1 - excess/3)
    else:
        lam = brentq(lambda x: x / -expm1(-x) - mean if x else -excess, 0, mean, xtol=1e-15)
    variance = mean * (lam - excess)
    return PositiveDepthDistribution(name, mean, sqrt(max(0.0, variance))/mean,
                                     {"lam": lam}, -expm1(-lam))


def fit_positive_depth_distribution(name, mean, cv, *, beta_min=None, beta_max=None):
    """Calibrate the moments after rounding and conditioning on a positive count."""
    if not isfinite(mean) or not 1 <= mean < _UINT64_LIMIT:
        raise ValueError("Covered read-depth mean must be at least 1 and fit in uint64")
    bounds = beta_min, beta_max
    beta_params = {}
    if name not in {"gamma", "lognormal", "normal", "weibull", "uniform", "nbinom", "beta", *FIXED_CV_DISTRIBUTIONS}:
        raise ValueError(f"Unsupported read-depth distribution: {name!r}")
    if name == "beta":
        if any(x is None or not isfinite(x) for x in bounds) or beta_min >= beta_max:
            raise ValueError("Beta read depth requires finite increasing bounds")
        small = max(1, floor(beta_min + 0.5))
        large = max(0, int(np.ceil(beta_max - 0.5)))
        if not small <= mean <= large:
            raise ValueError("Covered read-depth mean is outside the rounded Beta support")
        if cv is not None and (cv*mean)**2 > (mean - small)*(large - mean) + 1e-12:
            raise ValueError("Covered read-depth CV is incompatible with the rounded Beta support")
        beta_params = {"low": beta_min, "scale": beta_max - beta_min}
    elif any(x is not None for x in bounds):
        raise ValueError("Beta bounds apply only to the beta read-depth distribution")

    fixed_cv = name in FIXED_CV_DISTRIBUTIONS
    if fixed_cv and cv is not None:
        raise ValueError(f"{name} read depth determines CV from its distribution")
    if not fixed_cv and (cv is None or not isfinite(cv) or cv < 0):
        raise ValueError("Covered read-depth CV must be finite and nonnegative")
    fraction = mean - floor(mean)
    min_cv = sqrt(fraction * (1 - fraction)) / mean
    if mean == 1:
        if cv not in (None, 0):
            raise ValueError("Covered read-depth mean 1 requires CV 0")
        return PositiveDepthDistribution(name, 1, 0, beta_params, 1.0, adjacent_mixture=True)
    if fixed_cv:
        return _fit_fixed_cv(name, mean)
    if cv < min_cv - 1e-12:
        raise ValueError(f"Covered read-depth CV must be at least {min_cv:.6g} for mean {mean:g}")
    if abs(cv - min_cv) <= 1e-12:
        return PositiveDepthDistribution(name, mean, min_cv, beta_params, 1.0, adjacent_mixture=True)

    moments = _nbinom_moments if name == "nbinom" else lambda p: _rounded_moments(name, p)
    cv_scale = max(cv, 1e-3)
    def residual(vector):
        params = _natural_params(name, vector, mean, bounds)
        try:
            avg, actual_cv, _ = moments(params)
        except (ValueError, OverflowError, ZeroDivisionError):
            return [1e6, 1e6]
        if not isfinite(avg) or not isfinite(actual_cv):
            return [1e6, 1e6]
        return [(avg - mean)/mean, (actual_cv - cv)/cv_scale]

    initial = np.clip(_starting_parameters(name, mean, cv, bounds), -24, 24)
    # Normal and uniform location is expressed relative to the requested mean.
    # Other coordinates are logs of shape or scale ratios.
    fit = least_squares(residual, initial, bounds=(-25, 25), max_nfev=100, diff_step=1e-5,
                        ftol=1e-10, xtol=1e-10, gtol=1e-10)
    if max(abs(fit.fun)) > 2e-5:
        raise ValueError(f"{name} cannot match covered read-depth mean {mean:g} and CV {cv:g}")
    params = _natural_params(name, fit.x, mean, bounds)
    avg, actual_cv, positive = moments(params)
    return PositiveDepthDistribution(name, avg, actual_cv, params, positive)


def _small_positive_poisson(lam, rng, size):
    """Invert the conditional mass directly when drawing nonzero Poisson is rare."""
    samples = np.ones(size, dtype=np.uint64)
    draws = rng.random(size)
    probability = lam / expm1(lam)
    cumulative = probability
    positions = np.flatnonzero(draws >= cumulative)
    value = 1
    while positions.size:
        value += 1
        samples[positions] = value
        probability *= lam/value
        new_cumulative = cumulative + probability
        if new_cumulative == cumulative:
            break
        cumulative = new_cumulative
        positions = positions[draws[positions] >= cumulative]
    return samples


def _draw_candidate_depths(model, rng, size, *, method):
    """Draw a bounded batch, conditioning the inverse draw on a positive count."""
    if method == "rejection":
        return sample_depth_batch(model, rng, size)
    # Work in survival probabilities so very small acceptance remains
    # representable. Avoid an exact boundary when uniform variates round to it.
    prob = model.acceptance * np.maximum(1 - rng.random(size), np.finfo(float).tiny)
    prob = np.minimum(prob, np.nextafter(model.acceptance, 0))
    if model.name == "nbinom":
        return stats.nbinom.isf(prob, model.params["n"], model.params["p"])
    return _continuous_law(model.name, model.params).isf(prob)


def sample_positive_depth_batch(model, rng, size):
    """Sample positive integer depths without substituting ones for zero draws."""
    method = model.sampling_method
    if method == "constant":
        return np.full(size, floor(model.mean), dtype=np.uint64)
    if method == "adjacent_integer_mixture":
        low = floor(model.mean)
        counts = np.full(size, low, dtype=np.uint64)
        counts += rng.binomial(1, model.mean - low, size).astype(np.uint64)
        return counts
    if method == "geometric":
        return rng.geometric(1 / model.mean, size).astype(np.uint64)

    if method == "positive_poisson_inverse_cdf":
        return _small_positive_poisson(model.params["lam"], rng, size)

    counts = np.empty(size, dtype=np.uint64)
    written = 0
    while written < size:
        batch = _draw_candidate_depths(model, rng, size - written, method=method)
        if batch.dtype.kind not in "iu":
            batch = np.rint(batch)
            if not np.all(np.isfinite(batch)) or np.any(batch >= float(_UINT64_LIMIT)):
                raise ValueError("Covered read-depth sampling exceeded uint64")
        positive = batch[batch > 0]
        stop = written + len(positive)
        counts[written:stop] = positive
        written = stop
    return counts

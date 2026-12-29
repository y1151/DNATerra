"""Original coverage-figure estimators, kept separate from count-likelihood fitting."""

import warnings

import numpy as np
from scipy import stats


BETA_ENDPOINT_EPS = 1e-10
MIN_POSITIVE_DEPTHS = 10

_LAWS = {
    "lognormal": stats.lognorm,
    "gamma": stats.gamma,
    "normal": stats.norm,
    "weibull": stats.weibull_min,
    "exponential": stats.expon,
    "poisson": stats.poisson,
    "nbinom": stats.nbinom,
    "beta": stats.beta,
    "uniform": stats.uniform,
}
_CONTINUOUS_PARAMETERS = {
    "lognormal": ("s", "loc", "scale"),
    "gamma": ("a", "loc", "scale"),
    "normal": ("loc", "scale"),
    "weibull": ("c", "loc", "scale"),
    "exponential": ("loc", "scale"),
}


def original_law(name, parameters):
    """Create the law used by the original density, mass, and Q–Q overlays."""
    return _LAWS[name](**parameters)


def _parameters(name, positive):
    if name in _CONTINUOUS_PARAMETERS:
        fixed = {} if name == "normal" else {"floc": 0}
        estimate = _LAWS[name].fit(positive, **fixed)
        return dict(zip(_CONTINUOUS_PARAMETERS[name], map(float, estimate)))

    if name == "poisson":
        return {"mu": float(np.mean(positive))}
    if name == "nbinom":
        mean = float(np.mean(positive))
        variance = float(np.var(positive, ddof=1))
        if variance <= mean:
            raise ValueError("negative binomial moment fit requires sample variance above the mean")
        size = mean**2 / (variance - mean)
        return {"n": size, "p": size / (size + mean)}

    low, high = float(np.min(positive)), float(np.max(positive))
    width = high - low
    if width <= 0:
        raise ValueError(f"{name} fit requires more than one distinct positive read depth")
    if name == "uniform":
        return {"loc": low, "scale": width}
    # Original Beta fitting scaled the observed range to [0, 1] and
    # moved its endpoints inward before fitting the two shape parameters.
    scaled = np.clip((positive - low) / width, BETA_ENDPOINT_EPS, 1 - BETA_ENDPOINT_EPS)
    alpha, beta, _, _ = stats.beta.fit(scaled, floc=0, fscale=1)
    return {"a": float(alpha), "b": float(beta), "loc": low, "scale": width}


def fit_original_plot(depths):
    """Estimate the nine original figure laws once, without scoring or ranking them.

    These historical curve estimators use the positive observations as inputs.
    Their displayed PDF, PMF, and quantiles are those of the fitted laws.
    """
    values = np.asarray(depths, dtype=float)
    if (values.ndim != 1 or
            not np.all(np.isfinite(values) & (values >= 0) & (values == np.floor(values)))):
        raise ValueError("read depths must be a one-dimensional array of nonnegative integers")
    positive = values[values > 0]
    records = {}
    for name in _LAWS:
        if len(positive) < MIN_POSITIVE_DEPTHS:
            records[name] = {"status": "insufficient_data", "parameters": None,
                             "reason": f"fewer than {MIN_POSITIVE_DEPTHS} positive read depths"}
            continue
        try:
            # Singular candidates may raise warnings while finding parameters.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                parameters = _parameters(name, positive)
            if not all(np.isfinite(value) for value in parameters.values()):
                raise ValueError("fit returned non-finite parameters")
            if parameters.get("scale", 1) <= 0:
                raise ValueError("fit returned a nonpositive scale")
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            records[name] = {"status": "failed", "parameters": None, "reason": str(exc)}
        else:
            records[name] = {"status": "ok", "parameters": parameters, "reason": None}
    return records

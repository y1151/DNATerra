"""Fit empirical read counts on a common integer sample space."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from scipy import optimize, stats


MODEL_NAMES = ("lognormal", "gamma", "normal", "weibull", "exponential",
               "poisson", "uniform", "nbinom", "beta")
PARAMETER_COUNTS = dict(zip(MODEL_NAMES, (2, 2, 2, 2, 1, 1, 2, 2, 4)))
MIN_POSITIVE_COUNTS = 10
MAX_EXACT_COUNT = 2**52 - 1
SCHEMA_VERSION = 1
logger = logging.getLogger(__name__)


def _distribution(name, parameters):
    if name == "uniform":
        return stats.randint(parameters["low"], parameters["high"] + 1)
    distribution = {
        "lognormal": stats.lognorm, "gamma": stats.gamma, "normal": stats.norm,
        "weibull": stats.weibull_min, "exponential": stats.expon,
        "poisson": stats.poisson, "nbinom": stats.nbinom, "beta": stats.beta,
    }[name]
    return distribution(**parameters)


def _is_discrete(name):
    return name in ("poisson", "nbinom", "uniform")


def _log_difference(log_large, log_small):
    """Return log(exp(log_large) - exp(log_small)) without cancellation."""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = log_large + np.log(-np.expm1(log_small - log_large))
    return np.where(log_large > log_small, result, -np.inf)


def _log_interval_mass(distribution, lower, upper):
    """Integrate each interval using the numerically safer tail."""
    upper_cdf = distribution.logcdf(upper)
    return np.where(
        upper_cdf <= np.log(0.5),
        _log_difference(upper_cdf, distribution.logcdf(lower)),
        _log_difference(distribution.logsf(lower), distribution.logsf(upper)),
    )


def _validate_minimum_count(minimum_count):
    if minimum_count not in (0, 1):
        raise ValueError("minimum_count must be 0 or 1")


def _log_support_mass(distribution, discrete, minimum_count=1):
    return distribution.logsf(minimum_count - (1 if discrete else 0.5))


def _log_count_probabilities(name, parameters, counts, *, minimum_count=1):
    distribution = _distribution(name, parameters)
    discrete = _is_discrete(name)
    normalizer = _log_support_mass(distribution, discrete, minimum_count)
    if not np.isfinite(normalizer):
        return np.full(counts.shape, -np.inf)
    if discrete:
        masses = distribution.logpmf(counts)
    else:
        masses = _log_interval_mass(distribution, counts - 0.5, counts + 0.5)
    return masses - normalizer


def count_probabilities(name, parameters, counts, *, minimum_count=1):
    """Return probabilities at individual integer counts on the chosen support."""
    _validate_minimum_count(minimum_count)
    counts = np.asarray(counts, dtype=float)
    if not np.all(np.isfinite(counts) & (counts >= minimum_count) &
                  (counts <= MAX_EXACT_COUNT) & (counts == np.floor(counts))):
        raise ValueError("counts must be integers within the selected exact count range")
    return np.exp(_log_count_probabilities(name, parameters, counts, minimum_count=minimum_count))


def count_bin_probabilities(name, parameters, edges, *, minimum_count=1):
    """Probabilities of integer bins [left, right) on the chosen support.

    Edges are increasing integers starting no earlier than minimum_count. A
    bin spanning counts a through b-1 integrates a rounded continuous model
    from a-0.5 through b-0.5.
    """
    _validate_minimum_count(minimum_count)
    edges = np.asarray(edges, dtype=float)
    if (edges.ndim != 1 or len(edges) < 2 or
            not np.all(np.isfinite(edges) & (edges >= minimum_count) & (edges <= MAX_EXACT_COUNT + 1)
                       & (edges == np.floor(edges))) or
            np.any(edges[1:] <= edges[:-1])):
        raise ValueError("count edges must be increasing integers in the selected exact count range")
    distribution = _distribution(name, parameters)
    discrete = _is_discrete(name)
    normalizer = _log_support_mass(distribution, discrete, minimum_count)
    if not np.isfinite(normalizer):
        raise ValueError(f"{name} has no probability on the selected count support")
    bounds = edges - (1 if discrete else 0.5)
    if name == "nbinom" and bounds[0] == -1:
        # Older SciPy releases cannot broadcast mixed negative and nonnegative
        # arguments to nbinom.logcdf. Bin zero starts at the distribution's support.
        first = distribution.logcdf(bounds[1])
        log_masses = np.r_[first, _log_interval_mass(distribution, bounds[1:-1], bounds[2:])]
    else:
        log_masses = _log_interval_mass(distribution, bounds[:-1], bounds[1:])
    return np.exp(log_masses - normalizer)


def covered_depth_density_curve(name, parameters, left, right):
    """Continuous density on histogram edges for positive rounded read counts.

    A bar on [a, b) represents the rounded counts a through b-1. In the
    underlying continuous distribution its bounds are a-0.5 and b-0.5.
    Return None when an endpoint within the displayed range has an
    unbounded density so callers can use a window-averaged density instead.
    """
    distribution = _distribution(name, parameters)
    limits = np.asarray(distribution.support())
    visible = limits[(limits >= left - 0.5) & (limits <= right - 0.5)]
    if np.any(~np.isfinite(distribution.pdf(visible))):
        return None

    log_mass = _log_support_mass(distribution, discrete=False, minimum_count=1)
    if not np.isfinite(log_mass):
        raise ValueError(f"{name} has no probability on the positive count support")
    # Quantile points resolve the peak even when a few reads have very high depths.
    survival = np.exp(log_mass) * np.linspace(1, 0, 500, endpoint=False)
    quantiles = distribution.isf(survival) + 0.5
    x = np.unique(np.r_[np.linspace(left, right, 500), np.clip(quantiles, left, right)])
    return x, np.exp(distribution.logpdf(x - 0.5) - log_mass)


def covered_depth_window_density_curve(name, parameters, edges):
    """Average a fitted density over a moving histogram-width window.

    The x-axis uses integer histogram edges; subtract 0.5 to obtain the
    bounds in the underlying continuous model for rounded read counts.
    """
    distribution = _distribution(name, parameters)
    log_mass = _log_support_mass(distribution, discrete=False, minimum_count=1)
    if not np.isfinite(log_mass):
        raise ValueError(f"{name} has no probability on the positive count support")

    width = float(np.median(np.diff(edges)))
    left = edges[0] + width / 2
    right = edges[-1] - width / 2
    # Extra points near the first and last windows resolve steep tails.
    t = np.linspace(0, 1, 450)
    x = np.unique(np.r_[np.linspace(left, right, 600),
                        left + (right - left) * t**3,
                        right - (right - left) * t**3])
    lower = x - 0.5 - width / 2
    upper = x - 0.5 + width / 2
    density = np.exp(_log_interval_mass(distribution, lower, upper) - log_mass) / width
    return x, density


def coverage_quantiles(name, parameters, probabilities):
    """Return integer quantiles on the same positive observation distribution."""
    q = np.asarray(probabilities, dtype=float)
    if not np.all(np.isfinite(q) & (q >= 0) & (q < 1)):
        raise ValueError("quantile probabilities must be in [0, 1)")
    if q.size == 0:
        return np.empty(q.shape, dtype=np.int64)

    if name == "uniform":
        first = max(1, int(parameters["low"]))
        size = int(parameters["high"]) - first + 1
        if size <= 0:
            raise ValueError("uniform has no positive-count probability")
        quantiles = []
        for probability in q.flat:
            numerator, denominator = float(probability).as_integer_ratio()
            # ceil(q * size) - 1, without rounding a large integer count.
            index = max(0, (numerator * size + denominator - 1) // denominator - 1)
            quantiles.append(first + index)
        if max(quantiles) > MAX_EXACT_COUNT:
            raise OverflowError("coverage quantile exceeds exact half-integer precision")
        return np.asarray(quantiles, dtype=np.int64).reshape(q.shape)

    distribution = _distribution(name, parameters)
    discrete = _is_discrete(name)
    normalizer = _log_support_mass(distribution, discrete)
    if not np.isfinite(normalizer):
        raise ValueError(f"{name} has no positive-count probability")
    target = normalizer + np.log1p(-q)
    offset = 0 if discrete else 0.5
    left_bound, _ = distribution.support()
    first = max(1, int(np.floor(left_bound + offset))) if np.isfinite(left_bound) else 1

    high = first
    if high > MAX_EXACT_COUNT:
        raise OverflowError("coverage quantile exceeds exact half-integer precision")
    while np.any(distribution.logsf(high + offset) > target):
        if high == MAX_EXACT_COUNT:
            raise OverflowError("coverage quantile exceeds exact half-integer precision")
        high = min(2 * high, MAX_EXACT_COUNT)
    lower = np.full(q.shape, first, dtype=np.int64)
    upper = np.full(q.shape, high, dtype=np.int64)
    while np.any(lower < upper):
        midpoint = (lower + upper) // 2
        below = distribution.logsf(midpoint + offset) > target
        lower = np.where(below, midpoint + 1, lower)
        upper = np.where(below, upper, midpoint)
    return np.where(q == 0, first, lower)


def _maximize(name, counts, frequencies, parameterize, starts, bounds, *, minimum_count=1):
    observation_count = frequencies.sum()

    def objective(vector):
        parameters = parameterize(vector)
        log_probs = _log_count_probabilities(name, parameters, counts, minimum_count=minimum_count)
        if not np.all(np.isfinite(log_probs)):
            return 1e100
        return -float(np.dot(frequencies, log_probs) / observation_count)

    starts = [np.clip(start, [item[0] for item in bounds], [item[1] for item in bounds])
              for start in starts]
    qualifying = []
    for start in starts:
        result = optimize.minimize(objective, start, method="L-BFGS-B", bounds=bounds,
                                   options={"maxiter": 350, "ftol": 1e-12, "gtol": 1e-8})
        if result.success and np.isfinite(result.fun) and result.fun < 1e90:
            qualifying.append(result)
    if not qualifying:
        start = min(starts, key=objective)
        result = optimize.minimize(objective, start, method="Powell", bounds=bounds,
                                   options={"maxiter": 300, "ftol": 1e-10})
        if result.success and np.isfinite(result.fun) and result.fun < 1e90:
            qualifying.append(result)
    if not qualifying:
        raise ValueError("conditional likelihood optimization did not converge")
    best = min(qualifying, key=lambda result: result.fun)
    if best.fun > min(objective(start) for start in starts) + 1e-8:
        raise ValueError("conditional likelihood optimization did not improve its starting points")
    at_limit = any(np.isclose(value, bound, atol=1e-6, rtol=0)
                   for value, limits in zip(best.x, bounds) for bound in limits)
    note = "optimum at a numerical search bound" if at_limit else None
    return parameterize(best.x), note


def _fit_parameters(name, counts, frequencies, *, minimum_count=1):
    mean = float(np.average(counts, weights=frequencies))
    variance = float(np.average((counts - mean)**2, weights=frequencies))
    std = np.sqrt(variance)
    max_depth = float(counts[-1])
    log_scale = (-18, np.log(max_depth) + 18)
    log_shape = (-16, 16)

    if name == "exponential":
        if minimum_count == 0:
            # The zero bin spans only half a unit on the exponential support.
            return _maximize(name, counts, frequencies,
                             lambda v: {"scale": float(np.exp(v[0]))},
                             [(np.log(mean),)], [log_scale], minimum_count=minimum_count)
        # Conditional rounded exponential is geometric on 1, 2, ...
        return {"scale": float(-1 / np.log1p(-1 / mean))}, None
    if name == "poisson":
        if minimum_count == 0:
            return {"mu": mean}, None
        # Its conditional mean is λ / (1 - exp(-λ)).
        root = optimize.brentq(lambda lam: lam / -np.expm1(-lam) - mean, 1e-14, mean)
        return {"mu": float(root)}, None
    if name == "uniform":
        # The shortest integer support containing all observations is its MLE.
        return {"low": int(counts[0]), "high": int(counts[-1])}, "support fitted from sample endpoints"
    if name == "lognormal":
        # Use the midpoint of the feasible zero bin only for initialization.
        sample_logs = np.log(np.where(counts == 0, 0.25, counts))
        log_mean = np.average(sample_logs, weights=frequencies)
        log_std = np.sqrt(np.average((sample_logs - log_mean)**2, weights=frequencies))
        return _maximize(name, counts, frequencies,
                         lambda v: {"s": float(np.exp(v[0])), "scale": float(np.exp(v[1]))},
                         [(np.log(log_std), log_mean), (-0.3, np.log(mean))],
                         [log_shape, log_scale], minimum_count=minimum_count)
    if name == "gamma":
        shape = mean**2 / variance
        scale = variance / mean
        return _maximize(name, counts, frequencies,
                         lambda v: {"a": float(np.exp(v[0])), "scale": float(np.exp(v[1]))},
                         [(np.log(shape), np.log(scale)), (0, np.log(mean))],
                         [log_shape, log_scale], minimum_count=minimum_count)
    if name == "normal":
        # Normalize the location and scale for the optimizer only.
        return _maximize(name, counts, frequencies,
                         lambda v: {"loc": float(v[0] * mean), "scale": float(np.exp(v[1]) * mean)},
                         [(1, np.log(std / mean)), (0, np.log(1.5)), (-3, np.log(2.5))],
                         [(-1e4, max(3, max_depth / mean + 1)), (-18, 18)],
                         minimum_count=minimum_count)
    if name == "weibull":
        shape = max(0.1, (std / mean)**-1.086)
        return _maximize(name, counts, frequencies,
                         lambda v: {"c": float(np.exp(v[0])), "scale": float(np.exp(v[1]))},
                         [(np.log(shape), np.log(mean)), (0, np.log(mean))],
                         [log_shape, log_scale], minimum_count=minimum_count)
    if name == "nbinom":
        shape = mean**2 / max(variance - mean, mean * 0.01)

        def parameters(v):
            size, unconditional_mean = np.exp(v)
            return {"n": float(size), "p": float(size / (size + unconditional_mean))}

        return _maximize(name, counts, frequencies, parameters,
                         [(np.log(shape), np.log(mean)), (0, np.log(mean))],
                         [log_shape, log_scale], minimum_count=minimum_count)
    if name == "beta":
        # Search both support limits alongside both shape parameters. The
        # support must extend into the first and last occupied rounding bins.
        left_inside = float(counts[0]) + 0.5
        right_inside = max_depth - 0.5

        def parameters(v):
            a, b, left_pad, right_pad = np.exp(v)
            return {"a": float(a), "b": float(b), "loc": float(left_inside - left_pad),
                    "scale": float(right_inside - left_inside + left_pad + right_pad)}

        result, note = _maximize(name, counts, frequencies, parameters,
                                 [(0, 0, 0, 0), (-0.7, 0.7, 0, 0), (0.7, -0.7, 0, 0),
                                  (0.7, 0.7, np.log(std + 1), np.log(std + 1))],
                                 [log_shape, log_shape,
                                  (-12, np.log(max_depth) + 5), (-12, np.log(max_depth) + 5)],
                                 minimum_count=minimum_count)
        support_note = "both support limits fitted jointly with the shape parameters"
        return result, f"{support_note}; {note}" if note else support_note
    raise ValueError(f"unknown coverage model: {name}")


def fit_coverage(read_depth, *, minimum_count=1):
    """Fit all candidates on the same rounded count support."""
    _validate_minimum_count(minimum_count)
    data = np.asarray(read_depth, dtype=float)
    if (data.ndim != 1 or
            not np.all(np.isfinite(data) & (data >= 0) & (data <= MAX_EXACT_COUNT)
                       & (data == np.floor(data)))):
        raise ValueError("read depths must be a one-dimensional array of nonnegative integer counts")
    observed = data[data >= minimum_count]
    counts, frequencies = np.unique(observed, return_counts=True)
    support = "positive" if minimum_count == 1 else "nonnegative"
    result = {"schema_version": SCHEMA_VERSION, "sample_size": int(observed.size),
              "observation": f"{support} integer read count",
              "criterion": f"AIC of the {support} rounded-count likelihood",
              "best_model": None, "models": {}}

    insufficient = None
    if observed.size < MIN_POSITIVE_COUNTS:
        insufficient = f"fewer than {MIN_POSITIVE_COUNTS} {support} reference counts"
    elif len(counts) < 2:
        insufficient = f"only one distinct {support} read count"
    for name in MODEL_NAMES:
        parameter_count = PARAMETER_COUNTS[name]
        model = {"status": "insufficient_data" if insufficient else "failed", "parameters": None,
                 "parameter_count": parameter_count, "log_likelihood": None, "aic": None,
                 "delta_aic": None, "rank": None, "reason": insufficient, "note": None}
        result["models"][name] = model
        if insufficient:
            continue
        try:
            parameters, note = _fit_parameters(name, counts, frequencies,
                                               minimum_count=minimum_count)
            log_probs = _log_count_probabilities(name, parameters, counts,
                                                 minimum_count=minimum_count)
            log_likelihood = float(np.dot(frequencies, log_probs))
            if not np.isfinite(log_likelihood):
                raise ValueError("conditional count likelihood is not finite")
        except (ValueError, OverflowError, FloatingPointError, RuntimeError) as exc:
            model["reason"] = str(exc)
            logger.warning("Unable to fit empirical coverage model %s: %s", name, exc)
        else:
            model.update(status="ok", parameters=parameters, log_likelihood=log_likelihood,
                         aic=2 * parameter_count - 2 * log_likelihood, note=note)

    ranked = sorted((model["aic"], name) for name, model in result["models"].items()
                    if model["status"] == "ok")
    if ranked:
        result["best_model"] = ranked[0][1]
        best_aic = ranked[0][0]
        for rank, (aic, name) in enumerate(ranked, start=1):
            result["models"][name].update(rank=rank, delta_aic=aic - best_aic)
    return result


def write_coverage_fit(result, path):
    """Write the authoritative fit artifact consumed by both figure types."""
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Fit a legacy read-depth NPZ without realigning reads")
    parser.add_argument("--input", type=Path, required=True, help="Saved read_coverage_depth_<sample>.npz")
    parser.add_argument("--output", type=Path, required=True, help="New coverage_fit_<sample>.json")
    args = parser.parse_args()
    if args.output.resolve() == args.input.resolve():
        parser.error("choose a different output path from the input NPZ")
    with np.load(args.input, allow_pickle=False) as archive:
        result = fit_coverage(archive["read_depth"])
    write_coverage_fit(result, args.output)


if __name__ == "__main__":
    main()

"""Build cumulative weights for selecting simulated bases."""

import numpy as np


def compile_base_cdf(raw, shape: tuple[int, ...], *, substitution: bool = False) -> np.ndarray:
    """Validate and accumulate bias weights, preserving empty conditions."""
    weights = np.asarray(raw)
    if np.iscomplexobj(weights):
        raise ValueError("Base bias weights must be real")
    weights = weights.astype(np.float64, copy=True)
    if weights.shape != shape or not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError(f"Expected finite nonnegative base bias weights of shape {shape}")
    if substitution:
        indices = np.arange(4)
        weights[..., indices, indices] = 0

    # Avoid overflow on unnormalized weights and keep empty rows identifiable.
    maxima = weights.max(axis=-1, keepdims=True)
    np.divide(weights, maxima, out=weights, where=maxima > 0)
    cumulative = weights.cumsum(axis=-1)
    cumulative.flags.writeable = False
    return cumulative

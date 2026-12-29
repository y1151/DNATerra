"""Compile per-position IDS probabilities for global event planning."""

from math import isfinite

import numpy as np
from scipy.interpolate import CubicSpline


def _resize_rate(rates: np.ndarray, seq_length: int) -> np.ndarray:
    if len(rates) == seq_length:
        return rates
    if len(rates) == 1:
        return np.full(seq_length, rates[0], dtype=np.float64)
    if seq_length == 1:
        # The only remaining coordinate is the first reference base.
        return np.array([rates[0]], dtype=np.float64)

    x_original = np.arange(len(rates))
    x_target = np.linspace(0, len(rates) - 1, seq_length)
    interpolated = np.maximum(CubicSpline(x_original, rates, bc_type="natural")(x_target), 0)
    interpolated[0] = rates[0]
    interpolated[-1] = rates[-1]
    return interpolated


def _rescale_rates(rates: np.ndarray, targets: tuple[float, ...]) -> None:
    if len(targets) not in (1, 3) or any(
        not isfinite(target) or not 0 <= target <= 1 for target in targets
    ) or sum(targets) > 1:
        raise ValueError("Error overrides must be one or three probabilities in [0, 1], totaling at most 1")

    if len(targets) == 1:
        groups = ((rates, targets[0], float(rates.sum(axis=1).mean()), "total"),)
    else:
        groups = (
            (rates[:, column], target, float(rates[:, column].mean()), name)
            for column, (target, name) in enumerate(zip(targets, ("substitution", "insertion", "deletion")))
        )
    for group, target, current, name in groups:
        if target == 0:
            group.fill(0)
        elif current <= 0:
            raise ValueError(f"Cannot apply a positive {name} override to a zero empirical rate")
        else:
            group /= current
            group *= target


def compile_position_rates(
    profile_id: str,
    columns: tuple[np.ndarray, np.ndarray, np.ndarray],
    measured: np.ndarray,
    seq_length: int,
    targets: tuple[float, ...] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resize and scale empirical IDS rates on the target reference coordinates."""
    if any(column.shape != measured.shape for column in columns):
        raise ValueError(f"{profile_id}: inconsistent position rate lengths")
    if not np.allclose(np.add.reduce(columns), measured, rtol=1e-7, atol=1e-9):
        raise ValueError(f"{profile_id}: total position rates do not match the IDS rate sum")

    rates = np.column_stack([_resize_rate(column, seq_length) for column in columns])
    if targets is not None:
        _rescale_rates(rates, targets)
    type_cdf = rates.cumsum(axis=1)
    total_rates = type_cdf[:, -1].copy()
    if not np.all(np.isfinite(rates)) or np.any(rates < 0) or np.any(total_rates > 1 + 1e-12):
        raise ValueError(f"{profile_id}: compiled position probabilities must be finite and in [0, 1]")
    total_rates = np.minimum(total_rates, 1)
    total_rates.flags.writeable = False
    type_cdf.flags.writeable = False
    return total_rates, type_cdf

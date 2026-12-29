"""Read the stored inputs that describe one empirical noise profile."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np

from ..utils.paths import SOURCE_DIR
from .provenance import FileFingerprint


_PROFILE_DIR = SOURCE_DIR / "profiles"
_PROFILE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


@dataclass(frozen=True)
class RawProfile:
    profile_id: str
    empirical_mean: float
    empirical_cv: float
    covered_references: int
    total_references: int
    position_rates: tuple[np.ndarray, np.ndarray, np.ndarray]
    measured_total_rates: np.ndarray
    substitution_weights: np.ndarray
    insertion_weights: np.ndarray
    kmer_substitution_weights: np.ndarray | None
    kmer_insertion_weights: np.ndarray | None
    fingerprints: dict[str, FileFingerprint] = field(default_factory=dict)


def _profile_path(profile_id: str, prefix: str) -> Path:
    return _PROFILE_DIR / f"{prefix}_{profile_id}.npz"


@contextmanager
def _read_archive(profile_id: str, prefix: str, fingerprints: dict[str, FileFingerprint]):
    path = _profile_path(profile_id, prefix).resolve()
    data = path.read_bytes()
    fingerprints[prefix] = FileFingerprint(path, len(data), sha256(data).hexdigest())
    archive = np.load(BytesIO(data), allow_pickle=False)
    if isinstance(archive, np.ndarray):
        raise ValueError(f"{path}: expected an NPZ archive")
    with archive:
        yield archive


def _read_scalar(profile, field: str) -> float:
    value = np.asarray(profile[field])
    if value.ndim != 0 or value.dtype.kind not in "fiu" or not isfinite(float(value)):
        raise ValueError(f"Expected a finite real scalar for profile field {field!r}")
    return float(value)


def _read_count(profile, field: str) -> int:
    value = np.asarray(profile[field])
    if value.ndim != 0 or value.dtype.kind not in "iu" or value < 0:
        raise ValueError(f"Expected a nonnegative integer for profile field {field!r}")
    return int(value)


def _read_coverage(
    profile_id: str, fingerprints: dict[str, FileFingerprint]
) -> tuple[float, float, int, int]:
    prefix = "read_coverage_depth"
    try:
        with _read_archive(profile_id, prefix, fingerprints) as raw:
            mean = _read_scalar(raw, "avg_coverage")
            cv = _read_scalar(raw, "cv")
            covered = _read_count(raw, "covered_ref_count")
            total = _read_count(raw, "total_ref_count")
            if mean < 1:
                raise ValueError("avg_coverage must be at least 1")
            if cv < 0:
                raise ValueError("cv must be nonnegative")
            if not 0 < covered <= total:
                raise ValueError("Expected 0 < covered_ref_count <= total_ref_count")
    except FileNotFoundError as error:
        raise FileNotFoundError(error.errno, f"{profile_id}: missing coverage archive", error.filename) from error
    except (BadZipFile, EOFError, KeyError, ValueError) as error:
        raise ValueError(f"{profile_id}: invalid coverage archive: {error}") from error
    return mean, cv, covered, total


def _read_rates(raw, field: str) -> np.ndarray:
    values = np.asarray(raw[field])
    if np.iscomplexobj(values):
        raise ValueError(f"{field} must be real")
    rates = values.astype(np.float64, copy=False)
    if rates.ndim != 1 or not rates.size or not np.all(np.isfinite(rates)) or np.any(rates < 0):
        raise ValueError(f"{field} must be a nonempty vector of finite nonnegative rates")
    return rates


def _read_bias(raw, field: str, expected_shape: tuple[int, ...]) -> np.ndarray:
    weights = np.asarray(raw[field])
    if np.iscomplexobj(weights):
        raise ValueError("Base bias weights must be real")
    if weights.shape != expected_shape:
        raise ValueError(f"Expected finite nonnegative base bias weights of shape {expected_shape}")
    return weights


def _validate_profile_id(profile_id: str) -> None:
    if not isinstance(profile_id, str) or not _PROFILE_ID.fullmatch(profile_id):
        raise ValueError(f"Invalid profile ID: {profile_id!r}")


def available_profiles() -> list[str]:
    """Return IDs of the bundled coverage profiles."""
    prefix = "read_coverage_depth_"
    return sorted(
        profile_id for path in _PROFILE_DIR.glob(f"{prefix}*.npz")
        if path.is_file() and _PROFILE_ID.fullmatch(profile_id := path.stem.removeprefix(prefix))
    )


def read_profile_sources() -> dict:
    """Read the bundled study and sample metadata for the profile browser."""
    with (_PROFILE_DIR / "source_metadata.json").open(encoding="utf-8") as source:
        return json.load(source)


def read_observed_depth_histogram(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a statistics archive and group its positive depths in memory."""
    try:
        archive = np.load(path, allow_pickle=False)
        if isinstance(archive, np.ndarray):
            raise ValueError("Expected a read-depth NPZ archive")
        with archive:
            field = "all_read_depth" if "all_read_depth" in archive else "read_depth"
            read_depths = archive[field]
    except (BadZipFile, KeyError, ValueError) as error:
        raise ValueError(f"{path}: could not read the observed read depths") from error
    if read_depths.ndim != 1 or read_depths.dtype.kind not in "iu" or np.any(read_depths < 0):
        raise ValueError(f"{path}: {field} must contain nonnegative integer read depths")
    if field == "read_depth" and np.any(read_depths == 0):
        raise ValueError(f"{path}: {field} must contain positive integer read depths")
    positive = read_depths[read_depths > 0]
    if not positive.size:
        raise ValueError(f"{path}: no positive read depths were found")
    depths, counts = np.unique(positive, return_counts=True)
    return depths.astype(np.uint64, copy=False), counts.astype(np.uint64, copy=False)


def read_profile(profile_id: str, *, use_kmer: bool) -> RawProfile:
    """Read the required profile archives and optional k-mer bias."""
    _validate_profile_id(profile_id)

    fingerprints = {}
    mean, cv, covered_references, total_references = _read_coverage(profile_id, fingerprints)

    with _read_archive(profile_id, "per_position_error_rates", fingerprints) as raw:
        columns = (
            _read_rates(raw, "substitution_rate"),
            _read_rates(raw, "insertion_rate"),
            _read_rates(raw, "deletion_rate"),
        )
        measured = _read_rates(raw, "total_error_rate")

    with _read_archive(profile_id, "error_bias", fingerprints) as raw:
        substitutions = _read_bias(raw, "substitution", (4, 4))
        insertions = _read_bias(raw, "insertion", (4,))

    kmer_substitutions = kmer_insertions = None
    if use_kmer:
        with _read_archive(profile_id, "error_bias_kmer", fingerprints) as raw:
            kmer_substitutions = _read_bias(raw, "substitution", (64, 4, 4))
            kmer_insertions = _read_bias(raw, "insertion", (64, 4, 4))

    return RawProfile(
        profile_id=profile_id,
        empirical_mean=mean,
        empirical_cv=cv,
        covered_references=covered_references,
        total_references=total_references,
        fingerprints=fingerprints,
        position_rates=columns,
        measured_total_rates=measured,
        substitution_weights=substitutions,
        insertion_weights=insertions,
        kmer_substitution_weights=kmer_substitutions,
        kmer_insertion_weights=kmer_insertions,
    )

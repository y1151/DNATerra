"""User parameters for the two simulation modes."""

from dataclasses import dataclass, field, replace
from math import isfinite
from numbers import Integral
from pathlib import Path
from types import EllipsisType

import numpy as np

from ..model.read_depth_distribution import FIXED_CV_DISTRIBUTIONS
from .settings import (
    ANNOTATION_MODES, DEPTH_DISTRIBUTIONS, OUTPUT_LAYOUTS, OUTPUT_ORDERS, Settings, get_settings,
)


@dataclass(frozen=True)
class OutputOptions:
    """Output overrides, resolved against the settings of the enclosing run."""

    annotations: str | None = None
    order: str | None = None
    layout: str | None = None
    shuffle_window_chunks: int | None = None
    ref_counts: bool | None = None
    fasta_buffer_bytes: int | None = field(default=None, kw_only=True)
    annotation_buffer_bytes: int | None = field(default=None, kw_only=True)

    def __post_init__(self):
        for value, allowed in (
            (self.annotations, ANNOTATION_MODES),
            (self.order, OUTPUT_ORDERS),
            (self.layout, OUTPUT_LAYOUTS),
        ):
            if value is not None and value not in allowed:
                raise ValueError(f"Expected one of {allowed}, got {value!r}")
        for name in ("shuffle_window_chunks", "fasta_buffer_bytes", "annotation_buffer_bytes"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))


    def resolve(self, settings: Settings) -> "OutputOptions":
        names = ("annotations", "order", "layout", "shuffle_window_chunks",
                 "ref_counts", "fasta_buffer_bytes", "annotation_buffer_bytes")
        defaults = {name: getattr(settings, name) for name in names if getattr(self, name) is None}
        return replace(self, **defaults) if defaults else self


@dataclass(frozen=True)
class RunSpec:
    """Effective run parameters resolved from one settings snapshot."""

    reference: Path
    output: Path
    reference_count: int = field(kw_only=True)
    seed: int | None = None
    workers: int | None = None
    reads_per_chunk: int | None = None
    output_options: OutputOptions = field(default_factory=OutputOptions)
    progress: bool | None = None
    timestamp_suffix: bool | None = None
    settings: Settings = field(default_factory=get_settings, kw_only=True, repr=False)
    resume: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "reference", Path(self.reference))
        object.__setattr__(self, "output", Path(self.output))
        for name in ("seed", "workers", "reads_per_chunk", "progress", "timestamp_suffix"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, getattr(self.settings, name))
        object.__setattr__(self, "output_options", self.output_options.resolve(self.settings))
        for name, minimum, maximum in (
            ("reference_count", 1, None),
            ("seed", 0, None),
            ("workers", 1, None),
            ("reads_per_chunk", 1, np.iinfo(np.int32).max),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
            if maximum is not None and value > maximum:
                raise ValueError(f"{name} must be <= {maximum}")
            object.__setattr__(self, name, int(value))


@dataclass(frozen=True)
class ProfileSpec:
    """Profile overrides. An explicit None selects empirical values where applicable."""

    profile_id: str
    dist: str
    mean: float | None | EllipsisType = ...
    cv: float | None | EllipsisType = ...
    dropout: float | None | EllipsisType = ...
    use_kmer: bool | None = None
    error_rates: tuple[float, ...] | None | EllipsisType = ...
    beta_min: float | None | EllipsisType = ...
    beta_max: float | None | EllipsisType = ...

    def __post_init__(self):
        if not isinstance(self.dist, str) or self.dist.lower() not in DEPTH_DISTRIBUTIONS:
            raise ValueError("Specify a read-depth distribution from " + ", ".join(DEPTH_DISTRIBUTIONS))
        object.__setattr__(self, "dist", self.dist.lower())
        for name in ("mean", "cv", "dropout", "beta_min", "beta_max"):
            value = getattr(self, name)
            if value is not ... and value is not None and not isfinite(value):
                raise ValueError(f"{name} must be finite")
        rates = self.error_rates
        if rates is not ... and rates is not None and not all(map(isfinite, rates)):
            raise ValueError("error_rates must be finite")

    def resolve(self, settings: Settings) -> "ProfileSpec":
        configured = {
            "mean": settings.profile_mean,
            "cv": None if self.dist in FIXED_CV_DISTRIBUTIONS else settings.profile_cv,
            "dropout": settings.profile_dropout,
            "error_rates": settings.profile_error_rates,
            "beta_min": settings.profile_beta_min if self.dist == "beta" else None,
            "beta_max": settings.profile_beta_max if self.dist == "beta" else None,
        }
        defaults = {name: value for name, value in configured.items() if getattr(self, name) is ...}
        if self.use_kmer is None:
            defaults["use_kmer"] = settings.profile_use_kmer
        return replace(self, **defaults) if defaults else self


@dataclass(frozen=True)
class ExplicitSpec:
    copies: Path
    events: Path | None = None

    def __post_init__(self):
        object.__setattr__(self, "copies", Path(self.copies))
        if self.events is not None:
            object.__setattr__(self, "events", Path(self.events))

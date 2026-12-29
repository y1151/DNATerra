"""Read the simulator settings from src/config.ini."""

from configparser import ConfigParser, Error as ConfigError
from dataclasses import dataclass
from functools import cache
from math import isfinite
from pathlib import Path

from ..utils.paths import SOURCE_DIR


CONFIG_PATH = SOURCE_DIR / "config.ini"
DEFAULT_SHUFFLE_PARALLEL_BYTES = 8 * 1024**3
DEFAULT_MERGE_BACKEND = "buffered"
DEFAULT_MERGE_MAX_WORKERS = 8
MERGE_BACKENDS = ("buffered", "auto")
ANNOTATION_MODES = ("none", "source", "edits")
OUTPUT_ORDERS = ("planned", "shuffled", "both")
OUTPUT_LAYOUTS = ("chunks", "merged")
DEPTH_DISTRIBUTIONS = (
    "lognormal", "gamma", "normal", "weibull", "exponential", "poisson",
    "uniform", "nbinom", "beta",
)


@dataclass(frozen=True)
class Settings:
    seed: int
    workers: int
    reads_per_chunk: int
    profile_id: str | None
    profile_mean: float | None
    profile_cv: float | None
    profile_dropout: float | None
    profile_use_kmer: bool
    profile_error_rates: tuple[float, ...] | None
    profile_beta_min: float | None
    profile_beta_max: float | None
    default_beta_min: float
    default_beta_max_multiplier: float
    annotations: str
    order: str
    layout: str
    ref_counts: bool
    progress: bool
    timestamp_suffix: bool
    shuffle_window_chunks: int
    shuffle_open_input_chunks: int
    shuffle_max_buffered_bytes: int
    copy_count_batch_size: int
    binomial_read_threshold: int
    worker_prefetch_factor: int
    chunk_io_retries: int
    progress_interval_seconds: float
    cleanup_retry_delays_seconds: tuple[float, ...]
    fasta_buffer_bytes: int
    annotation_buffer_bytes: int
    merge_buffer_bytes: int
    shuffle_max_parallel_bytes: int = DEFAULT_SHUFFLE_PARALLEL_BYTES
    merge_backend: str = DEFAULT_MERGE_BACKEND
    merge_max_workers: int = DEFAULT_MERGE_MAX_WORKERS

    @property
    def source_file(self) -> Path | None:
        """Return the INI that was read to create this settings snapshot."""
        return getattr(self, "_source_file", None)


@cache
def get_settings() -> Settings:
    """Load and validate the configuration once for this process."""
    parser = ConfigParser(interpolation=None, inline_comment_prefixes=("#", ";"))

    def integer(section, option, minimum=1, maximum=None):
        value = parser.getint(section, option)
        if value < minimum or (maximum is not None and value > maximum):
            bounds = f"at least {minimum}" if maximum is None else f"between {minimum} and {maximum}"
            raise ValueError(f"[{section}] {option} must be {bounds}")
        return value

    def number(section, option, *, optional=False):
        raw = parser.get(section, option)
        if optional and not raw:
            return None
        value = float(raw)
        if not isfinite(value):
            raise ValueError(f"[{section}] {option} must be finite")
        return value

    def numbers(section, option):
        values = tuple(float(value) for value in parser.get(section, option).replace(",", " ").split())
        if any(not isfinite(value) or value < 0 for value in values):
            raise ValueError(f"[{section}] {option} must contain finite, nonnegative numbers")
        return values

    def choice(section, option, choices, *, fallback=None):
        if fallback is None:
            value = parser.get(section, option).lower()
        else:
            value = parser.get(section, option, fallback=fallback).lower()
        if value not in choices:
            raise ValueError(f"[{section}] {option} must be one of {', '.join(choices)}")
        return value

    try:
        with CONFIG_PATH.open(encoding="utf-8-sig") as stream:
            parser.read_file(stream)
        rates = numbers("profile", "error_rate_per_mille")
        if len(rates) not in (0, 1, 3) or sum(rates) > 1000:
            raise ValueError("[profile] error_rate_per_mille requires one or three rates totaling at most 1000")
        beta_multiplier = number("profile", "default_beta_max_multiplier")
        if beta_multiplier <= 1:
            raise ValueError("[profile] default_beta_max_multiplier must exceed 1")
        progress_interval = number("execution", "progress_interval_seconds")
        if progress_interval < 0:
            raise ValueError("[execution] progress_interval_seconds must be nonnegative")
        shuffle_parallel_bytes = parser.getint("shuffle", "max_parallel_bytes", fallback=DEFAULT_SHUFFLE_PARALLEL_BYTES)
        if shuffle_parallel_bytes < 1:
            raise ValueError("[shuffle] max_parallel_bytes must be at least 1")
        merge_max_workers = parser.getint("merge", "max_workers", fallback=DEFAULT_MERGE_MAX_WORKERS)
        if merge_max_workers < 1:
            raise ValueError("[merge] max_workers must be at least 1")
        settings = Settings(
            seed=integer("simulation", "seed", minimum=0),
            workers=integer("simulation", "workers"),
            reads_per_chunk=integer("simulation", "reads_per_chunk", maximum=2**31 - 1),
            profile_id=parser.get("profile", "profile_id") or None,
            profile_mean=number("profile", "mean", optional=True),
            profile_cv=number("profile", "cv", optional=True),
            profile_dropout=number("profile", "dropout", optional=True),
            profile_use_kmer=parser.getboolean("profile", "use_kmer"),
            profile_error_rates=tuple(rate / 1000.0 for rate in rates) if rates else None,
            profile_beta_min=number("profile", "beta_min", optional=True),
            profile_beta_max=number("profile", "beta_max", optional=True),
            default_beta_min=number("profile", "default_beta_min"),
            default_beta_max_multiplier=beta_multiplier,
            annotations=choice("output", "annotations", ANNOTATION_MODES),
            order=choice("output", "order", OUTPUT_ORDERS),
            layout=choice("output", "layout", OUTPUT_LAYOUTS),
            ref_counts=parser.getboolean("output", "ref_counts"),
            progress=parser.getboolean("output", "progress"),
            timestamp_suffix=parser.getboolean("output", "timestamp_suffix"),
            shuffle_window_chunks=integer("shuffle", "window_chunks"),
            shuffle_open_input_chunks=integer("shuffle", "open_input_chunks"),
            shuffle_max_buffered_bytes=integer("shuffle", "max_buffered_bytes", minimum=0),
            copy_count_batch_size=integer("planning", "copy_count_batch_size"),
            binomial_read_threshold=integer("planning", "binomial_read_threshold"),
            worker_prefetch_factor=integer("execution", "worker_prefetch_factor"),
            chunk_io_retries=integer("execution", "chunk_io_retries", minimum=0),
            progress_interval_seconds=progress_interval,
            cleanup_retry_delays_seconds=numbers("execution", "cleanup_retry_delays_seconds"),
            fasta_buffer_bytes=integer("buffers", "fasta_bytes"),
            annotation_buffer_bytes=integer("buffers", "annotation_bytes"),
            merge_buffer_bytes=integer("buffers", "merge_bytes"),
            shuffle_max_parallel_bytes=shuffle_parallel_bytes,
            merge_backend=choice("merge", "backend", MERGE_BACKENDS, fallback=DEFAULT_MERGE_BACKEND),
            merge_max_workers=merge_max_workers,
        )
        # Keep file provenance separate from the dataclass values.
        object.__setattr__(settings, "_source_file", CONFIG_PATH)
        return settings
    except (ConfigError, OSError, ValueError) as error:
        raise ValueError(f"Cannot load settings from {CONFIG_PATH}: {error}") from error

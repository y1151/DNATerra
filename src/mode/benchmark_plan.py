"""Prepare and reopen an immutable global profile plan for the Slurm benchmark."""

from contextlib import contextmanager
from dataclasses import asdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ..generation.sampling import ProfileEventSource
from ..io.parameters import ProfileSpec, RunSpec
from ..io.provenance import capture_run_provenance
from ..io.reference import ReferenceInfo, scan_reference
from ..io.reports import write_run_manifest
from ..model.positive_read_depth import PositiveDepthDistribution
from ..model.profile import CompiledProfile
from ..planning.event_budgets import EventBudgets
from ..planning.partition_processing_range import ChunkPlan
from .normal_mode import prepare_profile_run


_PROFILE_ARRAYS = (
    "total_rates", "type_cdf", "substitution_cdf", "insertion_cdf",
    "kmer_substitution_cdf", "kmer_insertion_cdf",
)
_MODEL_ARRAYS = "profile_arrays.npz"
_FORMAT = 1


def _reference_fingerprint(reference):
    fingerprint = asdict(reference.fingerprint)
    fingerprint.pop("path")
    return fingerprint


def _file_metadata(path):
    info = path.stat()
    return {"bytes": info.st_size, "mtime_ns": info.st_mtime_ns, "inode": info.st_ino}


def _plan_parameters(common):
    return {
        "seed": common.seed,
        "reference_count": common.reference_count,
        "reads_per_chunk": common.reads_per_chunk,
        "output_options": asdict(common.output_options),
    }


def _runtime_identity():
    provenance = capture_run_provenance()
    return {"runtime": provenance["runtime"], "source_sha256": provenance["source"]["tree_sha256"]}


def _write_profile(profile, directory):
    values = asdict(profile)
    arrays = {name: values.pop(name) for name in _PROFILE_ARRAYS}
    np.savez(directory / _MODEL_ARRAYS, **{name: data for name, data in arrays.items() if data is not None})
    fraction = values["_dropout_fraction"]
    values["_dropout_fraction"] = [fraction.numerator, fraction.denominator]
    return values


def _read_profile(directory, description):
    values = dict(description)
    values["depth_distribution"] = PositiveDepthDistribution(**values["depth_distribution"])
    values["_dropout_fraction"] = Fraction(*values["_dropout_fraction"])
    with np.load(directory / _MODEL_ARRAYS, allow_pickle=False) as arrays:
        values.update({name: arrays[name] if name in arrays else None for name in _PROFILE_ARRAYS})
    return CompiledProfile(**values)


def prepare_plan(directory: Path, common: RunSpec, profile_spec: ProfileSpec, *, build_plan=None) -> dict:
    """Persist one full reference plan and publish it only when it is complete."""
    directory = Path(directory)
    started = perf_counter()
    stages = {}

    @contextmanager
    def stage(name):
        phase_start = perf_counter()
        if common.progress:
            print(f"[{name}] started", file=sys.stderr, flush=True)
        yield
        stages[name] = perf_counter() - phase_start
        if common.progress:
            print(f"[{name}] completed in {stages[name]:.2f} s", file=sys.stderr, flush=True)

    if directory.exists():
        raise FileExistsError(f"Global plan already exists at {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent, prefix=".global-plan-") as temporary:
        ready = Path(temporary) / "ready"
        ready.mkdir()
        inputs = {}
        profile_spec = profile_spec.resolve(common.settings)
        prepared = prepare_profile_run(common, profile_spec, ready, stage=stage, record_inputs=inputs.update,
                                       build_plan=build_plan)
        plan, budgets = prepared.plan, prepared.budgets
        (ready / "copy_counts.bin").unlink(missing_ok=True)
        profile = _write_profile(prepared.profile, ready)
        paths = [plan.chunks_path, plan.ranges_path, ready / _MODEL_ARRAYS]
        if budgets is not None:
            paths.append(budgets.path)
        record = {
            "format": _FORMAT,
            "parameters": _plan_parameters(common),
            "profile_spec": asdict(profile_spec),
            "reference": _reference_fingerprint(prepared.reference),
            "profile_inputs": {
                name: {"sha256": info.sha256, "bytes": info.size_bytes}
                for name, info in inputs["profile"].items()
            },
            "profile": profile,
            "profile_arrays_sha256": sha256((ready / _MODEL_ARRAYS).read_bytes()).hexdigest(),
            "runtime": _runtime_identity(),
            "files": {path.relative_to(ready).as_posix(): _file_metadata(path) for path in paths},
            "plan": {
                **asdict(plan),
                "chunks_path": plan.chunks_path.relative_to(ready).as_posix(),
                "ranges_path": plan.ranges_path.relative_to(ready).as_posix(),
            },
            "budgets": (
                {**asdict(budgets), "path": budgets.path.relative_to(ready).as_posix()}
                if budgets is not None else None
            ),
            "covered_references": prepared.covered,
            "covered_cv": prepared.covered_cv,
            "stages_seconds": stages,
            "elapsed_seconds": perf_counter() - started,
        }
        write_run_manifest(ready, record)
        ready.rename(directory)
    return record


def open_plan(directory: Path, common: RunSpec) -> tuple[ReferenceInfo, ChunkPlan, ProfileEventSource | None]:
    """Restore the global plan and verify that this rank uses the prepared run settings."""
    directory = Path(directory)
    record = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    if record["format"] != _FORMAT or record["parameters"] != _plan_parameters(common):
        raise ValueError("Global plan parameters differ from the rank's run settings")
    if record["runtime"] != _runtime_identity():
        raise ValueError("Simulator source or dependencies differ from the global plan")
    reference = scan_reference(common.reference, common.reference_count)
    if record["reference"] != _reference_fingerprint(reference):
        raise ValueError("Reference FASTA differs from the global plan")
    for name, info in record["files"].items():
        if _file_metadata(directory / name) != info:
            raise ValueError(f"Prepared plan file changed: {name}")
    if sha256((directory / _MODEL_ARRAYS).read_bytes()).hexdigest() != record["profile_arrays_sha256"]:
        raise ValueError("Prepared profile arrays changed")
    plan = record["plan"]
    plan = ChunkPlan(plan["total_reads"], plan["n_chunks"], directory / plan["chunks_path"],
                     directory / plan["ranges_path"])
    budgets = record["budgets"]
    if budgets is None:
        return reference, plan, None
    budgets = EventBudgets(**(budgets | {"path": directory / budgets["path"]}))
    return reference, plan, ProfileEventSource(_read_profile(directory, record["profile"]), budgets)

"""Own one resumable workspace and publish the completed run as a directory."""

from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import sqlite3
import sys
from time import perf_counter

from ..io.provenance import ReferenceFingerprint, capture_run_provenance
from ..io.reports import write_run_manifest
from ..postprocess.publish import restore_staged_chunks, stage_outputs
from ..postprocess.statistics import RunResult, summarize_counts
from ..utils.filesystem import remove_temporary_tree


logger = logging.getLogger(__name__)
_WORKSPACE_FORMAT = 1


def _input_contents(fingerprints):
    inputs = {}
    for name, value in fingerprints.items():
        if isinstance(value, dict):
            inputs[name] = _input_contents(value)
        elif isinstance(value, ReferenceFingerprint):
            inputs[name] = {
                "size_bytes": value.size_bytes,
                "prefix_sha256": value.prefix_sha256,
                "prefix_bytes": value.prefix_bytes,
                "mtime_ns": value.mtime_ns,
                "ctime_ns": value.ctime_ns,
                "n_records": value.n_records,
            }
        else:
            inputs[name] = [value.size_bytes, value.sha256]
    return inputs



class RunWorkspace:
    """Keep accepted chunks and progress separate from the final output directory."""

    def __init__(self, spec, mode, mode_spec):
        self.timestamp = None
        if not spec.output.name or spec.output.name == "..":
            raise ValueError("Output must name a run directory")
        requested = spec.output
        output = requested.parent.resolve() / requested.name
        if spec.timestamp_suffix and not spec.resume:
            self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            output = output.with_name(f"{output.name}_{self.timestamp}")
        self.spec = replace(spec, output=output)
        self.mode = mode
        self.sections = {}
        self.complete = False
        self.reuse_chunks = False
        self.connection = None
        self.previous = {}
        self.checkpoint = None
        self.provenance = {"inputs": {}}
        self.configuration = asdict(self.spec)
        settings_defaults = self.configuration.pop("settings")
        self.configuration["working_directory"] = Path.cwd()
        self.configuration["settings_file"] = self.spec.settings.source_file
        self.configuration["settings_defaults"] = settings_defaults
        mode_values = asdict(mode_spec)
        self.configuration[mode] = mode_values
        if self.timestamp is not None:
            self.configuration["requested_output"] = requested
            self.configuration["timestamp"] = self.timestamp

        name = f".{output.name}.dnaterra-work"
        if len(os.fsencode(name)) > 255:
            name = f".dnaterra-work-{sha256(os.fsencode(output.name)).hexdigest()}"
        self.path = output.with_name(name)
        self.preparation = self.path / "prepare"
        self.commit = self.path / "commit"
        values = {
            "mode": mode,
            "profile": mode_values if mode == "profile" else None,
            "seed": self.spec.seed,
            "reference_count": self.spec.reference_count,
            "reads_per_chunk": self.spec.reads_per_chunk,
            "output_options": asdict(self.spec.output_options),
            "copy_count_batch_size": self.spec.settings.copy_count_batch_size,
            "binomial_read_threshold": self.spec.settings.binomial_read_threshold,
        }
        self.parameters_key = sha256(json.dumps(values, sort_keys=True).encode("utf-8")).hexdigest()

    def _check_output_absent(self):
        if os.path.lexists(self.spec.output):
            raise FileExistsError(f"Output already exists: {self.spec.output}")

    def _open_lock(self):
        connection = None
        try:
            connection = sqlite3.connect(self.path / "controller.sqlite", timeout=0, isolation_level=None)
            connection.execute("BEGIN EXCLUSIVE")
        except sqlite3.Error as error:
            if connection is not None:
                connection.close()
            raise OSError(f"Cannot lock DNATerra workspace {self.path}: {error}") from error
        self.connection = connection

    def _close_lock(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def _load_previous(self):
        with (self.path / "run.json").open(encoding="utf-8") as stream:
            record = json.load(stream)
        if (record.get("workspace_format") != _WORKSPACE_FORMAT
                or record.get("config", {}).get("output") != str(self.spec.output)):
            raise ValueError(f"Workspace does not belong to this output: {self.path}")
        if record.get("parameters_key") != self.parameters_key:
            raise ValueError(f"Resume parameters differ from the saved run in {self.path}")
        self.previous = record
        self.checkpoint = record.get("checkpoint")
        original_config = record["config"]
        self.timestamp = original_config.get("timestamp")
        if self.timestamp is not None:
            self.configuration["timestamp"] = self.timestamp
            self.configuration["timestamp_suffix"] = original_config["timestamp_suffix"]
            self.configuration["requested_output"] = original_config["requested_output"]

    def __enter__(self):
        self.started = perf_counter()
        self._check_output_absent()
        if self.spec.resume:
            if self.path.is_symlink() or not self.path.is_dir():
                raise FileNotFoundError(f"No DNATerra workspace for {self.spec.output}: {self.path}")
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.mkdir()
        try:
            self._open_lock()
            self._check_output_absent()
            if self.spec.resume:
                self._load_previous()
            try:
                if self.spec.resume:
                    restore_staged_chunks(self.spec, self.path, directory=self.commit / "artifacts")
                    for directory in (self.commit, self.preparation, self.path / "shuffled"):
                        remove_temporary_tree(directory, self.spec.settings.cleanup_retry_delays_seconds)
                self.provenance = capture_run_provenance()
                self._write_progress("running")
                self.preparation.mkdir()
            except BaseException as error:
                self._record_failure(error)
                raise
        except BaseException:
            self._close_lock()
            raise
        if self.spec.progress:
            print(f"[workspace] {self.path}", file=sys.stderr, flush=True)
        return self

    def record_inputs(self, **fingerprints):
        self.provenance["inputs"].update(fingerprints)

    def begin_generation(self, plan, *, coverage_sampler=None):
        """Record input fingerprints and RNG-driving parameters before accepting any block."""
        identity = {
            "inputs": _input_contents(self.provenance["inputs"]),
            "runtime": self.provenance["runtime"],
            "source_sha256": self.provenance["source"]["tree_sha256"],
            "chunks": plan.n_chunks,
            "reads": plan.total_reads,
        }
        if coverage_sampler is not None:
            identity["coverage_sampler"] = coverage_sampler
        self.reuse_chunks = self.checkpoint is not None
        if self.reuse_chunks and identity != self.checkpoint:
            label = (
                "coverage sampler" if self.checkpoint.get("coverage_sampler") != coverage_sampler
                else "input, source, runtime, or plan"
            )
            raise ValueError(f"Resume {label} differs from checkpoint in {self.path}")
        self.checkpoint = identity
        self._write_progress("running")

    @contextmanager
    def stage(self, name):
        started = perf_counter()
        if self.spec.progress:
            print(f"[{name}] started", file=sys.stderr, flush=True)
        try:
            yield
            if self.spec.progress:
                print(f"[{name}] completed in {perf_counter() - started:.2f} s", file=sys.stderr, flush=True)
        finally:
            self.sections[name] = perf_counter() - started

    def finish(self, reference, plan, accepted, workers, profile=None):
        self.commit.mkdir()
        with self.stage("postprocess"):
            staged = stage_outputs(
                accepted, self.spec, self.path, directory=self.commit / "artifacts", plan=plan,
                reference_count=reference.n_records, timestamp=self.timestamp,
            )
        result = RunResult(
            mode=self.mode,
            output=self.spec.output,
            **summarize_counts(reference, plan, accepted, order=self.spec.output_options.order),
            workers_used=workers,
            seed=self.spec.seed,
            options=self.spec.output_options,
            stages_seconds=self.sections.copy(),
            total_seconds=perf_counter() - self.started,
            artifacts=staged.artifacts,
            profile=profile or {},
            artifact_index=staged.artifact_index,
            artifact_count=staged.artifact_count,
        )
        record = asdict(result)
        record.update(status="completed", config=self.configuration, provenance=self.provenance)
        if self.spec.output_options.order in ("shuffled", "both"):
            window = self.spec.output_options.shuffle_window_chunks
            record["shuffle_scope"] = "chunk" if window == 1 else "chunk_window"
        write_run_manifest(self.commit, record)
        self._publish()
        self.complete = True
        return result

    def _publish(self):
        self._check_output_absent()
        staged = self.commit.stat()
        try:
            self.commit.rename(self.spec.output)
        except OSError:
            # A remote filesystem can finish a rename before reporting a failure.
            try:
                published = self.spec.output.stat()
            except FileNotFoundError:
                published = None
            if published is None or not os.path.samestat(staged, published):
                raise

    def _write_progress(self, status, **details):
        write_run_manifest(self.path, {
            "workspace_format": _WORKSPACE_FORMAT,
            "parameters_key": self.parameters_key,
            "checkpoint": self.checkpoint,
            "status": status,
            "mode": self.mode,
            "config": self.configuration,
            "provenance": self.provenance,
            "stages_seconds": self.sections,
            "total_seconds": perf_counter() - self.started,
            **details,
        })

    def _record_failure(self, error):
        try:
            self._write_progress(
                "cancelled" if isinstance(error, KeyboardInterrupt) else "failed",
                error=str(error) if error is not None else "Run did not publish results",
            )
        except (OSError, ValueError, TypeError) as report_error:
            logger.warning("Could not write failure record in %s: %s", self.path, report_error)
        logger.warning("Run workspace retained at %s", self.path)

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if not self.complete:
                self._record_failure(exc_value)
        finally:
            self._close_lock()
        if self.complete:
            try:
                remove_temporary_tree(self.path, self.spec.settings.cleanup_retry_delays_seconds)
            except OSError as error:
                logger.warning("Could not clean temporary run files in %s: %s", self.path, error)

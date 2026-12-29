"""Prepare accepted output in a private directory for atomic publication."""

from contextlib import closing
import csv
from dataclasses import dataclass
from errno import ENOTEMPTY
from pathlib import Path

from ..io.reports import write_ref_counts
from .merge import merge_chunk_files, merge_chunk_windows
from .progress import track_progress
from .ref_counts import iter_reference_counts
from .shuffle import iter_shuffle_windows


_CHUNK_INDEX = "chunk_index.tsv"
_REF_COUNTS = "ref_count.tsv"


@dataclass(frozen=True)
class StagedOutputs:
    artifacts: tuple[Path, ...]
    artifact_index: Path | None
    artifact_count: int


def _iter_shuffled_windows(accepted, spec, destination):
    return iter_shuffle_windows(
        accepted, spec.seed, destination,
        window_chunks=spec.output_options.shuffle_window_chunks,
        max_open_input_chunks=spec.settings.shuffle_open_input_chunks,
        max_buffered_bytes=spec.settings.shuffle_max_buffered_bytes,
        max_parallel_bytes=spec.settings.shuffle_max_parallel_bytes,
        workers=spec.workers,
    )


def _remove_shuffled_window(chunks):
    for chunk in chunks:
        chunk.fasta.unlink()
        if chunk.annotations is not None:
            chunk.annotations.unlink()
        try:
            chunk.fasta.parent.rmdir()
        except OSError as error:
            if error.errno != ENOTEMPTY:
                raise
            # Shared storage can briefly retain stale entries after the files are unlinked.


def _temporary_shuffled_windows(accepted, spec, destination):
    with closing(_iter_shuffled_windows(accepted, spec, destination)) as windows:
        for _, shuffled in windows:
            try:
                yield shuffled
            finally:
                _remove_shuffled_window(shuffled)


def _write_ref_counts(path, spec, plan, reference_count):
    counts = iter_reference_counts(plan, reference_count)
    with track_progress(
        counts, spec, "reference counts", reference_count, "references", batch_size=4096,
    ) as tracked:
        write_ref_counts(path, tracked)


def _stage_merged(accepted, spec, work_dir, prepared, plan, reference_count, timestamp):
    options = spec.output_options
    suffix = "" if timestamp is None else f"_{timestamp}"
    prepared.mkdir()
    both = options.order == "both"
    chunk_count = plan.n_chunks if plan is not None else None

    merge_workers = min(spec.workers, spec.settings.merge_max_workers)

    def merge(items, order, copy_outputs):
        target = prepared / order if both else prepared
        if both:
            target.mkdir()
        return copy_outputs(
            items, target / f"reads{suffix}.fasta",
            target / f"annotations{suffix}.tsv" if options.annotations != "none" else None,
            buffer_bytes=spec.settings.merge_buffer_bytes, workers=merge_workers,
            backend=spec.settings.merge_backend,
        )

    files = []
    if options.order in {"planned", "both"}:
        with track_progress(accepted, spec, "merge planned", chunk_count, "chunks") as tracked:
            files.extend(merge(tracked, "planned", merge_chunk_files))
    if options.order in {"shuffled", "both"}:
        window_size = options.shuffle_window_chunks
        window_count = (chunk_count + window_size - 1) // window_size if chunk_count is not None else None
        windows = _temporary_shuffled_windows(accepted, spec, work_dir / "shuffled")
        with closing(windows), track_progress(windows, spec, "shuffle and merge", window_count, "windows") as tracked:
            files.extend(merge(tracked, "shuffled", merge_chunk_windows))
    if spec.output_options.ref_counts:
        counts = prepared / _REF_COUNTS
        _write_ref_counts(counts, spec, plan, reference_count)
        files.append(counts)

    final_root = spec.output / "artifacts"
    artifacts = tuple(final_root / path.relative_to(prepared) for path in files)
    return StagedOutputs(artifacts, None, len(artifacts))


def _index_chunk(writer, order, chunk_id, chunk, source_root, index_prefix):
    writer.writerow((
        order, chunk_id, "fasta",
        (index_prefix / chunk.fasta.relative_to(source_root)).as_posix(),
        chunk.fasta_bytes,
    ))
    if chunk.annotations is None:
        return 1
    writer.writerow((
        order, chunk_id, "annotations",
        (index_prefix / chunk.annotations.relative_to(source_root)).as_posix(),
        chunk.annotations_bytes,
    ))
    return 2


def _shuffled_index_entries(accepted, spec, destination):
    with closing(_iter_shuffled_windows(accepted, spec, destination)) as windows:
        for window, shuffled in windows:
            yield from zip(window, shuffled, strict=True)


def _stage_chunks(accepted, spec, work_dir, prepared, plan, reference_count):
    options = spec.output_options
    both = options.order == "both"
    planned_only = options.order == "planned"
    accepted_dir = work_dir / "accepted"
    index_dir = accepted_dir if planned_only else prepared
    index_dir.mkdir(exist_ok=planned_only)

    index = index_dir / _CHUNK_INDEX
    chunk_count = plan.n_chunks if plan is not None else None
    artifact_count = 0
    with index.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("order", "chunk_id", "kind", "path", "bytes"))
        if options.order in {"planned", "both"}:
            prefix = Path("planned") if both else Path()
            with track_progress(accepted, spec, "index planned", chunk_count, "chunks") as tracked:
                for chunk in tracked:
                    artifact_count += _index_chunk(
                        writer, "planned", chunk.chunk_id, chunk, accepted_dir, prefix,
                    )

        if options.order in {"shuffled", "both"}:
            destination = prepared / "shuffled" if both else prepared
            entries = _shuffled_index_entries(accepted, spec, destination)
            with closing(entries), track_progress(entries, spec, "shuffle and index", chunk_count, "chunks") as tracked:
                for original, result in tracked:
                    artifact_count += _index_chunk(
                        writer, "shuffled", original.chunk_id, result, prepared, Path(),
                    )

    final_root = spec.output / "artifacts"
    artifacts = [final_root / _CHUNK_INDEX]
    if spec.output_options.ref_counts:
        _write_ref_counts(index_dir / _REF_COUNTS, spec, plan, reference_count)
        artifacts.append(final_root / _REF_COUNTS)
        artifact_count += 1

    if options.order in {"planned", "both"}:
        accepted_dir.mkdir(exist_ok=True)
        accepted_dir.rename(prepared / "planned" if both else prepared)
    return StagedOutputs(tuple(artifacts), final_root / _CHUNK_INDEX, artifact_count)


def stage_outputs(accepted, spec, work_dir, *, directory, plan=None, reference_count=None, timestamp=None):
    """Stage output and return the paths it will have after the run commits."""
    options = spec.output_options
    if options.ref_counts and (plan is None or reference_count is None):
        raise ValueError("Reference counts require the chunk plan and reference count")
    directory.parent.mkdir(parents=True, exist_ok=True)
    if options.layout == "merged":
        return _stage_merged(accepted, spec, work_dir, directory, plan, reference_count, timestamp)
    return _stage_chunks(accepted, spec, work_dir, directory, plan, reference_count)


def restore_staged_chunks(spec, work_dir, *, directory):
    """Return unpublished planned chunks to their checkpoint directory before resume."""
    options = spec.output_options
    if options.layout != "chunks" or options.order == "shuffled":
        return
    accepted = work_dir / "accepted"
    if not accepted.exists():
        staged = directory / "planned" if options.order == "both" else directory
        if staged.is_dir():
            staged.rename(accepted)
    if options.order == "planned" and accepted.is_dir():
        (accepted / _CHUNK_INDEX).unlink(missing_ok=True)
        (accepted / _REF_COUNTS).unlink(missing_ok=True)

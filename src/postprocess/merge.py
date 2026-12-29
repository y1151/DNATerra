"""Merge completed FASTA and annotation chunks in their recorded order."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
import errno
from itertools import chain, islice
import os
from pathlib import Path
import sys
from typing import BinaryIO

from ..io.file_range import copy_file_range_function
from ..io.settings import DEFAULT_MERGE_BACKEND, MERGE_BACKENDS


_COPY_FALLBACK_ERRORS = {
    errno.EINVAL, errno.ENOSYS, errno.EXDEV,
    getattr(errno, "ENOTSUP", errno.EINVAL), getattr(errno, "EOPNOTSUPP", errno.EINVAL),
}
_COPY_RANGE_LIMIT = 1 << 30


@dataclass(frozen=True)
class _CopyRange:
    source: Path
    destination: Path
    offset: int
    size: int


def _append_verified_file(path: Path, out: BinaryIO, expected_bytes: int, buffer_bytes: int) -> int:
    copied = 0
    with path.open("rb") as source:
        for data in iter(lambda: source.read(buffer_bytes), b""):
            written = out.write(data)
            if written != len(data):
                raise OSError(f"Short write while merging {path}")
            copied += written
    if copied != expected_bytes:
        raise OSError(f"{path}: copied {copied} bytes, expected {expected_bytes}")
    return copied


def _copy_until_unsupported(transfer, copied: int, total: int) -> int:
    while copied < total:
        try:
            size = transfer(copied, min(total - copied, _COPY_RANGE_LIMIT))
        except OSError as error:
            if error.errno not in _COPY_FALLBACK_ERRORS:
                raise
            break
        if not size:
            break
        copied += size
    return copied


def _kernel_copy(source: BinaryIO, out: BinaryIO, region: _CopyRange) -> int:
    copied = 0
    copy_file_range = copy_file_range_function()
    if copy_file_range is not None:
        copied = _copy_until_unsupported(
            lambda offset, count: copy_file_range(
                source.fileno(), out.fileno(), count, offset, region.offset + offset,
            ),
            copied, region.size,
        )
    # Older Linux systems may support sendfile for regular files without copy_file_range.
    if copied < region.size and sys.platform == "linux" and hasattr(os, "sendfile"):
        out.seek(region.offset + copied)
        copied = _copy_until_unsupported(
            lambda offset, count: os.sendfile(out.fileno(), source.fileno(), offset, count),
            copied, region.size,
        )
    return copied


def _copy_verified_range(region: _CopyRange, buffer_bytes: int, use_kernel: bool) -> None:
    with region.source.open("rb", buffering=0) as source:
        actual = os.fstat(source.fileno()).st_size
        if actual != region.size:
            raise OSError(f"{region.source}: expected {region.size} bytes, found {actual}")
        # Every task owns its file handle and writes a disjoint byte interval.
        with region.destination.open("r+b", buffering=0) as out:
            copied = _kernel_copy(source, out, region) if use_kernel else 0
            if copied < region.size:
                source.seek(copied)
                out.seek(region.offset + copied)
                while copied < region.size:
                    data = source.read(min(buffer_bytes, region.size - copied))
                    if not data:
                        raise OSError(f"{region.source}: copied {copied} bytes, expected {region.size}")
                    if out.write(data) != len(data):
                        raise OSError(f"Short write while merging {region.source}")
                    copied += len(data)
        actual = os.fstat(source.fileno()).st_size
        if actual != region.size:
            raise OSError(f"{region.source}: size changed during merge ({region.size} to {actual} bytes)")


def _check_layout(chunk, annotated: bool) -> None:
    if (chunk.annotations is not None) != annotated:
        raise ValueError("Cannot merge chunks with different annotation layouts")


def _append_chunks(chunks, fasta, annotations, buffer_bytes):
    fasta_bytes = annotation_bytes = 0
    for chunk in chunks:
        _check_layout(chunk, annotations is not None)
        fasta_bytes += _append_verified_file(chunk.fasta, fasta, chunk.fasta_bytes, buffer_bytes)
        if annotations is not None:
            annotation_bytes += _append_verified_file(
                chunk.annotations, annotations, chunk.annotations_bytes, buffer_bytes,
            )
    return fasta_bytes, annotation_bytes


def _chunk_batches(chunks, size):
    remaining = iter(chunks)
    while batch := tuple(islice(remaining, size)):
        yield batch


def _copy_batches(batches, fasta, annotations, buffer_bytes, workers, *, use_kernel):
    fasta_path = Path(fasta.name)
    annotation_path = Path(annotations.name) if annotations is not None else None
    fasta_bytes = annotation_bytes = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch in batches:
            ranges = []
            for chunk in batch:
                _check_layout(chunk, annotations is not None)
                ranges.append(_CopyRange(chunk.fasta, fasta_path, fasta_bytes, chunk.fasta_bytes))
                fasta_bytes += chunk.fasta_bytes
                if annotation_path is not None:
                    ranges.append(_CopyRange(
                        chunk.annotations, annotation_path, annotation_bytes, chunk.annotations_bytes,
                    ))
                    annotation_bytes += chunk.annotations_bytes

            # Extend each destination once before workers write within its new bounds.
            fasta.truncate(fasta_bytes)
            if annotations is not None:
                annotations.truncate(annotation_bytes)
            copies = [pool.submit(_copy_verified_range, region, buffer_bytes, use_kernel) for region in ranges]
            for copy in copies:
                copy.result()
    return fasta_bytes, annotation_bytes


def _merge_batches(batches, fasta_path, annotations_path, buffer_bytes, workers, backend):
    if buffer_bytes < 1:
        raise ValueError("Merge buffer size must be positive")
    if workers < 1:
        raise ValueError("Merge worker count must be positive")
    if backend not in MERGE_BACKENDS:
        raise ValueError(f"Unknown merge backend: {backend}")
    use_kernel = backend == "auto"

    with ExitStack() as files:
        fasta = files.enter_context(fasta_path.open("xb"))
        annotations = (
            files.enter_context(annotations_path.open("xb")) if annotations_path is not None else None
        )
        if workers == 1 and not use_kernel:
            fasta_bytes, annotation_bytes = _append_chunks(
                chain.from_iterable(batches), fasta, annotations, buffer_bytes,
            )
        else:
            fasta_bytes, annotation_bytes = _copy_batches(
                batches, fasta, annotations, buffer_bytes, workers, use_kernel=use_kernel,
            )

    if fasta_path.stat().st_size != fasta_bytes:
        raise OSError(f"Incorrect merged file size for {fasta_path}")
    if annotations_path is None:
        return (fasta_path,)
    if annotations_path.stat().st_size != annotation_bytes:
        raise OSError(f"Incorrect merged file size for {annotations_path}")
    return fasta_path, annotations_path


def merge_chunk_files(
    chunks, fasta_path: Path, annotations_path: Path | None, *,
    buffer_bytes: int, workers: int = 1, backend: str = DEFAULT_MERGE_BACKEND,
) -> tuple[Path, ...]:
    """Merge ordered chunks whose paths remain available throughout the call."""
    batches = _chunk_batches(chunks, 2 * workers) if workers > 1 or backend == "auto" else (chunks,)
    return _merge_batches(batches, fasta_path, annotations_path, buffer_bytes, workers, backend)


def merge_chunk_windows(
    windows, fasta_path: Path, annotations_path: Path | None, *,
    buffer_bytes: int, workers: int = 1, backend: str = DEFAULT_MERGE_BACKEND,
) -> tuple[Path, ...]:
    """Finish each temporary window before advancing to the next one."""
    batches = windows
    if workers > 1 or backend == "auto":
        batches = (batch for window in windows for batch in _chunk_batches(window, 2 * workers))
    return _merge_batches(batches, fasta_path, annotations_path, buffer_bytes, workers, backend)

"""Deterministic window shuffling of paired output records."""

from array import array
from bisect import bisect_right
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from itertools import islice
import logging
from multiprocessing import get_context
import os
from pathlib import Path

import numpy as np

from ..utils.randomness import RandomStream, rng_for


logger = logging.getLogger(__name__)
_OFFSET_BYTES = array("Q").itemsize
_PERMUTATION_BYTES = np.dtype(np.intp).itemsize
_PLANNED_ID = b"seq_"
_SHUFFLED_ID = b"read_"
_PLANNED_HEADER = b">" + _PLANNED_ID
_SHUFFLED_HEADER = b">" + _SHUFFLED_ID
SHUFFLED_ID_EXTRA_BYTES = len(_SHUFFLED_ID) - len(_PLANNED_ID)


@dataclass(frozen=True)
class _ShuffledChunk:
    fasta: Path
    annotations: Path | None
    fasta_bytes: int
    annotations_bytes: int


def _read_pair(fasta, annotations):
    header = fasta.readline()
    sequence = fasta.readline()
    if not header.startswith(_PLANNED_HEADER) or not sequence.endswith(b"\n") or len(sequence) <= 1:
        raise ValueError("Incomplete FASTA record while shuffling")
    label = b""
    if annotations is not None:
        label = annotations.readline()
        if not label.endswith(b"\n") or label.split(b"\t", 1)[0] != header[1:-1]:
            raise ValueError(f"Mismatched FASTA and annotation IDs: {header.strip()!r}")
    return header, sequence, label


@contextmanager
def _open_pair(chunk):
    with ExitStack() as stack:
        fasta = stack.enter_context(chunk.fasta.open("rb"))
        annotations = (
            stack.enter_context(chunk.annotations.open("rb"))
            if chunk.annotations is not None else None
        )
        yield fasta, annotations


@contextmanager
def _cached_input_pairs(window, max_open_input_chunks):
    """Keep a bounded number of source pairs available for random seeks."""
    active = OrderedDict()

    def get(index):
        if index in active:
            active.move_to_end(index)
        else:
            if len(active) >= max_open_input_chunks:
                _, (_, owner) = active.popitem(last=False)
                owner.close()
            with ExitStack() as owner:
                pair = owner.enter_context(_open_pair(window[index]))
                active[index] = pair, owner.pop_all()
        return active[index][0]

    try:
        yield get
    finally:
        for _, owner in active.values():
            owner.close()


def _index_window(window, boundaries, annotated):
    offsets = np.empty((boundaries[-1], 2 if annotated else 1), dtype=np.uint64)
    for chunk, start, stop in zip(window, boundaries, boundaries[1:]):
        if (chunk.annotations is not None) != annotated:
            raise ValueError("Cannot shuffle chunks with different annotation layouts")
        with _open_pair(chunk) as (fasta, labels):
            for row in offsets[start:stop]:
                row[0] = fasta.tell()
                if labels is not None:
                    row[1] = labels.tell()
                _read_pair(fasta, labels)
            if (fasta.tell() != chunk.fasta_bytes or fasta.read(1) or
                    (labels is not None and
                     (labels.tell() != chunk.annotations_bytes or labels.read(1)))):
                raise ValueError(f"Output size does not match checked chunk {chunk.chunk_id}")
    return offsets


def _window_boundaries(window):
    boundaries = [0]
    for chunk in window:
        boundaries.append(boundaries[-1] + chunk.reads)
    return boundaries


def _window_permutation(window, seed, reads):
    return rng_for(seed, RandomStream.SHUFFLE, window[0].chunk_id).permutation(reads)


def _shuffle_window(window, seed, destination, max_open_input_chunks):
    """Shuffle using bounded file handles and offsets for oversized windows."""
    boundaries = _window_boundaries(window)
    annotated = window[0].annotations is not None
    offsets = _index_window(window, boundaries, annotated)
    permutation = _window_permutation(window, seed, boundaries[-1])
    shuffled = []
    with _cached_input_pairs(window, max_open_input_chunks) as get_pair:
        for chunk, start, stop in zip(window, boundaries, boundaries[1:]):
            directory = destination / f"chunk_{chunk.chunk_id:08d}"
            directory.mkdir()
            fasta_path = directory / "reads.fasta"
            labels_path = directory / "annotations.tsv" if annotated else None
            with ExitStack() as stack:
                out = stack.enter_context(fasta_path.open("xb"))
                label_out = stack.enter_context(labels_path.open("xb")) if annotated else None
                for i in permutation[start:stop]:
                    source = bisect_right(boundaries, int(i)) - 1
                    fasta, labels = get_pair(source)
                    fasta.seek(int(offsets[i, 0]))
                    if labels is not None:
                        labels.seek(int(offsets[i, 1]))
                    header, sequence, label = _read_pair(fasta, labels)
                    header = _SHUFFLED_HEADER + header[len(_PLANNED_HEADER):]
                    if out.write(header) != len(header) or out.write(sequence) != len(sequence):
                        raise OSError(f"Short FASTA write for shuffled chunk {chunk.chunk_id}")
                    if label_out is not None:
                        label = _SHUFFLED_ID + label[len(_PLANNED_ID):]
                        if label_out.write(label) != len(label):
                            raise OSError(f"Short annotation write for shuffled chunk {chunk.chunk_id}")
            shuffled.append(_ShuffledChunk(
                fasta_path, labels_path, fasta_path.stat().st_size,
                labels_path.stat().st_size if annotated else 0,
            ))
    _check_window_sizes(window, shuffled)
    return shuffled


def _check_window_sizes(window, shuffled):
    # Each read keeps its numeric ID in both files, with a longer prefix after shuffling.
    extra = sum(chunk.reads for chunk in window) * SHUFFLED_ID_EXTRA_BYTES
    fasta_bytes = sum(chunk.fasta_bytes for chunk in window) + extra
    label_bytes = sum(chunk.annotations_bytes for chunk in window)
    if window[0].annotations is not None:
        label_bytes += extra
    if sum(chunk.fasta_bytes for chunk in shuffled) != fasta_bytes:
        raise ValueError(f"FASTA size changed when shuffling window at chunk {window[0].chunk_id}")
    if sum(chunk.annotations_bytes for chunk in shuffled) != label_bytes:
        raise ValueError(f"Annotation size changed when shuffling window at chunk {window[0].chunk_id}")


def _window_index_bytes(window, *, buffered):
    reads = sum(chunk.reads for chunk in window)
    index_count = 2 if window[0].annotations is not None else 1
    # The buffered path includes a terminal offset for each input file.
    offsets_per_file = reads + (len(window) if buffered else 0)
    return offsets_per_file * index_count * _OFFSET_BYTES + reads * _PERMUTATION_BYTES


def _buffered_window_bytes(window):
    payload_bytes = sum(chunk.fasta_bytes + chunk.annotations_bytes for chunk in window)
    return payload_bytes + _window_index_bytes(window, buffered=True)


def _read_checked_bytes(path, expected, chunk_id):
    with path.open("rb") as stream:
        if os.fstat(stream.fileno()).st_size != expected:
            raise ValueError(f"{path}: output size does not match checked chunk {chunk_id}")
        payload = stream.read(expected)
        if len(payload) != expected or stream.read(1):
            raise ValueError(f"{path}: output size does not match checked chunk {chunk_id}")
    return payload


def _index_buffered_chunk(chunk, annotated):
    if (chunk.annotations is not None) != annotated:
        raise ValueError("Cannot shuffle chunks with different annotation layouts")
    fasta = _read_checked_bytes(chunk.fasta, chunk.fasta_bytes, chunk.chunk_id)
    labels = _read_checked_bytes(chunk.annotations, chunk.annotations_bytes, chunk.chunk_id) if annotated else None
    fasta_offsets = array("Q", [0]) * (chunk.reads + 1)
    label_offsets = array("Q", [0]) * (chunk.reads + 1) if annotated else None
    fasta_start = label_start = 0
    for index in range(1, chunk.reads + 1):
        header_end = fasta.find(b"\n", fasta_start)
        sequence_end = fasta.find(b"\n", header_end + 1)
        if (header_end < 0 or sequence_end <= header_end + 1
                or not fasta.startswith(_PLANNED_HEADER, fasta_start, header_end)):
            raise ValueError(f"Incomplete FASTA record while shuffling chunk {chunk.chunk_id}")
        if labels is not None:
            label_end = labels.find(b"\n", label_start)
            label_id_end = labels.find(b"\t", label_start, label_end)
            if (label_end < 0 or label_id_end < 0
                    or labels[label_start:label_id_end] != fasta[fasta_start + 1:header_end]):
                header = fasta[fasta_start:header_end]
                raise ValueError(f"Mismatched FASTA and annotation IDs: {header!r}")
            label_start = label_end + 1
            label_offsets[index] = label_start
        fasta_start = sequence_end + 1
        fasta_offsets[index] = fasta_start

    if fasta_start != len(fasta) or (labels is not None and label_start != len(labels)):
        raise ValueError(f"Record count does not match checked chunk {chunk.chunk_id}")
    return memoryview(fasta), fasta_offsets, memoryview(labels) if annotated else None, label_offsets


def _shuffle_window_buffered(window, seed, destination):
    """Read each source file once and write the seeded order from memory."""
    boundaries = _window_boundaries(window)
    annotated = window[0].annotations is not None
    inputs = [_index_buffered_chunk(chunk, annotated) for chunk in window]
    permutation = _window_permutation(window, seed, boundaries[-1])
    shuffled = []
    for chunk, start, stop in zip(window, boundaries, boundaries[1:]):
        directory = destination / f"chunk_{chunk.chunk_id:08d}"
        directory.mkdir()
        fasta_path = directory / "reads.fasta"
        labels_path = directory / "annotations.tsv" if annotated else None
        with ExitStack() as stack:
            fasta_out = stack.enter_context(fasta_path.open("xb"))
            label_out = stack.enter_context(labels_path.open("xb")) if annotated else None
            for read_index in permutation[start:stop]:
                read_index = int(read_index)
                source = bisect_right(boundaries, read_index) - 1
                local = read_index - boundaries[source]
                fasta, fasta_offsets, labels, label_offsets = inputs[source]
                first = fasta_offsets[local] + len(_PLANNED_HEADER)
                record = _SHUFFLED_HEADER + fasta[first:fasta_offsets[local + 1]]
                if fasta_out.write(record) != len(record):
                    raise OSError(f"Short FASTA write for shuffled chunk {chunk.chunk_id}")
                if label_out is not None:
                    first = label_offsets[local] + len(_PLANNED_ID)
                    label = _SHUFFLED_ID + labels[first:label_offsets[local + 1]]
                    if label_out.write(label) != len(label):
                        raise OSError(f"Short annotation write for shuffled chunk {chunk.chunk_id}")
        shuffled.append(_ShuffledChunk(
            fasta_path, labels_path, fasta_path.stat().st_size,
            labels_path.stat().st_size if annotated else 0,
        ))
    _check_window_sizes(window, shuffled)
    return shuffled


@dataclass(frozen=True)
class _ShuffleJob:
    chunks: list
    buffered: bool
    working_bytes: int


def _shuffle_jobs(accepted, window_chunks, max_buffered_bytes):
    chunks = iter(accepted)
    reported_oversized_window = False
    while window := list(islice(chunks, window_chunks)):
        buffered_bytes = _buffered_window_bytes(window)
        buffered = bool(max_buffered_bytes and buffered_bytes <= max_buffered_bytes)
        if max_buffered_bytes and not buffered and not reported_oversized_window:
            logger.info(
                "Shuffle window starting at chunk %d needs %d buffer and index bytes, above the %d-byte limit. "
                "Using file seeks for oversized windows.",
                window[0].chunk_id, buffered_bytes, max_buffered_bytes,
            )
            reported_oversized_window = True
        working_bytes = buffered_bytes if buffered else _window_index_bytes(window, buffered=False)
        yield _ShuffleJob(window, buffered, working_bytes)


def _shuffle_batches(jobs, workers, max_parallel_bytes):
    """Keep each batch within the worker and working-data budgets."""
    batch = []
    working_bytes = 0
    for job in jobs:
        if batch and max_parallel_bytes is not None and working_bytes + job.working_bytes > max_parallel_bytes:
            yield batch
            batch = []
            working_bytes = 0
        batch.append(job)
        working_bytes += job.working_bytes
        if len(batch) == workers:
            yield batch
            batch = []
            working_bytes = 0
    if batch:
        yield batch


def _run_shuffle_job(job, seed, destination, max_open_input_chunks):
    if job.buffered:
        return _shuffle_window_buffered(job.chunks, seed, destination)
    return _shuffle_window(job.chunks, seed, destination, max_open_input_chunks)


def iter_shuffle_windows(
    accepted, seed, destination, *, window_chunks: int, max_open_input_chunks: int,
    max_buffered_bytes: int, workers: int = 1, max_parallel_bytes: int | None = None,
):
    """Yield deterministic results in window order after each bounded batch is complete."""
    if window_chunks < 1:
        raise ValueError("shuffle window size must be positive")
    if max_open_input_chunks < 1:
        raise ValueError("Maximum open input chunks must be positive")
    if max_buffered_bytes < 0:
        raise ValueError("Maximum buffered shuffle bytes must be nonnegative")
    if workers < 1:
        raise ValueError("Shuffle workers must be positive")
    if max_parallel_bytes is not None and max_parallel_bytes < 1:
        raise ValueError("Parallel shuffle byte budget must be positive")

    destination.mkdir(exist_ok=True)
    jobs = _shuffle_jobs(accepted, window_chunks, max_buffered_bytes)
    # The Windows ProcessPoolExecutor backend supports at most 61 workers.
    if os.name == "nt":
        workers = min(workers, 61)
    with ExitStack() as stack:
        pool = None
        for batch in _shuffle_batches(jobs, workers, max_parallel_bytes):
            if len(batch) == 1:
                job = batch[0]
                yield job.chunks, _run_shuffle_job(job, seed, destination, max_open_input_chunks)
                continue

            if pool is None:
                pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
                stack.callback(pool.shutdown, cancel_futures=True)
            futures = [
                pool.submit(_run_shuffle_job, job, seed, destination, max_open_input_chunks)
                for job in batch
            ]
            results = [future.result() for future in futures]
            for job, result in zip(batch, results, strict=True):
                yield job.chunks, result

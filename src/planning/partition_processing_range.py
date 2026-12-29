"""Compact, directly addressable block plans shared by both simulation modes."""

from contextlib import contextmanager
from dataclasses import dataclass
from numbers import Integral
from operator import index
from pathlib import Path
import struct
import tempfile

import numpy as np


@dataclass(frozen=True)
class ChunkTask:
    chunk_id: int
    n_reads: int
    first_read_id: int
    ranges: np.ndarray

    def __post_init__(self):
        for name in ("chunk_id", "n_reads", "first_read_id"):
            value = getattr(self, name)
            minimum = 0 if name == "chunk_id" else 1
            if not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.ranges.ndim != 2 or self.ranges.shape[1] != 3:
            raise ValueError("Chunk copy ranges must have three columns")


_RANGE = struct.Struct("<qqq")
_CHUNK = struct.Struct("<QQQQ")
_MAX_INT64 = int(np.iinfo(np.int64).max)


@dataclass(frozen=True)
class ChunkSummary:
    chunk_id: int
    n_reads: int
    first_read_id: int


@dataclass(frozen=True)
class ChunkPlan:
    total_reads: int
    n_chunks: int
    chunks_path: Path
    ranges_path: Path

    def read(self, chunk_id: int) -> ChunkTask:
        """Locate a task directly by its zero-based chunk number."""
        with self.open_reader() as read_task:
            return read_task(chunk_id)

    @contextmanager
    def open_reader(self):
        """Keep the plan files open for a worker that receives chunk numbers."""
        with self.chunks_path.open("rb") as chunks, self.ranges_path.open("rb") as ranges:
            def read_task(chunk_id):
                chunk_id = index(chunk_id)
                if not 0 <= chunk_id < self.n_chunks:
                    raise IndexError(f"chunk {chunk_id} is outside the plan")
                chunks.seek(chunk_id * _CHUNK.size)
                return _read_task(chunks, ranges, chunk_id)

            yield read_task

    def read_summary(self, chunk_id: int) -> ChunkSummary:
        """Read a block's global identity and read count without its copy ranges."""
        chunk_id = index(chunk_id)
        if not 0 <= chunk_id < self.n_chunks:
            raise IndexError(f"chunk {chunk_id} is outside the plan")
        with self.chunks_path.open("rb") as chunks:
            chunks.seek(chunk_id * _CHUNK.size)
            return _read_summary(chunks, chunk_id)

    def iter_summaries(self, start: int = 0, stop: int | None = None):
        """Read the controller fields for the half-open range of global chunks."""
        start = index(start)
        stop = self.n_chunks if stop is None else index(stop)
        if not 0 <= start <= stop <= self.n_chunks:
            raise ValueError(f"Invalid chunk range [{start}, {stop}) for {self.n_chunks} chunks")
        with self.chunks_path.open("rb") as chunks:
            if start:
                chunks.seek(start * _CHUNK.size)
            for chunk_id in range(start, stop):
                yield _read_summary(chunks, chunk_id)

    def iter_tasks(self):
        with self.chunks_path.open("rb") as chunks, self.ranges_path.open("rb") as ranges:
            for chunk_id in range(self.n_chunks):
                yield _read_task(chunks, ranges, chunk_id)

    def iter_sizes(self):
        """Yield the actual read count of each chunk, in plan order."""
        with self.chunks_path.open("rb") as chunks:
            for _ in range(self.n_chunks):
                _, _, n_reads, _ = _read_chunk_record(chunks)
                yield n_reads


def _read_chunk_record(chunks):
    record = chunks.read(_CHUNK.size)
    if len(record) != _CHUNK.size:
        raise OSError("incomplete chunk plan index")
    return _CHUNK.unpack(record)


def _read_summary(chunks, chunk_id: int) -> ChunkSummary:
    _, _, n_reads, first_read_id = _read_chunk_record(chunks)
    return ChunkSummary(chunk_id, n_reads, first_read_id)


def _read_task(chunks, ranges, chunk_id: int) -> ChunkTask:
    offset, n_ranges, n_reads, first_read_id = _read_chunk_record(chunks)
    n_bytes = n_ranges * _RANGE.size
    ranges.seek(offset)
    data = ranges.read(n_bytes)
    if len(data) != n_bytes:
        raise OSError(f"incomplete ranges for chunk {chunk_id}")
    return ChunkTask(
        chunk_id=chunk_id,
        n_reads=n_reads,
        first_read_id=first_read_id,
        ranges=np.frombuffer(data, dtype="<i8").reshape(n_ranges, 3),
    )


def build_sparse_chunk_plan(copy_counts, reads_per_chunk: int, work_dir: Path) -> ChunkPlan:
    """Store reference-copy spans from increasing (ref_id, count) pairs."""
    reads_per_chunk = index(reads_per_chunk)
    if not 1 <= reads_per_chunk <= _MAX_INT64:
        raise ValueError("reads_per_chunk must be a positive int64")

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    plan_dir = Path(tempfile.mkdtemp(prefix="chunk-plan-", dir=work_dir))
    chunks_path = plan_dir / "chunks.bin"
    ranges_path = plan_dir / "ranges.bin"

    total_reads = 0
    n_chunks = 0
    n_reads = 0
    n_ranges = 0
    range_offset = 0
    previous_ref = -1

    with chunks_path.open("wb") as chunks, ranges_path.open("wb") as ranges:
        for ref_id, count in copy_counts:
            ref_id, count = index(ref_id), index(count)
            if not previous_ref < ref_id <= _MAX_INT64:
                raise ValueError("reference IDs in the copy plan must be nonnegative and strictly increasing")
            if count < 0 or total_reads + count > _MAX_INT64:
                raise ValueError(f"invalid total copy count at reference record {ref_id + 1}")
            previous_ref = ref_id

            copy_start = 0
            while copy_start < count:
                take = min(count - copy_start, reads_per_chunk - n_reads)
                ranges.write(_RANGE.pack(ref_id, copy_start, take))
                copy_start += take
                total_reads += take
                n_reads += take
                n_ranges += 1
                if n_reads == reads_per_chunk:
                    chunks.write(_CHUNK.pack(range_offset, n_ranges, n_reads, total_reads - n_reads + 1))
                    range_offset += n_ranges * _RANGE.size
                    n_chunks += 1
                    n_reads = 0
                    n_ranges = 0

        if n_reads:
            chunks.write(_CHUNK.pack(range_offset, n_ranges, n_reads, total_reads - n_reads + 1))
            n_chunks += 1

    return ChunkPlan(total_reads, n_chunks, chunks_path, ranges_path)

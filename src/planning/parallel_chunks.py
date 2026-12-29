"""Build the dense chunk plan with disjoint, independently writable tiles."""

from concurrent.futures import ProcessPoolExecutor
from operator import index
import os
from pathlib import Path
import tempfile

import numpy as np

from .partition_processing_range import ChunkPlan, _CHUNK, _MAX_INT64, _RANGE


_TILE_REFS = 1 << 18
_ROW_BATCH = 1 << 18
_INT64 = np.dtype("<i8")
_TILE_LAYOUT = None
_WINDOWS_POOL_LIMIT = 61


def _tile_geometry(values, first_read, block_size):
    if values.size and (int(values.min()) < 0 or int(values.max()) > _MAX_INT64):
        raise ValueError("Dense copy counts must be nonnegative int64 values")
    local_ends = values.cumsum(dtype=np.uint64)
    if local_ends.size and (
        int(local_ends[-1]) > _MAX_INT64 - first_read
        or np.any(local_ends[1:] < local_ends[:-1])
    ):
        raise ValueError("Total read count exceeds int64")
    total_reads = int(local_ends[-1]) if local_ends.size else 0
    ends = local_ends.astype(np.int64) + first_read
    starts = ends - values.astype(np.int64, copy=False)
    rows = np.where(ends > starts, (ends - 1) // block_size - starts // block_size + 1, 0)
    return starts, ends, rows, total_reads


def _source_offset(copy_counts):
    original = copy_counts
    while isinstance(original.base, np.memmap):
        original = original.base
    delta = (copy_counts.__array_interface__["data"][0]
             - original.__array_interface__["data"][0])
    return int(original.offset + delta)


def _allocate(path, size):
    with path.open("xb") as stream:
        stream.truncate(size)


def prepare_dense_plan(copy_counts, reads_per_chunk, work_dir, *, tile_refs=_TILE_REFS):
    """Index dense read counts and reserve the plan's nonoverlapping tile regions."""
    block_size = index(reads_per_chunk)
    tile_refs = index(tile_refs)
    if not 1 <= block_size <= _MAX_INT64:
        raise ValueError("reads_per_chunk must be a positive int64")
    if tile_refs < 1:
        raise ValueError("tile_refs must be positive")
    if copy_counts.ndim != 1 or copy_counts.dtype.kind not in "iu":
        raise ValueError("Dense copy counts must be a vector of integers")
    if copy_counts.size and (
        not isinstance(copy_counts, np.memmap)
        or copy_counts.filename is None
        or not copy_counts.flags.c_contiguous
    ):
        raise ValueError("Dense copy counts must have a contiguous file-backed mapping")
    if copy_counts.size > _MAX_INT64 + 1:
        raise ValueError("Reference count exceeds the plan's int64 reference IDs")

    tasks = []
    total_reads = total_ranges = 0
    for start in range(0, copy_counts.size, tile_refs):
        stop = min(start + tile_refs, copy_counts.size)
        _, _, rows, reads = _tile_geometry(copy_counts[start:stop], total_reads, block_size)
        if reads:
            n_ranges = int(rows.sum(dtype=np.int64))
            tasks.append({
                "tile_id": len(tasks),
                "start": start,
                "stop": stop,
                "read_prefix": total_reads,
                "range_prefix": total_ranges,
                "n_reads": reads,
                "n_ranges": n_ranges,
            })
            total_reads += reads
            total_ranges += n_ranges

    n_chunks = (total_reads + block_size - 1) // block_size
    if total_ranges > _MAX_INT64 // _RANGE.size or n_chunks > _MAX_INT64 // _CHUNK.size:
        raise ValueError("Dense chunk plan exceeds int64 file offsets")
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="chunk-plan-", dir=work_dir))
    ranges = directory / "ranges.bin"
    chunk_ends = directory / ".chunk_ends.bin"
    completed = directory / ".completed_tiles.bin"
    _allocate(ranges, total_ranges * _RANGE.size)
    _allocate(chunk_ends, n_chunks * _INT64.itemsize)
    _allocate(completed, len(tasks))
    return {
        "copy_counts_path": str(Path(copy_counts.filename).resolve()) if copy_counts.size else None,
        "copy_counts_offset": _source_offset(copy_counts) if copy_counts.size else 0,
        "copy_counts_dtype": copy_counts.dtype.str,
        "reads_per_chunk": block_size,
        "total_reads": total_reads,
        "n_chunks": n_chunks,
        "n_ranges": total_ranges,
        "chunks_path": str(directory / "chunks.bin"),
        "ranges_path": str(ranges),
        "chunk_ends_path": str(chunk_ends),
        "completed_tiles_path": str(completed),
        "tasks": tasks,
    }


def _write_at(stream, offset, array):
    stream.seek(offset)
    remaining = memoryview(array).cast("B")
    while remaining:
        written = stream.write(remaining)
        if not written:
            raise OSError("Short dense plan tile write")
        remaining = remaining[written:]


def write_dense_tile(layout, tile):
    """Write a tile's ranges, chunk boundaries, and completion marker."""
    dtype = np.dtype(layout["copy_counts_dtype"])
    source_offset = layout["copy_counts_offset"] + dtype.itemsize * tile["start"]
    values = np.memmap(layout["copy_counts_path"], dtype=dtype, mode="r",
                       offset=source_offset, shape=(tile["stop"] - tile["start"],))
    block_size = layout["reads_per_chunk"]
    starts, ends, rows, reads = _tile_geometry(values, tile["read_prefix"], block_size)
    row_ends = rows.cumsum()
    n_ranges = tile["n_ranges"]
    if reads != tile["n_reads"] or int(row_ends[-1]) != n_ranges:
        raise ValueError("Dense copy counts changed after planning their tile")
    prefix = tile["range_prefix"]

    with (
        open(layout["ranges_path"], "r+b", buffering=0) as ranges,
        open(layout["chunk_ends_path"], "r+b", buffering=0) as chunk_ends,
    ):
        for first in range(0, n_ranges, _ROW_BATCH):
            rows_at = np.arange(first, min(first + _ROW_BATCH, n_ranges), dtype=np.int64)
            refs = np.searchsorted(row_ends, rows_at, side="right")
            ref_first = starts[refs]
            ref_end = ends[refs]
            ref_first_row = row_ends[refs] - rows[refs]
            chunk = ref_first // block_size + (rows_at - ref_first_row)
            chunk_first = chunk * block_size
            read_start = np.maximum(ref_first, chunk_first)
            # A full block endpoint could exceed int64 at the end of the plan.
            # Bound the span before adding it to the read start.
            span = np.minimum(ref_end - read_start, block_size - (read_start - chunk_first))
            read_end = read_start + span

            triples = np.empty((len(rows_at), 3), dtype=_INT64)
            triples[:, 0] = refs + tile["start"]
            triples[:, 1] = read_start - ref_first
            triples[:, 2] = span
            _write_at(ranges, (prefix + first) * _RANGE.size, triples)

            closes = ((read_end - chunk_first == block_size)
                      | (read_end == layout["total_reads"]))
            if closes.any():
                closed_chunks = chunk[closes]
                first_chunk = int(closed_chunks[0])
                if int(closed_chunks[-1]) - first_chunk + 1 != len(closed_chunks):
                    raise ValueError("Dense tile closed nonconsecutive chunks")
                last_rows = (prefix + rows_at[closes] + 1).astype(_INT64, copy=False)
                _write_at(chunk_ends, first_chunk * _INT64.itemsize, last_rows)

    with open(layout["completed_tiles_path"], "r+b", buffering=0) as completed:
        _write_at(completed, tile["tile_id"], b"\x01")


def _initialize_pool(layout):
    global _TILE_LAYOUT
    _TILE_LAYOUT = layout


def _encode_tile(tile):
    write_dense_tile(_TILE_LAYOUT, tile)
    return os.getpid()


def encode_dense_tiles(layout, tiles, *, workers):
    """Write selected tiles and return the number of workers that ran them."""
    if not tiles:
        return 0
    if workers < 1:
        raise ValueError("A nonempty dense plan needs at least one worker")
    workers = min(workers, len(tiles))
    if os.name == "nt":
        workers = min(workers, _WINDOWS_POOL_LIMIT)
    if workers == 1:
        for tile in tiles:
            write_dense_tile(layout, tile)
        return 1
    with ProcessPoolExecutor(max_workers=workers, initializer=_initialize_pool, initargs=(layout,)) as pool:
        return len(set(pool.map(_encode_tile, tiles)))


def finish_dense_plan(layout):
    """Validate tile production and write the global index in serial plan order."""
    chunk_ends = Path(layout["chunk_ends_path"])
    completed = Path(layout["completed_tiles_path"])
    with completed.open("rb") as stream:
        for first in range(0, len(layout["tasks"]), _ROW_BATCH):
            size = min(_ROW_BATCH, len(layout["tasks"]) - first)
            if stream.read(size) != b"\x01" * size:
                raise ValueError("Some dense plan tiles did not finish")

    chunks = Path(layout["chunks_path"])
    ranges = Path(layout["ranges_path"])
    total_reads = layout["total_reads"]
    n_chunks = layout["n_chunks"]
    total_ranges = layout["n_ranges"]
    block_size = layout["reads_per_chunk"]
    prev_row = first_read = 0
    with chunk_ends.open("rb") as ends, chunks.open("xb") as output:
        for first in range(0, n_chunks, _ROW_BATCH):
            size = min(_ROW_BATCH, n_chunks - first)
            last_rows = np.fromfile(ends, dtype=_INT64, count=size)
            if len(last_rows) != size:
                raise ValueError("Dense plan chunk boundaries are incomplete")
            for last_row in last_rows:
                row = int(last_row)
                reads = min(block_size, total_reads - first_read)
                if not prev_row < row <= total_ranges or not 0 < row - prev_row <= reads:
                    raise ValueError("Invalid dense plan chunk boundary")
                output.write(_CHUNK.pack(prev_row * _RANGE.size, row - prev_row, reads, first_read + 1))
                first_read += reads
                prev_row = row
        if first_read != total_reads or prev_row != total_ranges:
            raise ValueError("Dense plan chunk boundaries do not cover all reads and ranges")
    chunk_ends.unlink()
    completed.unlink()
    return ChunkPlan(total_reads, n_chunks, chunks, ranges)


def build_dense_chunk_plan(copy_counts, reads_per_chunk, work_dir, *, workers):
    """Compile file-backed copy counts with the locally available workers."""
    layout = prepare_dense_plan(copy_counts, reads_per_chunk, work_dir)
    encode_dense_tiles(layout, layout["tasks"], workers=workers)
    return finish_dense_plan(layout)


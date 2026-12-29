"""Compile validated explicit edit rows into directly addressable chunks."""

from __future__ import annotations

from array import array
from contextlib import closing
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
import struct
import tempfile
from typing import TYPE_CHECKING

import numpy as np

from ..io.explicit_input import read_event_rows
from .edits import validate_event_batch
from .event_source import ChunkEvents

if TYPE_CHECKING:
    from ..planning.partition_processing_range import ChunkPlan, ChunkTask
    from ..io.reference import ReferenceInfo
    from ..io.provenance import FingerprintCallback


_EVENT_INDEX = struct.Struct("<QQ")


@dataclass(frozen=True)
class ExplicitEventIndex:
    index_path: Path | None = None
    events_path: Path | None = None


def _validate_chunk_events(path, task, batch, line_numbers, seq_length):
    try:
        validate_event_batch(batch, task.n_reads, seq_length)
    except ValueError:
        # Recover the input line range and read ID only for invalid input.
        start = 0
        for local_read_id, group in groupby(batch[:, 0]):
            stop = start + sum(1 for _ in group)
            try:
                validate_event_batch(batch[start:stop], task.n_reads, seq_length)
            except ValueError as error:
                first_line, last_line = line_numbers[start], line_numbers[stop - 1]
                lines = str(first_line) if first_line == last_line else f"{first_line}-{last_line}"
                read_id = task.first_read_id + int(local_read_id)
                raise ValueError(f"{path}:{lines}: read_id {read_id}: {error}") from error
            start = stop
        raise


def _write_chunk_events(path, task, rows, current, seq_length, event_file):
    records = array("q")
    line_numbers = array("Q")
    previous_read_id = 0
    read_events = 0
    stop_read_id = task.first_read_id + task.n_reads
    while current is not None and current[0] < stop_read_id:
        read_id, line_no, position, kind, base = current
        if read_id != previous_read_id:
            previous_read_id = read_id
            read_events = 0
        if read_events == seq_length:
            raise ValueError(f"{path}:{line_no}: read_id {read_id} has more than {seq_length} edit events")
        records.extend((read_id - task.first_read_id, position, kind, base))
        line_numbers.append(line_no)
        read_events += 1
        current = next(rows, None)

    if records:
        batch = np.asarray(records).reshape(-1, 4)
        _validate_chunk_events(path, task, batch, line_numbers, seq_length)
        event_file.write(memoryview(batch.astype("<i8", copy=False)).cast("B"))
    return current, len(line_numbers)


def index_events_by_chunk(
    plan: ChunkPlan, reference: ReferenceInfo, path: Path | None, work_dir: Path,
    *, record_fingerprint: FingerprintCallback | None = None,
) -> ExplicitEventIndex:
    """Validate the sorted event table and write one locator per plan chunk."""
    if path is None:
        return ExplicitEventIndex()

    path = Path(path)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    event_dir = Path(tempfile.mkdtemp(prefix="explicit-events-", dir=work_dir))
    descriptor = ExplicitEventIndex(event_dir / "index.bin", event_dir / "events.bin")

    with (
        descriptor.index_path.open("wb") as index_file,
        descriptor.events_path.open("wb") as event_file,
        closing(read_event_rows(path, plan.total_reads, record_fingerprint=record_fingerprint)) as rows,
    ):
        current = next(rows, None)
        for task in plan.iter_tasks():
            offset = event_file.tell()
            current, n_events = _write_chunk_events(path, task, rows, current, reference.seq_length, event_file)
            index_file.write(_EVENT_INDEX.pack(offset, n_events))

        if current is not None:
            raise ValueError(f"{path}: read_id {current[0]} is outside the chunk plan")

    return descriptor


class ExplicitEventSource:
    """Load the validated event segment identified by the task's chunk number."""

    def __init__(self, descriptor: ExplicitEventIndex):
        self._descriptor = descriptor

    def events_for_chunk(self, task: ChunkTask, references, rng) -> ChunkEvents:
        if self._descriptor.index_path is None:
            return ChunkEvents(np.empty((0, 4), dtype=np.int64))

        with self._descriptor.index_path.open("rb") as index_file:
            index_file.seek(task.chunk_id * _EVENT_INDEX.size)
            record = index_file.read(_EVENT_INDEX.size)
        if len(record) != _EVENT_INDEX.size:
            raise OSError(f"missing explicit event index for chunk {task.chunk_id}")
        offset, n_events = _EVENT_INDEX.unpack(record)
        if not n_events:
            return ChunkEvents(np.empty((0, 4), dtype=np.int64))

        with self._descriptor.events_path.open("rb") as event_file:
            event_file.seek(offset)
            events = np.fromfile(event_file, dtype="<i8", count=4 * n_events)
        if events.size != 4 * n_events:
            raise OSError(f"incomplete explicit event data for chunk {task.chunk_id}")
        return ChunkEvents(events.reshape(n_events, 4))

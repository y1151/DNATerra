"""Read and validate explicit copy-count and event TSV inputs."""

from contextlib import closing, contextmanager
import csv
from pathlib import Path
import sqlite3
import tempfile

import numpy as np

from ..utils.filesystem import cleanup_temporary_directory
from .provenance import FingerprintCallback, read_input_text


_COPY_COLUMNS = ("reference_record_id", "copy_count")
_EVENT_COLUMNS = ("read_id", "position", "type", "base")
_EVENT_KINDS = {"S": 0, "I": 1, "D": 2}
_MAX_INT64 = int(np.iinfo(np.int64).max)


def _tsv_rows(path: Path, columns: tuple[str, ...], record_fingerprint: FingerprintCallback | None):
    with read_input_text(path, record_fingerprint) as source:
        rows = csv.reader(source, delimiter="\t", strict=True)
        try:
            if tuple(next(rows, ())) != columns:
                raise ValueError(f"{path}:1: expected TSV header {' '.join(columns)}")
            for row in rows:
                if not row:
                    continue
                if len(row) != len(columns):
                    raise ValueError(f"{path}:{rows.line_num}: expected {len(columns)} TSV fields")
                yield rows.line_num, row
        except csv.Error as error:
            raise ValueError(f"{path}:{rows.line_num}: invalid TSV: {error}") from error


def _integer(value: str, location: str, field: str) -> int:
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"{location}: {field} must be an integer") from error


@contextmanager
def _copy_count_directory(work_dir: Path | None, retry_delays: tuple[float, ...]):
    temporary = tempfile.TemporaryDirectory(prefix="explicit-copies-", dir=work_dir)
    try:
        yield Path(temporary.name)
    finally:
        cleanup_temporary_directory(temporary, retry_delays)


def load_copy_counts(
    path: Path,
    n_records: int,
    *,
    work_dir: Path | None = None,
    cleanup_retry_delays: tuple[float, ...],
    record_fingerprint: FingerprintCallback | None = None,
):
    """Yield zero-based (reference record, copy count) pairs in reference order."""
    path = Path(path)
    if work_dir is not None:
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

    with _copy_count_directory(work_dir, cleanup_retry_delays) as directory:
        database_path = directory / "counts.sqlite"
        with closing(sqlite3.connect(database_path)) as database:
            database.execute("CREATE TABLE counts (ref_id INTEGER PRIMARY KEY, count INTEGER NOT NULL)")
            for line_no, (raw_ref, raw_count) in _tsv_rows(path, _COPY_COLUMNS, record_fingerprint):
                location = f"{path}:{line_no}"
                reference_id = _integer(raw_ref, location, "reference_record_id")
                count = _integer(raw_count, location, "copy_count")
                if not 1 <= reference_id <= n_records:
                    raise ValueError(f"{location}: reference record {reference_id} is outside 1..{n_records}")
                if not 0 <= count <= _MAX_INT64:
                    raise ValueError(f"{location}: copy_count must be a nonnegative int64")
                try:
                    database.execute("INSERT INTO counts VALUES (?, ?)", (reference_id - 1, count))
                except sqlite3.IntegrityError as error:
                    raise ValueError(f"{location}: duplicate reference record {reference_id}") from error
            database.commit()
            yield from database.execute("SELECT ref_id, count FROM counts ORDER BY ref_id")


def read_event_rows(
    path: Path, total_reads: int, *, record_fingerprint: FingerprintCallback | None = None,
):
    """Yield validated read ID, line number, position, kind and base columns."""
    previous_read_id = 0
    for line_no, (raw_read, raw_position, raw_type, raw_base) in _tsv_rows(path, _EVENT_COLUMNS, record_fingerprint):
        location = f"{path}:{line_no}"
        raw_read = raw_read.strip().removeprefix("seq_")
        read_id = _integer(raw_read, location, "read_id")
        if not 1 <= read_id <= total_reads:
            raise ValueError(f"{location}: read_id {read_id} is outside 1..{total_reads}")
        if read_id < previous_read_id:
            raise ValueError(f"{location}: events must be sorted by numeric read_id")
        previous_read_id = read_id

        position = _integer(raw_position, location, "position")
        if not 0 <= position <= _MAX_INT64:
            raise ValueError(f"{location}: position must be a nonnegative int64")
        kind = _EVENT_KINDS.get(raw_type.strip().upper())
        if kind is None:
            raise ValueError(f"{location}: type must be S, I or D")
        base = raw_base.strip().upper()
        if kind == _EVENT_KINDS["D"]:
            if base not in ("", "."):
                raise ValueError(f"{location}: deletion base must be empty or a dot")
            base_code = 0
        else:
            if base not in ("A", "C", "G", "T"):
                raise ValueError(f"{location}: substitution and insertion bases must be A, C, G or T")
            base_code = ord(base)

        yield read_id, line_no, position, kind, base_code

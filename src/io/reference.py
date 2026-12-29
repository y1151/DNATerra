"""Validate and stream the reference FASTA."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path

from .provenance import ReferenceFingerprint, file_identity


_BASES = b"ACGTacgt"
_PREVIEW_RECORDS = 4


def _without_newline(line: bytes) -> bytes:
    if line.endswith(b"\r\n"):
        return line[:-2]
    if line.endswith(b"\n"):
        return line[:-1]
    return line


@dataclass(frozen=True)
class ReferenceInfo:
    path: Path
    n_records: int
    seq_length: int
    identity: tuple[int, int, int, int, int]
    fingerprint: ReferenceFingerprint


def _preview_reference(fasta, path):
    """Validate the leading complete records and hash their original bytes."""
    digest = sha256()
    prefix_bytes = 0
    n_records = 0
    seq_length = 0
    current_length = 0
    has_more = False

    def check_record_length():
        nonlocal seq_length
        if current_length == 0:
            raise ValueError(f"{path}: reference record {n_records} has no sequence")
        if n_records == 1:
            seq_length = current_length
        elif current_length != seq_length:
            raise ValueError(
                f"{path}: reference record {n_records} has length {current_length}, expected {seq_length}"
            )

    for line_no, line in enumerate(fasta, start=1):
        if line.startswith(b">"):
            if n_records == _PREVIEW_RECORDS:
                has_more = True
                break
            if n_records:
                check_record_length()
            if not line[1:].strip():
                raise ValueError(f"{path}:{line_no}: empty FASTA header")
            n_records += 1
            current_length = 0
        else:
            if not n_records:
                raise ValueError(f"{path}:{line_no}: expected a FASTA header")
            bases = _without_newline(line)
            if not bases or bases.translate(None, _BASES):
                raise ValueError(f"{path}:{line_no}: reference record {n_records} must contain only A, C, G and T")
            current_length += len(bases)
        digest.update(line)
        prefix_bytes += len(line)

    if not n_records:
        raise ValueError(f"{path}: no FASTA records")
    check_record_length()
    return n_records, seq_length, prefix_bytes, digest.hexdigest(), has_more


def scan_reference(path: Path, reference_count: int) -> ReferenceInfo:
    """Preview the FASTA and use the reference count declared by the caller."""
    path = Path(path).resolve()
    with path.open("rb") as fasta:
        identity = file_identity(os.fstat(fasta.fileno()))
        records, seq_length, prefix_bytes, prefix_sha256, has_more = _preview_reference(fasta, path)
        if os.name == "nt":
            # Windows can report different change times for path and handle stats.
            with path.open("rb") as current:
                path_identity = file_identity(os.fstat(current.fileno()))
        else:
            path_identity = file_identity(path.stat())
        if file_identity(os.fstat(fasta.fileno())) != identity or path_identity != identity:
            raise ValueError(f"{path}: FASTA changed during validation")

    if not has_more and reference_count != records:
        raise ValueError(
            f"{path}: supplied reference count {reference_count} differs from the {records} records in the FASTA"
        )
    if has_more and reference_count <= records:
        raise ValueError(
            f"{path}: FASTA preview found at least {records + 1} records, "
            f"more than the supplied count of {reference_count}"
        )
    fingerprint = ReferenceFingerprint(
        path=path, size_bytes=identity[2], prefix_sha256=prefix_sha256,
        prefix_bytes=prefix_bytes, prefix_records=records, mtime_ns=identity[3],
        ctime_ns=identity[4], n_records=reference_count, count_method="provided",
    )
    return ReferenceInfo(path, reference_count, seq_length, identity, fingerprint)


@dataclass(frozen=True)
class ReferencePosition:
    """A FASTA record ordinal and the byte offset of its header."""

    ref_id: int = 0
    byte_offset: int = 0


class ReferenceReader:
    """Keep a worker-local FASTA cursor with a reusable starting position."""

    _SKIP_BLOCK_BYTES = 1024 * 1024
    _LINE_SKIP_LIMIT = 64
    _HEADER_SEPARATOR = b"\n>"

    def __init__(self, reference: ReferenceInfo, start: ReferencePosition = ReferencePosition()):
        self._reference = reference
        self._start = start
        self.seq_length = reference.seq_length
        self._fasta = None
        self._next_ref = start.ref_id
        self._next_header = b""
        self._last_sequence = b""

    @classmethod
    def locate(cls, reference: ReferenceInfo, ref_id: int) -> ReferencePosition:
        """Find the header offset for the first record needed by a worker group."""
        if not 0 <= ref_id < reference.n_records:
            raise ValueError(f"Reference record {ref_id + 1} is outside the FASTA")
        if ref_id == 0:
            return ReferencePosition()
        with cls(reference) as reader:
            reader.check_current()
            reader._seek_reference(ref_id)
            reader.check_current()
            return ReferencePosition(ref_id, reader._fasta.tell() - len(reader._next_header))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        fasta = self._fasta
        self._fasta = None
        self._next_ref = self._start.ref_id
        self._next_header = b""
        self._last_sequence = b""
        if fasta is not None:
            fasta.close()

    def check_current(self):
        """Open the FASTA on demand and check its identity at task boundaries."""
        try:
            if self._fasta is None:
                self._fasta = self._reference.path.open("rb")
                if self._start.byte_offset:
                    self._fasta.seek(self._start.byte_offset)
                self._next_header = self._fasta.readline()
                if not self._next_header.startswith(b">"):
                    raise ValueError(f"{self._reference.path}: expected a FASTA header at the reader start")
            if file_identity(os.fstat(self._fasta.fileno())) != self._reference.identity:
                raise ValueError(f"{self._reference.path}: FASTA changed after validation")
        except (OSError, ValueError):
            self.close()
            raise

    def _seek_reference(self, ref_id: int):
        """Skip unneeded records by scanning for headers, without decoding sequences."""
        remaining = ref_id - self._next_ref
        fasta = self._fasta
        if remaining < self._LINE_SKIP_LIMIT:
            for line in fasta:
                if line.startswith(b">"):
                    remaining -= 1
                    if remaining == 0:
                        self._next_header = line
                        self._next_ref = ref_id
                        return
        else:
            after_newline = True
            while block := fasta.read(self._SKIP_BLOCK_BYTES):
                crosses_block = after_newline and block.startswith(b">")
                headers = block.count(self._HEADER_SEPARATOR) + crosses_block
                if headers >= remaining:
                    remaining -= crosses_block
                    if remaining:
                        suffix = block.split(self._HEADER_SEPARATOR, remaining)[-1]
                        rewind = len(suffix) + 1
                    else:
                        rewind = len(block)
                    fasta.seek(-rewind, os.SEEK_CUR)
                    self._next_header = fasta.readline()
                    self._next_ref = ref_id
                    return
                remaining -= headers
                after_newline = block.endswith(b"\n")
        raise OSError(f"{self._reference.path}: FASTA ended before reference record {ref_id + 1}")

    def _read_sequence(self) -> bytes:
        """Collect the current sequence lines through the next FASTA header."""
        fasta = self._fasta
        line = fasta.readline()
        if not line or line.startswith(b">"):
            self._next_header = line
            return b""

        sequence = _without_newline(line)
        line = fasta.readline()
        if line and not line.startswith(b">"):
            parts = [sequence]
            while line and not line.startswith(b">"):
                parts.append(_without_newline(line))
                line = fasta.readline()
            sequence = b"".join(parts)

        self._next_header = line
        return sequence.upper()

    def read_bases(self, ref_id: int) -> bytes:
        if not self._start.ref_id <= ref_id < self._reference.n_records:
            raise ValueError(f"Reference record {ref_id + 1} is outside the reader range")
        if self._fasta is None or ref_id < self._next_ref - 1:
            self.close()
            self.check_current()
        if ref_id == self._next_ref - 1:
            return self._last_sequence

        try:
            if ref_id > self._next_ref:
                self._seek_reference(ref_id)
            if not self._next_header:
                raise OSError(f"{self._reference.path}: FASTA ended before reference record {ref_id + 1}")
            self._last_sequence = self._read_sequence()
            self._next_ref += 1
            return self._last_sequence
        except OSError:
            self.close()
            raise

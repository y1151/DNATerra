"""Fixed-size on-disk receipts for verified chunk output."""

from collections.abc import Sequence
from contextlib import closing
from operator import index
from pathlib import Path
from stat import S_ISREG
import struct
from zlib import crc32

from .chunk_io import ChunkResult


_HEADER = struct.Struct("<8sQQ?7x")
_MAGIC = b"DNACPT01"
_VALUES = struct.Struct("<12QqQq")
_CHECKSUM = struct.Struct("<I")
_SLOT_SIZE = _VALUES.size + _CHECKSUM.size


def _slot_offset(chunk_id):
    return _HEADER.size + chunk_id * _SLOT_SIZE


def _decode(chunk_id, slot):
    if len(slot) != _SLOT_SIZE:
        return None
    payload, checksum = slot[:_VALUES.size], slot[_VALUES.size:]
    if _CHECKSUM.unpack(checksum)[0] != crc32(payload):
        return None
    values = _VALUES.unpack(payload)
    return values if values[0] == chunk_id and values[2] > 0 else None


def _file_stamp(file_stat):
    return (file_stat.st_ino, file_stat.st_mtime_ns) if file_stat is not None else (0, 0)


def _matches_file(path, size, stamp):
    try:
        file_stat = path.stat(follow_symlinks=False)
    except FileNotFoundError:
        return False
    return S_ISREG(file_stat.st_mode) and file_stat.st_size == size and _file_stamp(file_stat) == stamp


def _write_bytes(stream, data):
    offset = 0
    view = memoryview(data)
    while offset < len(data):
        written = stream.write(view[offset:])
        if not written:
            raise OSError(f"Short write to chunk receipts: {stream.name}")
        offset += written


class AcceptedChunks(Sequence):
    """Read completed chunk metadata in plan order without retaining a list."""

    def __init__(self, work_dir, n_chunks, annotated, *, start_chunk=0):
        self.path = work_dir / "accepted_receipts.bin"
        self.directory = work_dir / "accepted"
        self.annotated = annotated
        self.n_chunks = n_chunks
        self._chunk_ids = range(start_chunk, start_chunk + n_chunks)

    def __len__(self):
        return self.n_chunks

    def chunk_directory(self, chunk_id):
        return self.directory / f"chunk_{chunk_id:08d}"

    def _result(self, values):
        (
            chunk_id, _, reads, bases, substitutions, insertions, deletions,
            fasta_bytes, annotations_bytes, fallback_substitutions, fallback_insertions,
        ) = values[:11]
        directory = self.chunk_directory(chunk_id)
        return ChunkResult(
            chunk_id=chunk_id, attempt_dir=directory, fasta=directory / "reads.fasta",
            annotations=directory / "annotations.tsv" if self.annotated else None,
            reads=reads, bases=bases, substitutions=substitutions, insertions=insertions,
            deletions=deletions, fasta_bytes=fasta_bytes, annotations_bytes=annotations_bytes,
            kmer_fallback_substitutions=fallback_substitutions,
            kmer_fallback_insertions=fallback_insertions,
        )

    def _read(self, indices):
        if not indices:
            return
        with self.path.open("rb", buffering=64 * 1024) as stream:
            stream.seek(_slot_offset(indices.start))
            for chunk_id in indices:
                if indices.step != 1:
                    stream.seek(_slot_offset(chunk_id))
                values = _decode(chunk_id, stream.read(_SLOT_SIZE))
                if values is None:
                    raise OSError(f"Missing or invalid accepted receipt for chunk {chunk_id}")
                yield self._result(values)

    def __iter__(self):
        return self._read(self._chunk_ids)

    def __getitem__(self, item):
        if isinstance(item, slice):
            return list(self._read(self._chunk_ids[item]))
        try:
            chunk_id = self._chunk_ids[index(item)]
        except IndexError:
            raise IndexError("accepted chunk index out of range") from None
        with closing(self._read(range(chunk_id, chunk_id + 1))) as results:
            return next(results)


class ReceiptJournal:
    """Record checked files before promotion; a matching final path commits the slot."""

    def __init__(self, accepted, plan, resume):
        self.accepted = accepted
        self.header = _HEADER.pack(_MAGIC, plan.n_chunks, plan.total_reads, accepted.annotated)
        self.resume = resume

    def __enter__(self):
        path = self.accepted.path
        try:
            stream = path.open("r+b", buffering=0) if self.resume else path.open("x+b", buffering=0)
        except FileNotFoundError:
            if not self.resume:
                raise
            stream = path.open("x+b", buffering=0)
        try:
            header = stream.read(_HEADER.size)
            if header != self.header:
                if not self.header.startswith(header):
                    raise ValueError(f"Chunk receipt header does not match the current plan: {path}")
                # Parent can stop partway through writing the header before doing any work.
                stream.seek(0)
                _write_bytes(stream, self.header)
        except BaseException:
            stream.close()
            raise
        self.stream = stream
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stream.close()

    def record(self, task, result, fasta_stat, annotation_stat):
        payload = _VALUES.pack(
            result.chunk_id, task.first_read_id, result.reads, result.bases, result.substitutions,
            result.insertions, result.deletions, result.fasta_bytes, result.annotations_bytes,
            result.kmer_fallback_substitutions, result.kmer_fallback_insertions,
            *_file_stamp(fasta_stat), *_file_stamp(annotation_stat),
        )
        self.stream.seek(_slot_offset(task.chunk_id))
        # Unbuffered writes survive termination of the simulator process. The
        # checksum detects an interrupted slot write when the run resumes.
        _write_bytes(self.stream, payload + _CHECKSUM.pack(crc32(payload)))

    def restore(self, task):
        self.stream.seek(_slot_offset(task.chunk_id))
        values = _decode(task.chunk_id, self.stream.read(_SLOT_SIZE))
        if values is None or values[1] != task.first_read_id or values[2] != task.n_reads:
            return None
        result = self.accepted._result(values)
        if result.attempt_dir.is_symlink() or not _matches_file(result.fasta, result.fasta_bytes, values[11:13]):
            return None
        if result.annotations is not None:
            if not _matches_file(result.annotations, result.annotations_bytes, values[13:15]):
                return None
        elif (result.attempt_dir / "annotations.tsv").exists():
            return None
        return result

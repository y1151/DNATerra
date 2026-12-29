"""Own and verify the files from one private block attempt."""

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from ..planning.partition_processing_range import ChunkTask
from .edits import BatchWriteCounts


@dataclass(frozen=True)
class ChunkResult:
    chunk_id: int
    attempt_dir: Path
    fasta: Path
    annotations: Path | None
    reads: int
    bases: int
    substitutions: int
    insertions: int
    deletions: int
    fasta_bytes: int
    annotations_bytes: int
    kmer_fallback_substitutions: int = 0
    kmer_fallback_insertions: int = 0


class ChunkWriter:
    """Write one attempt's FASTA and optional headerless TSV using exclusive creation."""

    def __init__(self, task: ChunkTask, attempt_dir: Path, write_annotations: bool):
        self._task = task
        self._attempt_dir = attempt_dir
        self._fasta_path = attempt_dir / "reads.fasta"
        self._annotations_path = attempt_dir / "annotations.tsv" if write_annotations else None
        self._outputs = ExitStack()
        self._fasta: BinaryIO | None = None
        self._annotations: BinaryIO | None = None
        self._fasta_bytes = 0
        self._annotations_bytes = 0

    def __enter__(self):
        with ExitStack() as opening:
            self._fasta = opening.enter_context(self._fasta_path.open("xb"))
            if self._annotations_path is not None:
                self._annotations = opening.enter_context(self._annotations_path.open("xb"))
            self._outputs = opening.pop_all()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return self._outputs.__exit__(exc_type, exc_value, traceback)

    @staticmethod
    def _write_bytes(stream: BinaryIO, data: bytearray) -> int:
        written = stream.write(data)
        if written != len(data):
            raise OSError(f"Short write to {stream.name}: {written} of {len(data)} bytes")
        return written

    def write_fasta_bytes(self, data: bytearray) -> None:
        if self._fasta is None or self._fasta.closed:
            raise RuntimeError("FASTA output is not open")
        self._fasta_bytes += self._write_bytes(self._fasta, data)

    def write_annotation_bytes(self, data: bytearray) -> None:
        if self._annotations is None or self._annotations.closed:
            raise RuntimeError("Annotation output is not open")
        self._annotations_bytes += self._write_bytes(self._annotations, data)

    def finish(
        self,
        counts: BatchWriteCounts,
        annotation_rows: int,
        *,
        kmer_fallback_substitutions: int = 0,
        kmer_fallback_insertions: int = 0,
    ) -> ChunkResult:
        """Close and verify this attempt before returning its receipt to the parent."""
        self._outputs.close()

        if counts.reads != self._task.n_reads:
            raise ValueError(f"Chunk {self._task.chunk_id}: expected {self._task.n_reads} reads, wrote {counts.reads}")
        expected_annotation_rows = counts.reads if self._annotations_path is not None else 0
        if annotation_rows != expected_annotation_rows:
            raise ValueError(
                f"Chunk {self._task.chunk_id}: expected {expected_annotation_rows} annotation rows, "
                f"wrote {annotation_rows}"
            )
        self._verify_size(self._fasta_path, self._fasta_bytes)
        if self._annotations_path is not None:
            self._verify_size(self._annotations_path, self._annotations_bytes)

        return ChunkResult(
            chunk_id=self._task.chunk_id,
            attempt_dir=self._attempt_dir,
            fasta=self._fasta_path,
            annotations=self._annotations_path,
            reads=counts.reads,
            bases=counts.bases,
            substitutions=counts.substitutions,
            insertions=counts.insertions,
            deletions=counts.deletions,
            fasta_bytes=self._fasta_bytes,
            annotations_bytes=self._annotations_bytes,
            kmer_fallback_substitutions=kmer_fallback_substitutions,
            kmer_fallback_insertions=kmer_fallback_insertions,
        )

    @staticmethod
    def _verify_size(path: Path, expected_bytes: int) -> None:
        actual_bytes = path.stat().st_size
        if actual_bytes != expected_bytes:
            raise OSError(f"Unexpected output size for {path}: {actual_bytes} instead of {expected_bytes} bytes")

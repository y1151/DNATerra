"""Generate and verify one block using either source of edit candidates."""

from pathlib import Path

import numpy as np

from ..planning.partition_processing_range import ChunkTask
from ..io.parameters import OutputOptions
from ..io.reference import ReferenceReader
from ..utils.randomness import RandomStream, rng_for
from .annotations import build_ids_table, write_annotations
from .chunk_io import ChunkResult, ChunkWriter
from .edits import apply_and_write_batch, compile_effective_edits
from .event_source import EventSource


def _assemble_reference_reads(
    task: ChunkTask, reader: ReferenceReader, *, include_source_ids: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Expand planned copies into read rows and optional source reference IDs."""
    reader.check_current()
    references = np.empty((task.n_reads, reader.seq_length), dtype=np.uint8)
    ref_ids = np.empty(task.n_reads, dtype=np.int64) if include_source_ids else None
    start = 0
    for ref_id, _, count in task.ranges:
        ref_id, count = int(ref_id), int(count)
        stop = start + count
        if count <= 0 or stop > task.n_reads:
            raise ValueError(f"chunk {task.chunk_id}: invalid reference copy count")
        references[start:stop] = np.frombuffer(reader.read_bases(ref_id), dtype=np.uint8)
        if ref_ids is not None:
            ref_ids[start:stop] = ref_id
        start = stop
    if start != task.n_reads:
        raise ValueError(f"chunk {task.chunk_id}: ranges do not cover the planned reads")
    reader.check_current()
    return references, ref_ids


def generate_chunk(
    task: ChunkTask,
    reader: ReferenceReader,
    event_source: EventSource,
    attempt_dir: Path,
    seed: int,
    output_options: OutputOptions,
) -> ChunkResult:
    """Read, edit and write one private attempt with a deterministic block RNG."""
    annotation_mode = output_options.annotations
    if annotation_mode not in {"none", "source", "edits"}:
        raise ValueError(f"Unknown annotation mode: {annotation_mode}")
    references, ref_ids = _assemble_reference_reads(
        task, reader, include_source_ids=annotation_mode != "none",
    )

    rng = rng_for(seed, RandomStream.CHUNK_EVENTS, task.chunk_id)
    readonly_references = references.view()
    readonly_references.flags.writeable = False
    batch = event_source.events_for_chunk(task, readonly_references, rng)
    effective_edits = compile_effective_edits(references, batch.events)
    fallback_substitutions = batch.kmer_fallback_substitutions
    fallback_insertions = batch.kmer_fallback_insertions
    del batch, readonly_references
    ids = build_ids_table(references, effective_edits) if annotation_mode == "edits" else None

    with ChunkWriter(task, attempt_dir, ref_ids is not None) as writer:
        counts = apply_and_write_batch(
            references, effective_edits, task.first_read_id, writer.write_fasta_bytes,
            buffer_bytes=output_options.fasta_buffer_bytes,
        )
        annotation_rows = 0
        if ref_ids is not None:
            annotation_rows = write_annotations(
                task.first_read_id, ref_ids, ids, writer.write_annotation_bytes,
                buffer_bytes=output_options.annotation_buffer_bytes,
            )
        return writer.finish(
            counts, annotation_rows,
            kmer_fallback_substitutions=fallback_substitutions,
            kmer_fallback_insertions=fallback_insertions,
        )

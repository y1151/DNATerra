"""Summarize the reads and annotations accepted during a simulation."""

from dataclasses import dataclass
from pathlib import Path

from ..io.parameters import OutputOptions
from .shuffle import SHUFFLED_ID_EXTRA_BYTES


@dataclass(frozen=True)
class RunResult:
    mode: str
    output: Path
    reference_records: int
    reference_length: int
    planned_reads: int
    reads: int
    bases: int
    substitutions: int
    insertions: int
    deletions: int
    reference_nt_exposure: int
    error_rates_per_1000_reference_nt: dict[str, float] | None
    fasta_bytes: int
    annotations_bytes: int
    chunks: int
    workers_used: int
    seed: int
    options: OutputOptions
    stages_seconds: dict[str, float]
    total_seconds: float
    artifacts: tuple[Path, ...]
    profile: dict
    artifact_index: Path | None = None
    artifact_count: int = 0


def summarize_counts(reference, plan, accepted, *, order="planned"):
    """Collect accepted output counts and rates per original reference site."""
    counts = dict(
        reference_records=int(reference.n_records),
        reference_length=int(reference.seq_length),
        planned_reads=int(plan.total_reads),
        reads=0,
        bases=0,
        substitutions=0,
        insertions=0,
        deletions=0,
        fasta_bytes=0,
        annotations_bytes=0,
        chunks=0,
    )
    for chunk in accepted:
        counts["reads"] += chunk.reads
        counts["bases"] += chunk.bases
        counts["substitutions"] += chunk.substitutions
        counts["insertions"] += chunk.insertions
        counts["deletions"] += chunk.deletions
        counts["fasta_bytes"] += chunk.fasta_bytes
        counts["annotations_bytes"] += chunk.annotations_bytes
        counts["chunks"] += 1
    # Report one copy per read. When both orders are kept, use the planned copy.
    if order == "shuffled":
        extra = counts["reads"] * SHUFFLED_ID_EXTRA_BYTES
        counts["fasta_bytes"] += extra
        if counts["annotations_bytes"]:
            counts["annotations_bytes"] += extra
    exposure = counts["reads"] * counts["reference_length"]
    substitutions = counts["substitutions"]
    insertions = counts["insertions"]
    deletions = counts["deletions"]
    if counts["bases"] != exposure + insertions - deletions:
        raise ValueError("Generated nucleotide count does not match the applied insertions and deletions")
    rates = None
    if exposure:
        rates = {
            "substitution": 1000 * substitutions / exposure,
            "insertion": 1000 * insertions / exposure,
            "deletion": 1000 * deletions / exposure,
            "total": 1000 * (substitutions + insertions + deletions) / exposure,
        }
    counts["reference_nt_exposure"] = exposure
    counts["error_rates_per_1000_reference_nt"] = rates
    return counts

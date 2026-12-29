"""Count copies for each reference from the ordered chunk plan."""

from collections.abc import Iterator
from itertools import groupby

from ..planning.partition_processing_range import ChunkPlan


def iter_reference_counts(plan: ChunkPlan, reference_count: int) -> Iterator[tuple[int, int]]:
    """Yield one-based reference IDs and copy counts, including zero counts."""
    if reference_count < 0:
        raise ValueError("reference_count must be nonnegative")

    ranges = (span for task in plan.iter_tasks() for span in task.ranges)
    next_ref = 0
    emitted_copies = 0
    for ref_id, spans in groupby(ranges, key=lambda span: int(span[0])):
        if not next_ref <= ref_id < reference_count:
            raise ValueError(f"out-of-order or invalid reference ID {ref_id + 1} in chunk plan")

        copies = 0
        for _, copy_start, count in spans:
            count = int(count)
            if int(copy_start) != copies or count <= 0:
                raise ValueError(f"noncontiguous copy range for reference {ref_id + 1}")
            copies += count

        for missing_ref in range(next_ref, ref_id):
            yield missing_ref + 1, 0
        yield ref_id + 1, copies
        emitted_copies += copies
        next_ref = ref_id + 1

    if emitted_copies != plan.total_reads:
        raise ValueError(
            f"reference counts account for {emitted_copies} copies, but the plan has {plan.total_reads} reads"
        )

    for missing_ref in range(next_ref, reference_count):
        yield missing_ref + 1, 0

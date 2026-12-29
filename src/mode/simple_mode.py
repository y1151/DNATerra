"""The explicit simulation from user-provided counts and edits."""

from ..generation.explicit_events import ExplicitEventSource, index_events_by_chunk
from ..generation.parallel import run_chunks
from ..io.explicit_input import load_copy_counts
from ..io.reference import scan_reference
from ..planning.partition_processing_range import build_sparse_chunk_plan
from .workspace import RunWorkspace


def run_simple(common, explicit_spec):
    with RunWorkspace(common, "explicit", explicit_spec) as run:
        with run.stage("reference"):
            reference = scan_reference(common.reference, common.reference_count)
            run.record_inputs(reference=reference.fingerprint)
        with run.stage("plan"):
            counts = load_copy_counts(
                explicit_spec.copies, reference.n_records, work_dir=run.preparation,
                cleanup_retry_delays=common.settings.cleanup_retry_delays_seconds,
                record_fingerprint=lambda fingerprint: run.record_inputs(copies=fingerprint),
            )
            plan = build_sparse_chunk_plan(counts, common.reads_per_chunk, run.preparation)
        with run.stage("event_index"):
            event_index = index_events_by_chunk(
                plan, reference, explicit_spec.events, run.preparation,
                record_fingerprint=lambda fingerprint: run.record_inputs(events=fingerprint),
            )
            event_source = ExplicitEventSource(event_index)
        run.begin_generation(plan)
        with run.stage("generation"):
            accepted, workers = run_chunks(
                plan, reference, event_source, common, run.path, resume=run.reuse_chunks,
            )
        return run.finish(reference, plan, accepted, workers)

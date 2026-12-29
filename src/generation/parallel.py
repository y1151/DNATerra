"""Bounded chunk scheduling, transient retries, and receipt acceptance."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack
from itertools import chain
from operator import index
from pathlib import Path
from stat import S_ISREG
from tempfile import mkdtemp
from time import monotonic
import atexit
import errno
import logging
import sys

from ..io.reference import ReferencePosition, ReferenceReader
from .chunk import generate_chunk
from .event_source import EventSource
from .receipts import AcceptedChunks, ReceiptJournal


_TRANSIENT = {errno.EAGAIN, errno.EINTR, errno.ESTALE, errno.ETIMEDOUT}
_WORKER = None
logger = logging.getLogger(__name__)


def _open_worker_resources(plan, reference, event_source: EventSource, reference_start):
    global _WORKER
    with ExitStack() as resources:
        reader = resources.enter_context(ReferenceReader(reference, reference_start))
        read_task = resources.enter_context(plan.open_reader())
        _WORKER = reader, read_task, event_source
        atexit.register(resources.pop_all().close)


def _execute_attempt(chunk_id, attempt_dir, seed, options):
    reader, read_task, event_source = _WORKER
    task = read_task(chunk_id)
    return generate_chunk(task, reader, event_source, attempt_dir, seed, options)


def _retryable(error, number, task, retries, operation="generate"):
    if error.errno not in _TRANSIENT or number >= retries:
        return False
    logger.warning("Retrying %s for chunk %s after transient I/O error: %s", operation, task.chunk_id, error)
    return True


def _retry_io(action, task, retries, operation):
    for number in range(retries + 1):
        try:
            return action()
        except OSError as error:
            if not _retryable(error, number, task, retries, operation):
                raise


def _attempt_directory(staging, task, attempt, retries):
    directory = staging / f"{task.chunk_id:08d}-{attempt}"
    _retry_io(lambda: directory.mkdir(exist_ok=True), task, retries, "create attempt directory")
    return directory


def _checked_attempt_files(task, result, attempt_dir, annotated):
    fasta = attempt_dir / "reads.fasta"
    if result.fasta != fasta or not result.fasta_bytes:
        raise RuntimeError(f"Incomplete FASTA for chunk {task.chunk_id}")
    fasta_stat = fasta.stat(follow_symlinks=False)
    if not S_ISREG(fasta_stat.st_mode) or fasta_stat.st_size != result.fasta_bytes:
        raise RuntimeError(f"Incomplete FASTA for chunk {task.chunk_id}")

    if annotated != (result.annotations is not None):
        raise RuntimeError(f"Wrong annotation layout for chunk {task.chunk_id}")
    annotation_stat = None
    if annotated:
        annotations = attempt_dir / "annotations.tsv"
        if result.annotations != annotations or not result.annotations_bytes:
            raise RuntimeError(f"Incomplete annotations for chunk {task.chunk_id}")
        annotation_stat = annotations.stat(follow_symlinks=False)
        if not S_ISREG(annotation_stat.st_mode) or annotation_stat.st_size != result.annotations_bytes:
            raise RuntimeError(f"Incomplete annotations for chunk {task.chunk_id}")
    return fasta_stat, annotation_stat

def _path_exists(path):
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def _accept_chunk_result(task, result, attempt_dir, journal, retries):
    if result.chunk_id != task.chunk_id or result.reads != task.n_reads:
        raise RuntimeError(f"Unexpected chunk receipt for chunk {task.chunk_id}")
    if Path(result.attempt_dir) != attempt_dir:
        raise RuntimeError(f"Unexpected attempt directory for chunk {task.chunk_id}")
    if result.bases < result.reads:
        raise RuntimeError(f"Empty read reported for chunk {task.chunk_id}")

    final = journal.accepted.chunk_directory(task.chunk_id)
    file_stats = None
    prepared = False
    rename_attempted = False

    def commit():
        nonlocal file_stats, prepared, rename_attempted
        if not prepared:
            if _path_exists(final):
                raise RuntimeError(f"Duplicate receipt for chunk {task.chunk_id}")
            if file_stats is None:
                file_stats = _checked_attempt_files(task, result, attempt_dir, journal.accepted.annotated)
            journal.record(task, result, *file_stats)
            prepared = True
        if rename_attempted and _path_exists(final):
            # A network filesystem may complete the rename before reporting an error.
            if _path_exists(attempt_dir) or journal.restore(task) is None:
                raise RuntimeError(f"Ambiguous acceptance for chunk {task.chunk_id}")
            return
        rename_attempted = True
        attempt_dir.rename(final)

    _retry_io(commit, task, retries, "accept")


def _retire_untrusted_chunk(final, staging):
    if _path_exists(final):
        final.rename(staging / f"untrusted-{final.name}")


def _locate_reference_start(plan, reference, first_task, spec):
    retries = spec.settings.chunk_io_retries
    ref_id = _retry_io(
        lambda: int(plan.read(first_task.chunk_id).ranges[0, 0]), first_task, retries, "read chunk plan",
    )
    started = monotonic()
    if spec.progress:
        print(f"[reference_seek] started for reference record {ref_id + 1:,}", file=sys.stderr, flush=True)
    position = _retry_io(
        lambda: ReferenceReader.locate(reference, ref_id), first_task, retries, "locate reference start",
    )
    if spec.progress:
        print(
            f"[reference_seek] completed in {monotonic() - started:.2f} s at byte {position.byte_offset:,}",
            file=sys.stderr,
            flush=True,
        )
    return position


def _run_serial(plan, reference, event_source, spec, staging, tasks, accept, reference_start):
    retries = spec.settings.chunk_io_retries
    with ReferenceReader(reference, reference_start) as reader, plan.open_reader() as read_task:
        for summary in tasks:
            task = _retry_io(lambda: read_task(summary.chunk_id), summary, retries, "read chunk plan")
            for number in range(retries + 1):
                directory = _attempt_directory(staging, task, number, retries)
                try:
                    result = generate_chunk(task, reader, event_source, directory, spec.seed, spec.output_options)
                except OSError as error:
                    if not _retryable(error, number, task, retries):
                        raise
                else:
                    accept(task, result, directory)
                    break


def _run_parallel(plan, reference, event_source, spec, staging, tasks, accept, workers, reference_start):
    settings = spec.settings
    retries = settings.chunk_io_retries
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_open_worker_resources,
        initargs=(plan, reference, event_source, reference_start),
    ) as pool:
        pending = {}

        def submit(task, number):
            directory = _attempt_directory(staging, task, number, retries)
            future = pool.submit(_execute_attempt, task.chunk_id, directory, spec.seed, spec.output_options)
            pending[future] = task, number, directory

        try:
            for _ in range(workers * settings.worker_prefetch_factor):
                task = next(tasks, None)
                if task is None:
                    break
                submit(task, 0)
            while pending:
                completed, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
                replacements = []
                for future in completed:
                    task, number, directory = pending.pop(future)
                    try:
                        result = future.result()
                    except OSError as error:
                        if not _retryable(error, number, task, retries):
                            raise
                        replacements.append((task, number + 1))
                    else:
                        accept(task, result, directory)
                        replacements.append(None)
                # Inspect this completion batch before dispatching fresh work.
                for replacement in replacements:
                    if replacement is not None:
                        submit(*replacement)
                    elif (following_task := next(tasks, None)) is not None:
                        submit(following_task, 0)
        except BaseException:
            for future in pending:
                future.cancel()
            raise


def run_chunks(
    plan, reference, event_source: EventSource | None, spec, work_dir, *, resume=False, chunk_range=None,
):
    """Run a half-open range of global chunks and return receipts in plan order."""
    if chunk_range is None:
        start, stop, planned_reads = 0, plan.n_chunks, plan.total_reads
    else:
        start, stop = map(index, chunk_range)
        if not 0 <= start <= stop <= plan.n_chunks:
            raise ValueError(f"Invalid chunk range [{start}, {stop}) for {plan.n_chunks} chunks")
        planned_reads = 0
        if start < stop:
            first = plan.read_summary(start)
            last = first if start + 1 == stop else plan.read_summary(stop - 1)
            planned_reads = last.first_read_id + last.n_reads - first.first_read_id

    chunk_count = stop - start
    if chunk_count and event_source is None:
        raise ValueError("A nonempty chunk plan requires an event source")
    retries = spec.settings.chunk_io_retries
    workers = min(spec.workers, chunk_count)
    accepted = AcceptedChunks(
        work_dir, chunk_count, spec.output_options.annotations != "none", start_chunk=start,
    )
    accepted_reads = 0
    accepted_count = 0
    last_report = 0.0

    def report_progress(state):
        nonlocal last_report
        print(
            f"[chunks] {state}: accepted {accepted_reads:,}/{planned_reads:,} reads, "
            f"{accepted_count:,}/{chunk_count:,} chunks",
            file=sys.stderr,
            flush=True,
        )
        last_report = monotonic()

    def count_accepted(task):
        nonlocal accepted_reads, accepted_count
        accepted_count += 1
        accepted_reads += task.n_reads
        if (
            spec.progress
            and accepted_count < chunk_count
            and (
                accepted_count == 1
                or monotonic() - last_report >= spec.settings.progress_interval_seconds
            )
        ):
            report_progress("progress")

    if spec.progress:
        report_progress("started")
    if workers == 0:
        if spec.progress:
            report_progress("completed")
        return accepted, 0

    attempts = work_dir / "attempts"
    attempts.mkdir(exist_ok=resume)
    # Invocation-specific staging prevents old workers from colliding with a resumed run.
    staging = Path(mkdtemp(prefix="generation-", dir=attempts))
    accepted.directory.mkdir(exist_ok=resume)

    with ReceiptJournal(accepted, plan, resume) as journal:
        def missing_tasks():
            for task in plan.iter_summaries(start, stop):
                if resume:
                    previous = _retry_io(lambda: journal.restore(task), task, retries, "read receipt")
                    if previous is not None:
                        count_accepted(task)
                        continue
                    final = accepted.chunk_directory(task.chunk_id)
                    _retry_io(lambda: _retire_untrusted_chunk(final, staging), task, retries, "retire untrusted chunk")
                yield task

        def accept(task, result, directory):
            _accept_chunk_result(task, result, directory, journal, retries)
            count_accepted(task)

        tasks = missing_tasks()
        first = next(tasks, None)
        if first is None:
            workers = 0
        else:
            # The plan orders reference IDs, so the first pending chunk bounds all later reads.
            reference_start = (
                _locate_reference_start(plan, reference, first, spec) if start else ReferencePosition()
            )
            tasks = chain((first,), tasks)
            if workers == 1:
                _run_serial(plan, reference, event_source, spec, staging, tasks, accept, reference_start)
            else:
                _run_parallel(plan, reference, event_source, spec, staging, tasks, accept, workers, reference_start)

    if accepted_count != chunk_count or accepted_reads != planned_reads:
        raise RuntimeError("Accepted chunks do not cover the read plan")
    if spec.progress:
        report_progress("completed")
    return accepted, workers

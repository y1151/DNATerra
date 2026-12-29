"""Display progress while a consumer processes a known number of items."""

from contextlib import contextmanager
from itertools import islice
import sys
from time import monotonic


_BAR_WIDTH = 20


@contextmanager
def track_progress(items, spec, label, total, unit, *, batch_size=1):
    """Measure completed chunks or rows without materializing their iterator."""
    if not spec.progress or total is None:
        yield items
        return

    stream = sys.stderr
    terminal = stream.isatty()
    interval = spec.settings.progress_interval_seconds
    last_report = monotonic()
    previous_width = 0

    def display(completed, state):
        nonlocal previous_width
        percent = 100 if state == "completed" else completed * 100 // max(total, 1)
        filled = percent * _BAR_WIDTH // 100
        bar = "#" * filled + "-" * (_BAR_WIDTH - filled)
        line = f"[{label}] [{bar}] {percent:3d}% {completed:,}/{total:,} {unit} {state}"
        if terminal:
            print(line.ljust(previous_width), file=stream, end="\n" if state == "completed" else "\r", flush=True)
            previous_width = len(line)
        else:
            print(line, file=stream, flush=True)

    def counted():
        nonlocal last_report
        source = iter(items)
        for completed in range(batch_size, total, batch_size):
            yield from islice(source, batch_size)
            now = monotonic()
            if completed == batch_size or now - last_report >= interval:
                display(completed, "running")
                last_report = now
        yield from source

    display(0, "started")
    try:
        yield counted()
    except BaseException:
        if terminal:
            print(file=stream, flush=True)
        raise
    else:
        display(total, "completed")

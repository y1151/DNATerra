"""Manage temporary directory cleanup."""

from collections.abc import Iterable
from errno import ENOTEMPTY
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import sleep


def _retry_cleanup(cleanup, retry_delays):
    for delay in retry_delays:
        try:
            cleanup()
        except OSError as error:
            if error.errno != ENOTEMPTY:
                raise
            sleep(delay)
        else:
            return
    cleanup()


def cleanup_temporary_directory(directory: TemporaryDirectory, retry_delays: Iterable[float]) -> None:
    """Retry cleanup when a filesystem briefly retains deleted directory entries."""
    _retry_cleanup(directory.cleanup, retry_delays)


def remove_temporary_tree(path: Path, retry_delays: Iterable[float]) -> None:
    """Remove an owned work tree, retrying transient directory cleanup failures."""
    def ignore_missing(_function, _path, exc_info):
        error = exc_info[1]
        if not isinstance(error, FileNotFoundError):
            raise error

    _retry_cleanup(lambda: shutil.rmtree(path, onerror=ignore_missing), retry_delays)

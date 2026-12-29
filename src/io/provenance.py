"""Capture the source, runtime, and contents of inputs actually read."""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from io import BufferedReader, RawIOBase, TextIOWrapper
import os
from pathlib import Path
import platform
import subprocess

import numpy as np
import scipy

from ..utils.paths import SOURCE_DIR


@dataclass(frozen=True)
class FileFingerprint:
    path: Path
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class ReferenceFingerprint:
    path: Path
    size_bytes: int
    prefix_sha256: str
    prefix_bytes: int
    prefix_records: int
    mtime_ns: int
    ctime_ns: int
    n_records: int
    count_method: str


FingerprintCallback = Callable[[FileFingerprint], None]


def file_identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _simulator_source_files():
    for parent, directories, names in os.walk(SOURCE_DIR):
        directories[:] = sorted(set(directories) - {"output", "profiles", "__pycache__", ".pytest_cache"})
        for name in sorted(names):
            if name.endswith(".py") or name in {"config.ini", "requirements.txt"}:
                yield Path(parent) / name


def _git_revision():
    project = SOURCE_DIR.parent
    try:
        # Path-restricted check avoids reporting the revision of an unrelated host
        # repository if the standalone source was copied into its worktree.
        subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", "src/__init__.py"],
            cwd=project, check=True, capture_output=True, timeout=3,
        )
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project, check=True, capture_output=True, text=True, timeout=3,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def capture_run_provenance():
    digest = sha256()
    for path in _simulator_source_files():
        digest.update(path.relative_to(SOURCE_DIR).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return {
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "source": {
            "git_revision": _git_revision(),
            "tree_sha256": digest.hexdigest(),
            "scope": "src Python, configuration and requirements; excludes profile inputs and outputs",
        },
        "inputs": {},
    }


class DigestReader(RawIOBase):
    """Update a digest in the same binary read used by the TSV parser."""

    def __init__(self, source):
        super().__init__()
        self.source = source
        self.digest = sha256()
        self.bytes_read = 0

    def readable(self):
        return True

    def readinto(self, buffer):
        size = self.source.readinto(buffer)
        if size:
            self.digest.update(memoryview(buffer)[:size])
            self.bytes_read += size
        return size


@contextmanager
def read_input_text(path: Path, record_fingerprint: FingerprintCallback | None):
    """Read UTF-8 TSV input and record the exact bytes consumed on a full parse."""
    if record_fingerprint is None:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            yield stream
        return

    path = path.resolve()
    with path.open("rb", buffering=0) as raw:
        identity = file_identity(os.fstat(raw.fileno()))
        reader = DigestReader(raw)
        with TextIOWrapper(BufferedReader(reader), encoding="utf-8-sig", newline="") as stream:
            yield stream
            final_identity = file_identity(os.fstat(raw.fileno()))
            if identity != final_identity or reader.bytes_read != identity[2]:
                raise ValueError(f"{path}: input changed while reading")
            record_fingerprint(FileFingerprint(path, reader.bytes_read, reader.digest.hexdigest()))

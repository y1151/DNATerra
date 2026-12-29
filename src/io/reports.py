"""Serialize run status and reference count reports."""

from collections.abc import Iterable
from dataclasses import asdict, is_dataclass
import json
from pathlib import Path

import numpy as np


def write_run_manifest(output: Path, record: dict) -> None:
    """Atomically replace run.json with a complete status record."""
    def encode(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.generic):
            return value.item()
        if is_dataclass(value):
            return asdict(value)
        raise TypeError(f"Cannot serialize {type(value).__name__}")

    temporary = output / "run.json.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, default=encode, allow_nan=False)
        stream.write("\n")
    temporary.replace(output / "run.json")


def write_ref_counts(path: Path, counts: Iterable[tuple[int, int]]) -> None:
    """Write one headerless TSV row for each reference and its copy count."""
    with Path(path).open("w", encoding="utf-8", newline="\n") as output:
        for ref_id, copies in counts:
            output.write(f"ref_{ref_id}\t{copies}\n")

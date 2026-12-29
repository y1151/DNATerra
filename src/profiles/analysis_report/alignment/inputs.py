"""Resolve an experiment's sequence inputs and write a canonical reference FASTA."""

from codecs import BOM_UTF8
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import re
import shutil


DATASET_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
DNA_SEQUENCE = re.compile(r"[ACGTRYSWKMBDHVN]+")
READ_COUNTS = {"single": 1, "merged": 1, "paired": 2, "paired_merge": 2}
PRIMER_SEQUENCE = re.compile(r"[ACGT]+")


@dataclass(frozen=True)
class PrimerTrim:
    reference_5prime: str
    reference_3prime: str
    max_5prime_overhang: int = 0
    max_3prime_overhang: int = 0


def parse_primer_trim(entry) -> PrimerTrim | None:
    if entry is None:
        return None
    if not isinstance(entry, dict):
        raise ValueError("primer_trim must be an object")
    sides = ("reference_5prime", "reference_3prime")
    bounds = ("max_5prime_overhang", "max_3prime_overhang")
    if not set(entry).issubset((*sides, *bounds)):
        raise ValueError("Unexpected primer_trim fields")
    sequences = []
    for key in sides:
        value = entry.get(key)
        if not isinstance(value, str) or not PRIMER_SEQUENCE.fullmatch(value.upper()):
            raise ValueError(f"primer_trim.{key} must be an exact DNA sequence (A, C, G or T)")
        sequences.append(value.upper())
    overhangs = []
    for key in bounds:
        value = entry.get(key, 0)
        if type(value) is not int or value < 0:
            raise ValueError(f"primer_trim.{key} must be a nonnegative integer")
        overhangs.append(value)
    return PrimerTrim(*sequences, *overhangs)


@dataclass(frozen=True)
class Dataset:
    name: str
    reference: Path
    layout: str
    reads: tuple[Path, ...]
    provenance: dict
    primer_trim: PrimerTrim | None = None


def resolve_path(root: Path, path: str) -> Path:
    if not isinstance(path, str):
        raise ValueError(f"Expected a string path, got {path!r}")
    relative = Path(path)
    if not relative.parts or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a path relative to the dataset root, got {path!r}")
    return root / relative


def load_dataset(sample_dir: Path, input_dir: Path) -> Dataset:
    manifest = sample_dir / "sample.json"
    entry = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(entry, dict):
        raise ValueError(f"Expected a sample object in {manifest}")
    name = entry["sample_id"]
    if not isinstance(name, str) or not DATASET_ID.fullmatch(name) or name != sample_dir.name:
        raise ValueError(f"Sample ID must match its folder name: {manifest}")
    layout = entry["layout"]
    reads = entry["reads"]
    if not isinstance(layout, str) or layout not in READ_COUNTS:
        raise ValueError(f"Unknown read layout for {name}: {layout!r}")
    if not isinstance(reads, list) or len(reads) != READ_COUNTS[layout]:
        raise ValueError(f"Invalid reads/layout mapping for {name}: {layout!r}")
    provenance = entry.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError(f"Expected provenance metadata in {manifest}")
    return Dataset(
        name=name,
        reference=resolve_path(input_dir, entry["reference"]),
        layout=layout,
        reads=tuple(resolve_path(input_dir, path) for path in reads),
        provenance=provenance,
        primer_trim=parse_primer_trim(entry.get("primer_trim")),
    )


def dataset_from_paths(reference: Path, reads: list[Path], *,
                       name: str | None = None, layout: str | None = None) -> Dataset:
    """Resolve file arguments into the same dataset used by sample manifests."""
    if len(reads) not in (1, 2):
        raise ValueError("--reads requires one file, or two files in mate order")
    if layout is None:
        layout = "single" if len(reads) == 1 else "paired"
    if READ_COUNTS.get(layout) != len(reads):
        raise ValueError(f"Read layout {layout!r} does not accept {len(reads)} file(s)")
    if name is None:
        first = reads[0]
        filename = first.stem if first.suffix.lower() == ".gz" else first.name
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(filename).stem).strip("._-") or "sample"
    if not DATASET_ID.fullmatch(name):
        raise ValueError("--sample-id must start with a letter or digit and use only letters, digits, ., _, or -")
    return Dataset(
        name=name,
        reference=reference.expanduser().resolve(),
        layout=layout,
        reads=tuple(path.expanduser().resolve() for path in reads),
        provenance={},
    )


def open_sequence(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig")
    return path.open("r", encoding="utf-8-sig")


def prepare_fastp_read(source: Path, target: Path) -> Path:
    """Stage a FASTQ without its leading UTF-8 BOM when fastp needs it."""
    compressed = source.suffix.lower() == ".gz"
    opener = gzip.open if compressed else open
    with opener(source, "rb") as stream:
        if stream.read(len(BOM_UTF8)) != BOM_UTF8:
            return source
        if compressed:
            target = target.with_suffix(target.suffix + ".gz")
        destination = gzip.open(target, "wb", compresslevel=1) if compressed else target.open("wb")
        with destination as output:
            shutil.copyfileobj(stream, output)
    return target


def read_format(path: Path) -> str:
    with open_sequence(path) as stream:
        header = stream.readline().rstrip()
        sequence = stream.readline().strip()
        if len(header) > 1 and header.startswith(">") and sequence:
            return "fasta"
        if len(header) > 1 and header.startswith("@") and sequence:
            separator = stream.readline()
            qualities = stream.readline().rstrip("\n\r")
            if separator.startswith("+") and len(sequence) == len(qualities):
                return "fastq"
    raise ValueError(f"Expected a non-empty FASTA or four-line FASTQ at {path}")


def check_inputs(dataset: Dataset) -> None:
    missing = [path for path in (dataset.reference, *dataset.reads)
               if not path.is_file() or not path.stat().st_size]
    if missing:
        paths = ", ".join(str(path) for path in missing)
        note = dataset.provenance.get("note")
        message = f"Missing or empty sequence inputs for {dataset.name}: {paths}"
        if note:
            message += f"\n{note}"
        raise ValueError(message)
    if read_format(dataset.reference) != "fasta":
        raise ValueError(f"Expected reference FASTA at {dataset.reference}")
    formats = {read_format(path) for path in dataset.reads}
    if len(formats) > 1 or (dataset.layout == "paired_merge" and formats != {"fastq"}):
        raise ValueError(f"Incompatible read formats for {dataset.layout}: {dataset.reads}")
    if dataset.primer_trim is not None and formats != {"fastq"}:
        raise ValueError("Primer trimming requires FASTQ reads")


def fasta_records(path: Path):
    with open_sequence(path) as stream:
        name = None
        parts = []
        for line_number, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(parts)
                fields = line[1:].split()
                if not fields:
                    raise ValueError(f"Empty reference ID in {path}:{line_number}")
                name, parts = fields[0], []
            else:
                if name is None:
                    raise ValueError(f"Missing FASTA header in {path}:{line_number}")
                parts.append(line.upper())
        if name is not None:
            yield name, "".join(parts)


def write_reference(source: Path, target: Path, *, primer_trim: PrimerTrim | None = None) -> dict[str, int]:
    references = {}
    with target.open("w", encoding="utf-8", newline="\n") as stream:
        for name, sequence in fasta_records(source):
            if name in references:
                raise ValueError(f"Duplicate FASTA ID {name!r} in {source}")
            if not DNA_SEQUENCE.fullmatch(sequence):
                raise ValueError(f"Empty sequence or unsupported DNA bases in {name!r} of {source}")
            if primer_trim is not None:
                left, right = primer_trim.reference_5prime, primer_trim.reference_3prime
                if (len(sequence) <= len(left) + len(right) or
                        not sequence.startswith(left) or not sequence.endswith(right)):
                    raise ValueError(f"Reference {name!r} does not match both configured primer ends with a nonempty core")
                sequence = sequence[len(left):-len(right)]
            stream.write(f">{name}\n")
            for position in range(0, len(sequence), 80):
                stream.write(sequence[position:position + 80] + "\n")
            references[name] = len(sequence)
    if not references:
        raise ValueError(f"No FASTA records in {source}")
    return references

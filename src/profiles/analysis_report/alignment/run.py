"""Align reference and read files and export empirical noise statistics and paper figures."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import time

from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.profiles.analysis_report.alignment.inputs import (
    READ_COUNTS, Dataset, check_inputs, dataset_from_paths, load_dataset,
    prepare_fastp_read, write_reference,
)
from src.profiles.analysis_report.alignment.primers import trim_reads


class Run:
    """Record external commands and keep their logs with this experiment."""

    def __init__(self, root: Path, metadata: dict):
        self.root = root
        self.metadata = metadata
        self.commands: list[list[str]] = []
        self.started = time.monotonic()

    def save(self, status: str, error: str | None = None) -> None:
        record = {
            **self.metadata,
            "status": status,
            "elapsed_seconds": round(time.monotonic() - self.started, 3),
            "commands": self.commands,
        }
        if error:
            record["error"] = error
        temporary = self.root / ".run.json.tmp"
        temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(self.root / "run.json")

    def log(self, label: str, *commands: list[str]):
        self.commands.extend(commands)
        path = self.root / "logs" / f"{label}.log"
        stream = path.open("w", encoding="utf-8")
        stream.write(" | ".join(shlex.join(command) for command in commands) + "\n")
        stream.flush()
        print(f"[{label}] {path}", flush=True)
        self.save("running")
        return stream

    def execute(self, label: str, command: list[str], *, output: Path | None = None) -> None:
        with self.log(label, command) as log:
            if output is None:
                subprocess.run(command, stdout=log, stderr=log, check=True)
            else:
                with output.open("w", encoding="utf-8") as stream:
                    subprocess.run(command, stdout=stream, stderr=log, check=True)

    def align(self, bwa_command: list[str], sort_command: list[str]) -> None:
        with self.log("align", bwa_command, sort_command) as log:
            with subprocess.Popen(bwa_command, stdout=subprocess.PIPE, stderr=log) as bwa:
                try:
                    subprocess.run(sort_command, stdin=bwa.stdout, stdout=log, stderr=log, check=True)
                finally:
                    bwa.stdout.close()
                if bwa.wait():
                    raise subprocess.CalledProcessError(bwa.returncode, bwa_command)


def require_tool(name: str) -> str:
    executable = shutil.which(os.environ.get(name.upper(), name))
    if executable is None:
        raise ValueError(f"Install {name} on PATH or set {name.upper()} to its executable")
    return executable


def tool_version(name: str, executable: str) -> str | None:
    command = [executable] if name == "bwa" else [executable, "--version"]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding="utf-8", errors="replace", timeout=15, check=False)
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if name == "bwa":
        return next((line.partition(":")[2].strip() for line in lines if line.startswith("Version:")), None)
    return lines[0] if result.returncode == 0 and lines else None


def verify_bam_dictionary(bam: Path, references: dict[str, int]) -> int:
    import pysam

    with pysam.AlignmentFile(str(bam), "rb") as source:
        observed = dict(zip(source.references, source.lengths))
        mapped = source.mapped
    if references != observed:
        missing = references.keys() - observed.keys()
        extra = observed.keys() - references.keys()
        wrong_length = sum(references[name] != observed[name] for name in references.keys() & observed.keys())
        raise ValueError(
            f"BAM and FASTA dictionaries differ ({len(missing)} missing, {len(extra)} extra, "
            f"{wrong_length} different lengths): {bam}"
        )
    return mapped


def align_reads(run: Run, dataset: Dataset, reference: Path, tools: dict[str, str], threads: int) -> Path:
    align_dir = reference.parent
    reads = list(map(str, dataset.reads))
    if dataset.layout == "paired_merge":
        merged = align_dir / "merged.fastq.gz"
        with TemporaryDirectory(prefix="fastp-input-", dir=align_dir) as temporary:
            prepared = [
                prepare_fastp_read(source, Path(temporary) / f"read_{mate}.fastq")
                for mate, source in enumerate(dataset.reads, 1)
            ]
            normalized = [str(source) for source, staged in zip(dataset.reads, prepared, strict=True)
                          if source != staged]
            if normalized:
                run.metadata["fastp_input_bom_removed"] = normalized
            run.execute("fastp", [
                tools["fastp"], "-i", str(prepared[0]), "-I", str(prepared[1]), "--merge",
                "--merged_out", str(merged), "--html", str(align_dir / "fastp.html"),
                "--json", str(align_dir / "fastp.json"), "-w", str(threads),
            ])
        reads = [str(merged)]

    run.execute("bwa-index", [tools["bwa"], "index", str(reference)])
    bam = align_dir / "aligned.sorted.bam"
    run.align(
        [tools["bwa"], "mem", "-t", str(max(1, threads - 1)), str(reference), *reads],
        [tools["samtools"], "sort", "-T", str(align_dir / "sort"), "-o", str(bam), "-"],
    )
    run.execute("bam-index", [tools["samtools"], "index", str(bam)])
    return bam


def prepare_reference(run: Run, dataset: Dataset, reference: Path) -> dict[str, int]:
    trim = dataset.primer_trim
    if trim is None:
        return write_reference(dataset.reference, reference)
    with run.log("primer-reference") as log, TemporaryDirectory(dir=reference.parent) as temporary:
        candidate = Path(temporary) / reference.name
        references = write_reference(dataset.reference, candidate, primer_trim=trim)
        candidate.replace(reference)
        run.metadata["primer_trim"] = {
            "settings": asdict(trim),
            "reference_removed_5prime_nt": len(trim.reference_5prime),
            "reference_removed_3prime_nt": len(trim.reference_3prime),
            "reference_records": len(references),
            "reference_length_min": min(references.values()),
            "reference_length_max": max(references.values()),
            "position_coordinates": "one_based_in_trimmed_reference",
        }
        log.write(json.dumps(run.metadata["primer_trim"], indent=2) + "\n")
    return references


def create_bam(run: Run, dataset: Dataset, reference: Path, tools: dict[str, str], threads: int) -> Path:
    trim = dataset.primer_trim
    if trim is None:
        return align_reads(run, dataset, reference, tools, threads)
    with TemporaryDirectory(prefix="primer-trim-", dir=reference.parent) as temporary:
        with run.log("primer-trim") as log:
            reads, counts = trim_reads(dataset.reads, Path(temporary), trim)
            report = reference.parent / "primer_trim.json"
            details = run.metadata["primer_trim"]
            details["read_counts"] = counts
            details["report"] = str(report)
            output = json.dumps(details, indent=2) + "\n"
            report.write_text(output, encoding="utf-8")
            log.write(output)
        if counts["output_records"] == 0:
            raise ValueError("Primer trimming left no nonempty records for alignment")
        return align_reads(run, replace(dataset, reads=reads), reference, tools, threads)


def run_experiment(run: Run, dataset: Dataset, tools: dict[str, str], threads: int, *, figures: bool = True) -> None:
    align_dir = run.root / "alignment"
    align_dir.mkdir()
    tables = run.root / "tables"
    reference = align_dir / "reference.fasta"
    references = prepare_reference(run, dataset, reference)
    run.execute("fasta-index", [tools["samtools"], "faidx", str(reference)])

    bam = create_bam(run, dataset, reference, tools, threads)
    run.metadata["analyzed_bam"] = str(bam)
    run.execute("bam-check", [tools["samtools"], "quickcheck", str(bam)])
    mapped = verify_bam_dictionary(bam, references)
    run.metadata["mapped_records"] = mapped
    if mapped == 0:
        warning = "BWA reported zero mapped records. The statistics describe an empty alignment."
        run.metadata["warning"] = warning
        print(warning, file=sys.stderr, flush=True)
    run.execute("flagstat", [tools["samtools"], "flagstat", str(bam)], output=align_dir / "flagstat.txt")
    run.execute("statistics", [
        sys.executable, "-B", str(HERE.parent / "sequencing_statistics"),
        "--bam", str(bam), "--ref", str(reference), "--name", dataset.name, "--output", str(tables),
    ])
    if figures:
        run.execute("figures", [
            sys.executable, "-B", str(HERE / "plots.py"),
            "--tables", str(tables), "--sample", dataset.name, "--output", str(run.root / "figures"),
        ])


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sample_dir", nargs="?", type=Path, help="Experiment directory containing sample.json")
    cli.add_argument("--inputs", type=Path, help="Override the manifest's inputs directory")
    cli.add_argument("--ref", type=Path, help="Reference FASTA for a new experiment")
    cli.add_argument("--reads", type=Path, nargs="+", metavar="FILE",
                     help="One read file, or two mate files in R1/R2 order")
    cli.add_argument("--sample-id", help="Output name for direct inputs (default: first read filename)")
    cli.add_argument("--layout", choices=READ_COUNTS,
                     help="Direct read layout (default: single for one file, paired for two)")
    default_output = PROJECT / "reproducibility/01_empirical_noise/output"
    cli.add_argument("--output-root", type=Path, default=Path(os.getenv("DNATERRA_ALIGNMENT_OUTPUT", default_output)),
                     help="Directory where this experiment's output folder is created")
    cli.add_argument("--threads", type=int, default=os.getenv("SLURM_CPUS_PER_TASK", "8"),
                     help="CPU budget (default Slurm CPUs per task, or 8)")
    cli.add_argument("--skip-figures", action="store_true", help="Export all statistics without rendering figures")
    cli.add_argument("--check", action="store_true", help="Check selected input paths and print the resolved mapping")
    return cli


def select_dataset(args: argparse.Namespace) -> tuple[Dataset, Path | None]:
    if args.sample_dir is not None:
        if any(value is not None for value in (args.ref, args.reads, args.sample_id, args.layout)):
            raise ValueError("Use either a sample directory or direct --ref and --reads arguments")
        sample_dir = args.sample_dir.resolve()
        input_dir = (args.inputs or sample_dir / "inputs").resolve()
        return load_dataset(sample_dir, input_dir), sample_dir / "sample.json"

    if args.inputs is not None:
        raise ValueError("--inputs requires a sample directory containing a manifest")
    if args.ref is None or args.reads is None:
        raise ValueError("Supply a sample directory or both --ref and --reads")
    return dataset_from_paths(args.ref, args.reads, name=args.sample_id, layout=args.layout), None


def main() -> None:
    cli = parser()
    args = cli.parse_args()
    if args.threads < 1:
        cli.error("--threads must be positive")

    try:
        dataset, manifest = select_dataset(args)
        check_inputs(dataset)
        inputs = json.loads(json.dumps(asdict(dataset), default=str))
        if dataset.primer_trim is None:
            inputs.pop("primer_trim")
        if args.check:
            print(json.dumps(inputs, indent=2, ensure_ascii=False))
            return

        # Check Python and external tools before reserving a run directory.
        import matplotlib
        import numpy
        import pysam
        import scipy

        tools = {"bwa": require_tool("bwa"), "samtools": require_tool("samtools")}
        if dataset.layout == "paired_merge":
            tools["fastp"] = require_tool("fastp")
        versions = {name: tool_version(name, executable) for name, executable in tools.items()}
        root = args.output_root.resolve() / dataset.name
        if root.exists():
            raise ValueError(f"Output already exists: {root}. Choose another --output-root for a rerun.")
        root.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError, KeyError, ImportError, subprocess.TimeoutExpired) as error:
        cli.exit(2, f"{error}\n")

    run = Run(root, {
        "dataset": dataset.name,
        "inputs": inputs,
        "manifest": str(manifest) if manifest is not None else None,
        "threads": args.threads,
        "figures_requested": not args.skip_figures,
        "node": socket.gethostname(),
        "slurm_job_id": os.getenv("SLURM_JOB_ID"),
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "python_packages": {m.__name__: m.__version__ for m in (numpy, scipy, pysam, matplotlib)},
        "tools": {name: {"path": executable, "version": versions[name]} for name, executable in tools.items()},
    })
    if note := dataset.provenance.get("note"):
        print(note, flush=True)
    (root / "logs").mkdir()
    run.save("running")
    try:
        run_experiment(run, dataset, tools, args.threads, figures=not args.skip_figures)
    except (Exception, KeyboardInterrupt) as error:
        run.save("failed", str(error) or type(error).__name__)
        cli.exit(1, f"Failed: {error}\nRun and logs: {root}\n")
    run.save("complete")
    print(f"Results: {root}")


if __name__ == "__main__":
    main()

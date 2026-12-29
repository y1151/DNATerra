"""Analyze reads or annotations and write a standalone HTML report."""

import argparse
import logging
import os
from pathlib import Path
import sys
from tempfile import mkdtemp

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "src.profiles.analysis_report"

from .offline_html import write_report_html
from .report import HERE, ReportInput, build_report


INPUT_LABELS = {
    "alignment": "Reference and sequencing reads",
    "bam": "Aligned BAM",
    "tsv": "DNATerra simulator TSVs",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output", type=Path, metavar="DIR",
                        help="New result directory (default: a run directory under output/)")
    common.add_argument("--threads", type=int, metavar="N",
                        help="Alignment CPU budget (default: Slurm CPUs per task, or 4)")

    modes = parser.add_subparsers(dest="command", required=True)
    align = modes.add_parser("align", parents=[common], help="Align FASTQ reads to a reference FASTA")
    align.add_argument("--ref", dest="reference", required=True, metavar="FASTA")
    align.add_argument("--reads", required=True, nargs="+", metavar="FASTQ",
                       help="One single-end file, or two files in mate order")

    bam = modes.add_parser("bam", parents=[common], help="Analyze an aligned BAM")
    bam.add_argument("--bam", required=True, metavar="BAM")

    tsv = modes.add_parser("tsv", parents=[common], help="Analyze all three simulator TSVs")
    tsv.add_argument("--ref-count", required=True, metavar="TSV")
    tsv.add_argument("--read-ids", required=True, metavar="TSV")
    tsv.add_argument("--cigar-md", required=True, metavar="TSV")
    return parser


def _request(args: argparse.Namespace) -> ReportInput:
    supplied = vars(args).copy()
    command = supplied.pop("command")
    supplied.pop("output")
    supplied.pop("threads")
    supplied["mode"] = "alignment" if command == "align" else command
    if command == "align":
        reads = supplied.pop("reads")
        if len(reads) not in (1, 2):
            raise ValueError("--reads accepts one FASTQ or a pair of FASTQ files.")
        supplied.update(zip(("read1", "read2"), reads))
    return ReportInput.from_json(supplied)


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        request = _request(args)
        threads = args.threads if args.threads is not None else int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
        if threads < 1:
            raise ValueError("--threads must be positive.")
        if args.output is None:
            default = HERE / "output"
            default.mkdir(exist_ok=True)
            root = Path(mkdtemp(prefix=f"{args.command}_", dir=default))
        else:
            root = args.output.expanduser().resolve()
            root.mkdir(parents=True, mode=0o700)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    print(f"Output: {root}", flush=True)
    try:
        result = build_report(request, root, threads, lambda stage: print(stage, flush=True))
        output = write_report_html(root, result, INPUT_LABELS[request.mode])
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Analysis failed: {error}\n")
    print(f"Report: {output}", flush=True)


if __name__ == "__main__":
    main()

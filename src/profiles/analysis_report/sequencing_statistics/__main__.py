"""Command-line entry point for BAM statistics."""

import argparse
import logging
import sys
from pathlib import Path

# The directory entry point also works when launched outside the project.
PACKAGE = Path(__file__).resolve().parent
PROJECT = PACKAGE.parents[3]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
if not __package__:
    __package__ = "src.profiles.analysis_report.sequencing_statistics"

from src.io.settings import get_settings

from .bam import analyze_bam
from .outputs import save_outputs, save_summary_table


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    parser = argparse.ArgumentParser(description="Unified sequencing statistics from BAM file")
    parser.add_argument("--bam", required=True, help="Input BAM file path")
    parser.add_argument("--ref", required=True, help="Reference FASTA file path")
    parser.add_argument("--name", default="sample", help="Sample name (used in output filenames)")
    parser.add_argument("--output", default=".", help="Output directory")
    parser.add_argument("--synthesis", default="", help="Synthesis method (optional, for summary table)")
    parser.add_argument("--platform", default="", help="Sequencing platform (optional, for summary table)")
    args = parser.parse_args()

    results = analyze_bam(args.bam, args.ref, depth_settings=get_settings())
    save_outputs(results, args.output, args.name, args.bam, args.ref)
    save_summary_table(
        results, args.output, args.name,
        synthesis_method=args.synthesis, sequencing_platform=args.platform,
    )


if __name__ == "__main__":
    main()

"""Command line for simulation and interactive parameter selection."""

import argparse
import logging
from pathlib import Path

from .mode.normal_mode import run_normal
from .mode.simple_mode import run_simple
from .io.parameters import ExplicitSpec, OutputOptions, ProfileSpec, RunSpec
from .io.settings import (
    ANNOTATION_MODES, DEPTH_DISTRIBUTIONS, Settings, get_settings,
)


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a positive integer") from error
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def build_parser(settings: Settings):
    parser = argparse.ArgumentParser(
        description="DNATerra DNA storage noise simulator",
        epilog="Edit src/config.ini to change defaults and engine settings.",
    )
    modes = parser.add_subparsers(dest="mode", required=True)
    profile = modes.add_parser("profile", help="Simulate from an empirical profile")
    explicit = modes.add_parser("explicit", help="Apply explicit copy counts and edits")
    selector = modes.add_parser("select", help="Choose profile parameters interactively")
    selector_options = selector.add_mutually_exclusive_group()
    selector_options.add_argument("--observed-depths", type=Path,
                                  help="Original read_coverage_depth NPZ for an optional KS comparison")
    selector_options.add_argument("--show-profile", metavar="ID",
                                  help="Print a profile's empirical parameters and source information")
    selector_options.add_argument("--list-profiles", action="store_true",
                                  help="Print the catalog of all bundled noise profiles")
    for mode in profile, explicit:
        mode.add_argument("-i", "--input", required=True, type=Path, help="Equal-length A/T/C/G FASTA")
        mode.add_argument("--reference-count", required=True, type=_positive_int,
                          help="Total number of reference records in the input FASTA")
        mode.add_argument("-o", "--output", required=True, type=Path, help="Final run directory")
        mode.add_argument("--resume", action="store_true",
                          help="Continue work for this final output using matching inputs and parameters")
        workers_help = (
            "Maximum workers for generation and each enabled shuffle or merge stage. "
            f"Merging also respects [merge] max_workers (currently {settings.merge_max_workers})."
        )
        if mode is profile:
            workers_help += " Profile planning also uses this budget and reserves one worker when possible."
        mode.add_argument("--workers", type=int, help=workers_help)
        mode.add_argument("--reads-per-chunk", type=int)
        mode.add_argument("--seed", type=int)
        mode.add_argument("--annotations", choices=ANNOTATION_MODES)
        mode.add_argument("--shuffle", action=argparse.BooleanOptionalAction,
                          help="Shuffle reads across consecutive chunks. Use --no-shuffle for reference order.")
        mode.add_argument("--keep-ordered", action="store_true",
                          help="With --shuffle, also save the reads in reference order.")
        mode.add_argument("--merge-files", action=argparse.BooleanOptionalAction,
                          help="Merge chunks into one FASTA per order. Use --no-merge-files to keep separate files.")
        mode.add_argument("--ref-counts", action=argparse.BooleanOptionalAction,
                          help="Write ref_count.tsv with every reference")
        mode.add_argument("--verbose", dest="progress", action=argparse.BooleanOptionalAction,
                          help="Show detailed run status and progress bars on stderr")
        # Existing job scripts may still use the old spelling.
        mode.add_argument("--progress", action=argparse.BooleanOptionalAction, help=argparse.SUPPRESS)
        mode.add_argument("--timestamp-suffix", action=argparse.BooleanOptionalAction,
                          help="Append a run timestamp to the output directory and merged filenames")

    profile.add_argument("--profile", required=settings.profile_id is None, default=settings.profile_id,
                         help="Built-in empirical dataset ID")
    profile.add_argument("--dist", choices=DEPTH_DISTRIBUTIONS, required=True,
                         help="Read-depth distribution for this run")
    profile.add_argument("--mean", type=float,
                         help="Target mean read depth over references with at least one read")
    profile.add_argument("--cv", type=float,
                         help="Target population CV of positive integer read depths")
    profile.add_argument("--dropout", type=float,
                         help="Fraction of reference records with no reads")
    profile.add_argument("--beta-min", type=float)
    profile.add_argument("--beta-max", type=float)
    profile.add_argument("--use-kmer", action=argparse.BooleanOptionalAction,
                         help="Enable 4-mer base preferences. The bundled configuration uses single-base preferences.")
    profile.add_argument("--error-rate", type=float, nargs="+", metavar="RATE_PER_MILLE",
                         help="Overall rate, or S I D rates, in per mille")

    explicit.add_argument("--copies", required=True, type=Path)
    explicit.add_argument("--events", type=Path)
    return parser


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        settings = get_settings()
        parser = build_parser(settings)
        args = parser.parse_args(argv)
        if args.mode == "select":
            from .parameter_selector import select_parameters, show_profile, show_profile_catalog

            if args.list_profiles:
                return show_profile_catalog()
            if args.show_profile is not None:
                return show_profile(args.show_profile)
            return select_parameters(args.observed_depths)
        if args.keep_ordered and args.shuffle is not True:
            parser.error("--keep-ordered requires --shuffle")
        order = {None: None, False: "planned", True: "shuffled"}[args.shuffle]
        if args.keep_ordered:
            order = "both"
        layout = {None: None, False: "chunks", True: "merged"}[args.merge_files]
        common = RunSpec(
            reference=args.input, output=args.output, reference_count=args.reference_count, seed=args.seed,
            workers=args.workers, reads_per_chunk=args.reads_per_chunk,
            output_options=OutputOptions(
                annotations=args.annotations, order=order, layout=layout, ref_counts=args.ref_counts,
            ),
            progress=args.progress, timestamp_suffix=args.timestamp_suffix, settings=settings, resume=args.resume,
        )
        if args.mode == "explicit":
            result = run_simple(common, ExplicitSpec(args.copies, args.events))
        else:
            overrides = {
                name: value for name, value in vars(args).items()
                if name in ("mean", "cv", "dropout", "use_kmer", "beta_min", "beta_max") and value is not None
            }
            if args.error_rate is not None:
                overrides["error_rates"] = tuple(rate / 1000.0 for rate in args.error_rate)
            result = run_normal(common, ProfileSpec(args.profile, args.dist, **overrides))
    except (ValueError, OSError, RuntimeError) as error:
        logging.error("%s", error)
        return 1
    except KeyboardInterrupt:
        logging.warning("Run cancelled")
        return 130
    print(f"{result.reads:,} reads, {result.bases:,} nt, {result.chunks} chunks, "
          f"{result.workers_used} generation workers, {result.total_seconds:.2f} s")
    print(f"Run record: {result.output / 'run.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

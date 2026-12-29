"""Render publication figures from the saved read-alignment statistics and fit."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[4]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.profiles.analysis_report.alignment.plot_functions import EVENTS, SamplePlots, draw_sample
from src.profiles.analysis_report.sequencing_statistics.coverage_fit import SCHEMA_VERSION, count_probabilities, fit_coverage
from src.profiles.analysis_report.sequencing_statistics.kmer import DELETION_CONTEXT_LAYOUT
from src.profiles.analysis_report.sequencing_statistics.original_plot_fit import fit_original_plot


def total_reference_count(saved, tables, sample):
    if "total_ref_count" in saved:
        return int(saved["total_ref_count"].item())
    # Older coverage archives stored the library size in the sample summary.
    summary = tables / f"summary_table_{sample}.txt"
    try:
        with summary.open(encoding="utf-8", newline="") as stream:
            return int(next(csv.DictReader(stream, delimiter="\t"))["NumRefSequences"])
    except (OSError, KeyError, StopIteration, TypeError, ValueError) as error:
        raise ValueError(
            f"Missing total reference count for {sample}. Supply {summary.name} "
            "with the legacy coverage archive or regenerate the statistics."
        ) from error


def build_coverage_plot_fit(covered_fit, full_fit, positive_models, coverage_model=None):
    """Select the overlay from the saved covered fit and retain both diagnostics."""
    reference_count = full_fit["sample_size"]
    positive_size = covered_fit["sample_size"]
    if not 0 <= positive_size <= reference_count:
        raise ValueError("Covered-count and full-library fit sample sizes disagree.")

    covered_models = covered_fit["models"]
    candidate = coverage_model if coverage_model is not None else covered_fit["best_model"]
    if candidate is not None and candidate not in covered_models:
        raise ValueError(f"Unknown coverage model {candidate!r}. Choose from: {', '.join(covered_models)}")
    selected = candidate if candidate is not None and covered_models[candidate]["status"] == "ok" else None
    if coverage_model is not None and selected is None:
        raise ValueError(f"Cannot plot {coverage_model}: {covered_models[coverage_model]['reason']}")

    full_model = full_fit["best_model"]
    full_fitted_zero_probability = None
    if full_model is not None:
        full_fitted_zero_probability = float(count_probabilities(
            full_model, full_fit["models"][full_model]["parameters"], [0], minimum_count=0
        )[0])

    return {
        **full_fit,
        "schema_version": 3,
        "fit_method": "nonnegative_rounded_count_likelihood",
        "histogram_population": "covered_reference_strands",
        "plot_fit_scope": "covered_counts_aic",
        "plot_fit_method": "positive_rounded_count_likelihood",
        "covered_depth_fit": covered_fit,
        "total_ref_count": reference_count,
        "zero_read_count": reference_count - positive_size,
        "fitted_zero_probability": None,
        "full_library_fitted_zero_probability": full_fitted_zero_probability,
        "selection_mode": "explicit" if coverage_model is not None else "covered_strand_aic",
        "selected_model": selected,
        "positive_depth_diagnostics": {
            "fit_method": "archived_visual_fit",
            "sample_size": positive_size,
            "audited_best_model": covered_fit["best_model"],
            "model_order": sorted(positive_models, key=lambda name: (
                name != selected, covered_models[name]["rank"] or float("inf"))),
            "models": positive_models,
        },
    }


def load_sample(tables, sample, coverage_model=None):
    fit_path = tables / f"coverage_fit_{sample}.json"
    try:
        audited = json.loads(fit_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SystemExit(
            f"Missing saved coverage fit {fit_path}. "
            "Generate it with the sequencing statistics workflow before plotting."
        ) from error
    with np.load(tables / f"read_coverage_depth_{sample}.npz", allow_pickle=False) as saved:
        depth = saved["read_depth"]
        reference_count = total_reference_count(saved, tables, sample)
    if reference_count < max(1, depth.size):
        raise ValueError(f"Invalid total reference count for {sample}: {reference_count}")
    positive_size = int(np.count_nonzero(depth > 0))
    if (audited["schema_version"] != SCHEMA_VERSION
            or audited["observation"] != "positive integer read count"
            or audited["sample_size"] != positive_size):
        raise ValueError(f"Coverage fit does not match the plotting input: {fit_path}")

    # Preserve the separate full-library diagnostic and its existing report keys.
    # Legacy depth archives contain only covered references.
    full_depth = np.zeros(reference_count, dtype=depth.dtype)
    full_depth[:depth.size] = depth
    full_fit = fit_coverage(full_depth, minimum_count=0)
    # Q–Q panels retain the separate historical estimators on positive depths.
    fit = build_coverage_plot_fit(audited, full_fit, fit_original_plot(depth), coverage_model)
    with np.load(tables / f"per_position_error_rates_{sample}.npz", allow_pickle=False) as saved:
        position = tuple(saved[f"{kind}_rate"] for kind in EVENTS)
        if "observable_reference_count" not in saved:
            raise ValueError(
                f"Old position statistics for {sample}. Regenerate the tables with "
                "the primary-alignment observable-reference workflow before plotting."
            )
        position_observed = saved["observable_reference_count"] > 0
    with np.load(tables / f"error_bias_{sample}.npz", allow_pickle=False) as saved:
        base = tuple(saved[kind] for kind in EVENTS)
    kmer_path = tables / f"error_bias_kmer_{sample}.npz"
    with np.load(kmer_path, allow_pickle=False) as saved:
        if ("deletion_context_layout" not in saved
                or saved["deletion_context_layout"].item() != DELETION_CONTEXT_LAYOUT):
            raise ValueError(
                f"{kmer_path} uses an old or unknown deletion context. "
                "Recompute the statistics from the BAM and reference FASTA before plotting."
            )
        context = tuple(saved[f"{kind}_counts"] for kind in EVENTS)
    return SamplePlots(depth, fit, position, position_observed, base, context, reference_count)


FIGURE_DPI = 600


def plot_tables(tables, sample, output, coverage_model=None, *, include_qq=True, dpi=FIGURE_DPI):
    data = load_sample(tables, sample, coverage_model)
    output.mkdir(parents=True, exist_ok=True)
    fit_path = output / f"coverage_plot_fit_{sample}.json"
    fit_path.write_text(json.dumps(data.fit, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
    draw_sample(data, sample, output, include_qq=include_qq, dpi=dpi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True, help="Statistics and coverage-fit directory")
    parser.add_argument("--sample", required=True, help="Sample ID used in the statistics filenames")
    parser.add_argument("--output", type=Path, required=True, help="Publication figure directory")
    parser.add_argument("--coverage-model", type=str.lower,
                        help="Coverage overlay model (default: covered-count AIC winner)")
    parser.add_argument("--paper-only", action="store_true",
                        help="Export panels a–d and their combined figure")
    parser.add_argument("--dpi", type=int, default=FIGURE_DPI,
                        help="Raster export resolution (default: %(default)s dpi)")
    options = parser.parse_args()
    if options.dpi < 1:
        parser.error("--dpi must be positive")
    plot_tables(options.tables, options.sample, options.output, options.coverage_model,
                include_qq=not options.paper_only, dpi=options.dpi)


if __name__ == "__main__":
    main()

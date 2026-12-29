"""Export the 22 built-in simulator profiles from completed empirical statistics."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


EMPIRICAL = Path(__file__).resolve().parents[1]
RATES = ("substitution_rate", "insertion_rate", "deletion_rate", "total_error_rate")
ALIASES = {
    "0a_Twist_GCall": "Aging_0a_Twist_GCall",
    "7d_Twist_GCall": "Aging_7d_Twist_GCall",
    "DNA-storage1": "PE-YAB",
    "1-P30": "P30",
    "Twist_GCall_aging": "phix_Twist_GCall_aging",
    "Twist_GCall_PCR": "phix_Twist_GCall_PCR",
}
ADDITIONAL_SAMPLES = {
    "independent_retrieval_A": "independent_retrieval",
    "independent_retrieval_B": "independent_retrieval",
    "independent_retrieval_C": "independent_retrieval",
    "ECS-Pool2_Nanopore": "external_validation",
    "HFS-Pool-11.7K": "external_validation",
}
# PE-YAB references contain a 117-nt design flanked by 33-nt adapters.
POSITION_WINDOWS = {"DNA-storage1": (33, 150)}


def _depth_fields(table, sample):
    with np.load(table / f"read_coverage_depth_{sample}.npz", allow_pickle=False) as raw:
        counts = raw["all_read_depth"]
        total = int(raw["total_ref_count"])
        if counts.shape != (total,) or counts.dtype.kind not in "iu" or np.any(counts < 0):
            raise ValueError(f"{sample}: invalid all-reference read depths")
        covered = counts[counts > 0]
        if covered.size == 0:
            raise ValueError(f"{sample}: no covered references")
        mean = covered.mean()
        cv = covered.std() / mean
        dropout = (total - covered.size) / total
        for key, expected in (("avg_coverage", mean), ("cv", cv), ("dropout_rate", dropout)):
            if not np.isclose(raw[key], expected, rtol=1e-12, atol=0):
                raise ValueError(f"{sample}: {key} differs from the measured read depths")
    return dict(avg_coverage=mean, cv=cv, total_ref_count=total, covered_ref_count=covered.size)


def _position_fields(table, sample):
    with np.load(table / f"per_position_error_rates_{sample}.npz", allow_pickle=False) as raw:
        exposure = raw["observable_reference_count"]
        start, stop = POSITION_WINDOWS.get(sample, (0, exposure.size))
        window = slice(start, stop)
        observed = exposure[window]
        if observed.size != stop - start or not observed.size or np.any(observed <= 0):
            raise ValueError(f"{sample}: the selected position curve contains unobserved coordinates")
        rates = {key: raw[key][window].copy() for key in RATES}
        for key in RATES[:-1]:
            counts = raw[f"{key.removesuffix('_rate')}_count"][window]
            if not np.allclose(rates[key], counts / observed, rtol=1e-12, atol=0):
                raise ValueError(f"{sample}: {key} is not per observable reference nucleotide")
        total_rate = rates[RATES[-1]]
        if not np.allclose(np.add.reduce([rates[key] for key in RATES[:-1]]), total_rate):
            raise ValueError(f"{sample}: position totals differ from S + I + D")
        if np.any((total_rate < 0) | (total_rate > 1)):
            raise ValueError(f"{sample}: position rates exceed the simulator's one-event-per-position domain")
        if start:
            # The gap immediately before the design lies in the adapter boundary.
            rates["insertion_rate"][0] = 0
            total_rate[0] = rates["substitution_rate"][0] + rates["deletion_rate"][0]
        elif rates["insertion_rate"][0] != 0:
            raise ValueError(f"{sample}: found an insertion before the first reference position")
    return rates, exposure.size, start + 1, stop


def export_profiles(statistics_output, output):
    source_summary = statistics_output / "statistics_review/sample_statistics.csv"
    with source_summary.open(newline="", encoding="utf-8-sig") as stream:
        all_rows = list(csv.DictReader(stream))
    rows_by_sample = {row["sample_id"]: row for row in all_rows}
    if len(rows_by_sample) != len(all_rows):
        raise ValueError("Duplicate empirical samples in the statistics summary")
    table_s1 = sorted(
        (row for row in all_rows if row["sample_id"] not in ADDITIONAL_SAMPLES and row["s1_order"].isdigit()),
        key=lambda row: int(row["s1_order"]),
    )
    if [int(row["s1_order"]) for row in table_s1] != list(range(1, 18)):
        raise ValueError("Expected the 17 original Illumina samples at the start of the completed statistics")
    if not ADDITIONAL_SAMPLES.keys() <= rows_by_sample.keys():
        raise ValueError("Missing the independent retrieval or external validation samples")
    selected = [
        *((row, "table_s1") for row in table_s1),
        *((rows_by_sample[sample], role) for sample, role in ADDITIONAL_SAMPLES.items()),
    ]
    manifest = []
    for row, role in selected:
        sample = row["sample_id"]
        if row["statistics_status"] != "available" or row["statistics_contract"] != "observable_reference_v2":
            raise ValueError(f"{sample}: completed observable-reference statistics are required")
        profile = ALIASES.get(sample, f"PCR_{sample}" if sample[0].isdigit() and "c_" in sample else sample)
        table = statistics_output / sample / "tables"
        depth = _depth_fields(table, sample)
        rates, source_positions, first_position, last_position = _position_fields(table, sample)
        np.savez_compressed(output / f"read_coverage_depth_{profile}.npz", **depth)
        np.savez_compressed(output / f"per_position_error_rates_{profile}.npz", **rates)
        for prefix in ("error_bias", "error_bias_kmer"):
            with np.load(table / f"{prefix}_{sample}.npz", allow_pickle=False) as raw:
                np.savez_compressed(
                    output / f"{prefix}_{profile}.npz",
                    substitution=raw["substitution"], insertion=raw["insertion"],
                )
        manifest.append({
            "profile_id": profile,
            "statistics_sample": sample,
            "sample_role": role,
            "statistics_contract": row["statistics_contract"],
            "reference_count": depth["total_ref_count"],
            "covered_reference_count": depth["covered_ref_count"],
            "mean_covered_depth": format(depth["avg_coverage"], ".12g"),
            "covered_depth_cv": format(depth["cv"], ".12g"),
            "source_position_count": source_positions,
            "profile_first_position": first_position,
            "profile_last_position": last_position,
            "profile_position_count": rates["total_error_rate"].size,
        })

    with (output / "manifest.tsv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, manifest[0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statistics-output", type=Path, default=EMPIRICAL / "output")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("choose a new output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".profile-export-", dir=output.parent) as temporary:
        staging = Path(temporary) / "profiles"
        staging.mkdir()
        export_profiles(args.statistics_output, staging)
        staging.rename(output)


if __name__ == "__main__":
    main()

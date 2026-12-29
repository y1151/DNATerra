"""Serialize empirical sequencing statistics for the simulator and reports."""

import csv
import logging
import os
from typing import Dict

import numpy as np

from src.model.read_depth_distribution import DepthDistribution

from .alignment_events import BASES
from .coverage_fit import write_coverage_fit
from .kmer import DELETION_CONTEXT_LAYOUT

logger = logging.getLogger(__name__)

STATISTICS_CONTRACT = "observable_reference_v2"
_EVENTS = ("substitution", "insertion", "deletion")
_POSITION_COUNTS = (
    "paired_reference_count", "observable_reference_count", "insertion_opportunity_count",
    *(f"{event}_count" for event in _EVENTS),
)
_POSITION_RATES = ("total_error_rate", *(f"{event}_rate" for event in _EVENTS))
_OPPORTUNITY_FIELDS = ("count", "event_opportunity_count", "rate_per_opportunity")


def _table_value(value):
    return "NA" if not np.isfinite(value) else value


def _opportunity_values(count, opportunities):
    return (int(count), int(opportunities), count / opportunities if opportunities else "NA")


_DEPTH_PARAMETER_LABELS = {
    "lognormal": {"mean": "mu"},
    "gamma": {"shape": "k", "scale": "theta"},
    "normal": {"loc": "mu", "scale": "sigma"},
    "weibull": {"a": "k", "scale": "lambda"},
    "poisson": {"lam": "lambda"},
    "uniform": {"low": "a", "high": "b"},
    "beta": {"a": "alpha", "b": "beta"},
}


def _depth_parameters_for_tsv(model: DepthDistribution) -> dict[str, float]:
    """Translate the shared model parameters to the report's naming convention."""
    if model.name == "exponential":
        return {"lambda": 1 / model.params["scale"]}
    if model.name == "nbinom":
        return {"r": model.params["n"], "mu": model.mean}
    labels = _DEPTH_PARAMETER_LABELS[model.name]
    return {labels.get(key, key): value for key, value in model.params.items()}


def save_outputs(results: Dict, output_dir: str, sample_name: str, bam_path: str = None, ref_path: str = None):
    """Save all output files: npz, tsv"""
    if not output_dir:
        output_dir = '.'

    os.makedirs(output_dir, exist_ok=True)

    # ========== 1. Read Depth Distribution ==========
    rd = results['read_depth']
    write_coverage_fit(rd['coverage_fit'], f"{output_dir}/coverage_fit_{sample_name}.json")

    # NPZ
    npz_path = f"{output_dir}/read_coverage_depth_{sample_name}.npz"
    np.savez_compressed(npz_path,
                        reference=np.array(rd['ref_names'], dtype=str),
                        read_depth=np.asarray(rd['read_counts'], dtype=np.int64),
                        all_reference=np.asarray(rd['all_ref_names'], dtype=str),
                        all_read_depth=np.asarray(rd['all_read_counts'], dtype=np.int64),
                        total_ref_count=rd['total_ref_count'] or 0,
                        avg_coverage=rd['avg_coverage'],
                        cv=rd['cv'],
                        dropout_rate=rd['dropout_rate'])

    # TSV - distribution parameters for all distributions
    tsv_dist_path = f"{output_dir}/read_coverage_depth_distribution_{sample_name}.tsv"
    with open(tsv_dist_path, "w", encoding="utf-8") as f:
        f.write("distribution\tparameter\tvalue\n")
        f.write(f"stats\tavg_coverage\t{rd['avg_coverage']:.6f}\n")
        f.write(f"stats\tcv\t{rd['cv']:.6f}\n")
        f.write(f"stats\tdropout_rate\t{rd['dropout_rate']:.6f}\n")
        f.write(f"stats\tmin_coverage\t{rd['min_coverage']:.6f}\n")
        f.write(f"stats\tmax_coverage\t{rd['max_coverage']:.6f}\n")
        for model in rd['moment_models'].values():
            f.write(f"{model.name}\tmean\t{model.mean:.6f}\n")
            f.write(f"{model.name}\tcv\t{model.cv:.6f}\n")
            for parameter, value in _depth_parameters_for_tsv(model).items():
                f.write(f"{model.name}\t{parameter}\t{value:.6f}\n")

    # TSV - count
    tsv_count_path = f"{output_dir}/read_coverage_depth_count_{sample_name}.tsv"
    with open(tsv_count_path, "w", encoding="utf-8") as f:
        f.write("reference\tread_depth\n")
        for r, c in zip(rd['all_ref_names'], rd['all_read_counts']):
            f.write(f"{r}\t{int(c)}\n")

    # ========== 2. Position Error Rates ==========
    pe = results['position_error']

    npz_path = f"{output_dir}/per_position_error_rates_{sample_name}.npz"
    np.savez_compressed(
        npz_path,
        coverage=pe["coverage"],
        **{field: np.asarray(pe[field], dtype=np.int64) for field in _POSITION_COUNTS},
        **{field: pe[field] for field in _POSITION_RATES},
    )

    tsv_path = f"{output_dir}/per_position_error_rates_{sample_name}.tsv"
    with open(tsv_path, "w", encoding="utf-8", newline="") as stream:
        stream.write("# One-based reference positions. IDS rates use observable reference counts.\n")
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(("position", *_POSITION_COUNTS, *_POSITION_RATES))
        for index in range(len(pe["coverage"])):
            writer.writerow((
                index + 1,
                *(int(pe[field][index]) for field in _POSITION_COUNTS),
                *(_table_value(pe[field][index]) for field in _POSITION_RATES),
            ))

    # ========== 3. Single-base Error Matrix ==========
    em = results.get('error_bias')
    if em is None:
        return

    # NPZ
    npz_path = f"{output_dir}/error_bias_{sample_name}.npz"
    np.savez_compressed(
        npz_path,
        **{event: em[event] for event in _EVENTS},
        **{f"{event}_opportunities": em[f"{event}_opportunities"] for event in _EVENTS},
    )
    _save_base_opportunities(em, f"{output_dir}/base_error_opportunities_{sample_name}.tsv")

    # TSV
    tsv_path = f"{output_dir}/error_bias_{sample_name}.tsv"
    with open(tsv_path, "w", encoding="utf-8") as f:
        f.write("## Substitution\n")
        f.write("\t" + "\t".join(BASES) + "\n")
        for ri, ref_base in enumerate(BASES):
            row = "\t".join(str(em['substitution'][ri, ci]) for ci in range(4))
            f.write(f"{ref_base}\t{row}\n")
        f.write("\n## Insertion\n")
        f.write("\tCount\n")
        for i, base in enumerate(BASES):
            f.write(f"{base}\t{int(em['insertion'][i])}\n")
        f.write("\n## Deletion\n")
        f.write("\tCount\n")
        for i, base in enumerate(BASES):
            f.write(f"{base}\t{int(em['deletion'][i])}\n")

    if 'error_bias_kmer' in results:
        save_kmer_outputs(results['error_bias_kmer'], output_dir, sample_name)


def save_kmer_outputs(km: Dict, output_dir: str, sample_name: str):
    """Save the context spectra and their tabular projections."""
    npz_kmer_path = f"{output_dir}/error_bias_kmer_{sample_name}.npz"
    np.savez_compressed(npz_kmer_path,
                        substitution=km['substitution_probs'],
                        insertion=km['insertion_probs'],
                        deletion=km['deletion_probs'],
                        substitution_counts=km['substitution_counts'],
                        insertion_counts=km['insertion_counts'],
                        deletion_counts=km['deletion_counts'],
                        deletion_context_layout=DELETION_CONTEXT_LAYOUT,
                        **{f"{event}_opportunities": km[f"{event}_opportunities"]
                           for event in _EVENTS})
    _save_context_opportunities(km, f"{output_dir}/context_error_opportunities_{sample_name}.tsv")

    # TSV - human readable (4x1 format for ins/del)
    tsv_kmer_path = f"{output_dir}/error_bias_kmer_{sample_name}.tsv"
    _save_kmer_tsv(km, tsv_kmer_path)

    # TSV - each event's 4x4 matrix summed over contexts.
    tsv_summary_path = f"{output_dir}/error_bias_kmer_summary_{sample_name}.tsv"
    _save_kmer_summary_tsv(km, tsv_summary_path)


def _save_base_opportunities(em: Dict, output_path: str):
    with open(output_path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(("event", "reference_base", "event_base", *_OPPORTUNITY_FIELDS))
        for event in _EVENTS:
            opportunities = em[f"{event}_opportunities"]
            for index, count in np.ndenumerate(em[event]):
                if event == "insertion":
                    reference = "NA"
                    denominator = opportunities
                else:
                    reference = BASES[index[0]]
                    denominator = opportunities[index[0]]
                writer.writerow((
                    event, reference, BASES[index[-1]], *_opportunity_values(count, denominator)
                ))


def _save_context_opportunities(km: Dict, output_path: str):
    with open(output_path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow((
            "event", "upstream_reference_triplet", "event_label", *_OPPORTUNITY_FIELDS,
            "conditional_probability",
        ))
        for event in _EVENTS:
            opportunities = km[f"{event}_opportunities"]
            for (context, row, col), count in np.ndenumerate(km[f"{event}_counts"]):
                triplet = BASES[context // 16] + BASES[context // 4 % 4] + BASES[context % 4]
                head, tail = BASES[row], BASES[col]
                before, after = {
                    "substitution": (head, tail),
                    "insertion": (head, head + tail),
                    "deletion": (head + tail, tail),
                }[event]
                denominator = (
                    opportunities[context, row, col]
                    if event == "deletion" else opportunities[context, row]
                )
                writer.writerow((
                    event, triplet, before + "→" + after,
                    *_opportunity_values(count, denominator),
                    _table_value(km[f"{event}_probs"][context, row, col]),
                ))


def _save_kmer_tsv(km: Dict, output_path: str):
    """Save k-mer error matrix to TSV file (4x1 format for ins/del)"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# K-mer Error Bias (5-mer context)\n\n")

        # Substitution matrix (4x4) for each 3bp
        for kmer_idx in range(64):
            c0 = kmer_idx // 16
            c1 = (kmer_idx // 4) % 4
            c2 = kmer_idx % 4
            kmer3 = BASES[c0] + BASES[c1] + BASES[c2]

            f.write(f"## 3bp: {kmer3}\n")

            # Substitution (4x4)
            sub_data = km['substitution_counts'][kmer_idx]  # (4, 4)
            f.write("### Substitution\n")
            f.write("\t" + "\t".join(BASES) + "\n")
            for i, base in enumerate(BASES):
                row = "\t".join([f"{int(sub_data[i, j])}" for j in range(4)])
                f.write(f"{base}\t{row}\n")

            # Insertion (4x1) - sum over ins_idx
            ins_data = km['insertion_counts'][kmer_idx].sum(axis=1)  # (4,)
            f.write("### Insertion\n")
            f.write("\tCount\n")
            for i, base in enumerate(BASES):
                f.write(f"{base}\t{int(ins_data[i])}\n")

            # Deletion (4x1): sum over the following reference base.
            del_data = km['deletion_counts'][kmer_idx].sum(axis=1)
            f.write("### Deletion\n")
            f.write("Deleted base\tCount\n")
            for i, base in enumerate(BASES):
                f.write(f"{base}\t{int(del_data[i])}\n")

            f.write("\n")


def _save_kmer_summary_tsv(km: Dict, output_path: str):
    """Sum the count matrix for each event over all upstream triplets."""
    sections = (
        ("Substitution", "substitution_counts", "Reference base / Read base"),
        ("Insertion", "insertion_counts", "Preceding reference base / Inserted base"),
        ("Deletion", "deletion_counts", "Deleted base / Following reference base"),
    )
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# K-mer Error Bias Summary (summed over all 3-base prefixes)\n")
        for title, key, axes in sections:
            counts = km[key].sum(axis=0)
            f.write(f"\n## {title} Summary\n")
            f.write(axes + "\t" + "\t".join(BASES) + "\n")
            for base, row in zip(BASES, counts):
                f.write(base + "\t" + "\t".join(str(int(count)) for count in row) + "\n")


def save_summary_table(results: Dict, output_dir: str, sample_name: str,
                       synthesis_method: str = "", sequencing_platform: str = "", *, input_kind: str = "bam"):
    """
    Save a summary statistics table in plain text format.
    Includes AIC-based best distribution selection.
    """
    if not output_dir:
        output_dir = '.'
    os.makedirs(output_dir, exist_ok=True)

    rd = results['read_depth']
    sm = results['summary']

    total_ref = rd["total_ref_count"] or 0
    analysed_primary_reads = sm["analysed_primary_reads"]
    observable_nt = sm["observable_reference_count"]
    sub_count, ins_count, del_count = (int(sm[key]) for key in ("sub_total", "ins_total", "del_total"))
    total_errors = sub_count + ins_count + del_count
    summary = {
        "SampleID": sample_name,
        "SynthesisMethod": synthesis_method,
        "SequencingPlatform": sequencing_platform,
        "NumRefSequences": total_ref,
        "NumSeqReads": analysed_primary_reads,
        "RefSeqLength(bp)": sm["seq_length"] if sm["seq_length"] is not None else "NA",
        "DropoutRate": f"{rd['dropout_rate']:.12g}" if total_ref else "NA",
        "AvgReadDepth": f"{rd['avg_coverage']:.12g}",
        "CV": f"{rd['cv']:.12g}",
        "ReadDepthRange": f"[{int(rd['min_coverage'])}, {int(rd['max_coverage'])}]",
        "BestDistribution": rd["coverage_fit"]["best_model"] or "NA",
        "StatisticsContract": STATISTICS_CONTRACT,
        **({
            "AnnotationRecordCount": sm["total_reads"],
        } if input_kind == "tsv" else {
            "BamRecordCount": sm["total_reads"],
            "MappedBamRecordCount": sm["mapped_reads"],
            "PrimaryMappedBamRecordCount": sm["primary_mapped_reads"],
            "AnalysedPrimaryBamRecordCount": analysed_primary_reads,
        }),
        "PairedReferenceNt": sm["paired_reference_count"],
        "ObservableReferenceNt": observable_nt,
        "TotalErrorCount": total_errors,
        "SubstitutionCount": sub_count,
        "InsertionCount": ins_count,
        "DeletionCount": del_count,
        **{
            f"{name}Rate(10^-3 nt^-1)": f"{1000 * count / observable_nt:.12g}" if observable_nt else "NA"
            for name, count in (("Sub", sub_count), ("Ins", ins_count), ("Del", del_count), ("Total", total_errors))
        },
    }

    output_path = f"{output_dir}/summary_table_{sample_name}.txt"
    with open(output_path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary, delimiter="\t")
        writer.writeheader()
        writer.writerow(summary)

    logger.info("Summary table saved to %s", output_path)

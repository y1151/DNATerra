"""Run one analysis and prepare the tables and panels used by the report."""

import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from src.io.settings import get_settings

from .alignment.plot_functions import EVENTS, SamplePlots, draw_panels
from .sequencing_statistics.outputs import save_outputs, save_summary_table


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
SAMPLE = "sample"
REQUIRED = {
    "alignment": ("reference", "read1"),
    "bam": ("bam",),
    "tsv": ("ref_count", "read_ids", "cigar_md"),
}
FIGURE_NAMES = {
    "read_coverage_depth_count": "Read depth on covered strands",
    "per_position error rate": "Position-dependent error rates",
    "error_bias": "Single-base error bias",
    "error_bias_kmer": "Context-dependent error bias",
}


@dataclass(frozen=True)
class ReportInput:
    mode: str
    files: dict[str, Path]

    @classmethod
    def from_json(cls, data):
        if not isinstance(data, dict):
            raise ValueError("Expected an object with the input mode and file paths.")
        mode = data.get("mode")
        if not isinstance(mode, str) or mode not in REQUIRED:
            raise ValueError("Choose one input mode.")
        required = REQUIRED[mode]
        optional = ("read2",) if mode == "alignment" else ()
        unexpected = data.keys() - {"mode", *required, *optional}
        if unexpected:
            raise ValueError(f"Fields do not belong to this mode: {', '.join(sorted(unexpected))}")
        files = {}
        for name in (*required, *optional):
            path = data.get(name)
            if name in optional and path in (None, ""):
                continue
            if not isinstance(path, str) or not path.strip():
                raise ValueError(f"Enter a file path for {name}.")
            original = Path(path.strip()).expanduser()
            suffix = ".bam" if mode == "bam" else ".tsv" if mode == "tsv" else None
            if suffix and original.suffix.lower() != suffix:
                raise ValueError(f"{name} must be a {suffix} file.")
            try:
                resolved = original.resolve(strict=True)
            except (OSError, RuntimeError) as error:
                raise ValueError(f"File unavailable for {name}: {original}") from error
            if not resolved.is_file() or not os.access(resolved, os.R_OK):
                raise ValueError(f"File unavailable for {name}: {original}")
            files[name] = resolved
        if len(set(files.values())) != len(files):
            raise ValueError("Choose a different file for each input field.")
        return cls(mode, files)


def _align(files: dict[str, Path], root: Path, threads: int) -> None:
    reads = [files["read1"]]
    if "read2" in files:
        reads.append(files["read2"])
    layout = "single" if len(reads) == 1 else "paired_merge"
    command = [
        sys.executable, "-B", str(HERE / "alignment/run.py"), "--ref", str(files["reference"]),
        "--reads", *map(str, reads), "--layout", layout, "--sample-id", SAMPLE,
        "--threads", str(threads), "--output-root", str(root), "--skip-figures",
    ]
    log = root / "analysis.log"
    with log.open("w", encoding="utf-8") as out:
        result = subprocess.run(command, cwd=PROJECT, stdout=out, stderr=subprocess.STDOUT)
    if result.returncode:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 4096))
            message = stream.read().decode("utf-8", errors="replace").strip()
        raise ValueError(f"Alignment pipeline failed. {message[-750:]}\nLog: {log}")


def _load_panels(tables: Path, *, has_errors: bool, has_base: bool, has_context: bool) -> SamplePlots:
    with np.load(tables / f"read_coverage_depth_{SAMPLE}.npz", allow_pickle=False) as saved:
        depth = saved["read_depth"]
        total = int(saved["total_ref_count"])
    covered = json.loads((tables / f"coverage_fit_{SAMPLE}.json").read_text(encoding="utf-8"))
    fit = {"selected_model": covered["best_model"], "covered_depth_fit": covered}
    position = observed = base = context = None
    if has_errors:
        with np.load(tables / f"per_position_error_rates_{SAMPLE}.npz", allow_pickle=False) as saved:
            position = tuple(saved[f"{kind}_rate"] for kind in EVENTS)
            observed = saved["observable_reference_count"] > 0
    if has_base:
        with np.load(tables / f"error_bias_{SAMPLE}.npz", allow_pickle=False) as saved:
            base = tuple(saved[kind] for kind in EVENTS)
    if has_context:
        with np.load(tables / f"error_bias_kmer_{SAMPLE}.npz", allow_pickle=False) as saved:
            context = tuple(saved[f"{kind}_counts"] for kind in EVENTS)
    return SamplePlots(depth, fit, position, observed, base, context, total)


def _display_summary(table: Path, mode: str) -> list[dict]:
    with table.open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream, delimiter="\t"))
    fields = [
        ("Reference strands", "NumRefSequences"),
        ("Simulated reads" if mode == "tsv" else "Analyzed primary reads", "NumSeqReads"),
        ("Maximum reference length (nt)", "RefSeqLength(bp)"),
        ("Strand dropout (%)", "DropoutRate"),
        ("Mean read depth on covered strands", "AvgReadDepth"),
        ("Coverage CV", "CV"),
        ("Recommended depth distribution (AIC)", "BestDistribution"),
        ("Observable reference nucleotides", "ObservableReferenceNt"),
        ("Substitution rate (per 1,000 nt)", "SubRate(10^-3 nt^-1)"),
        ("Insertion rate (per 1,000 nt)", "InsRate(10^-3 nt^-1)"),
        ("Deletion rate (per 1,000 nt)", "DelRate(10^-3 nt^-1)"),
    ]
    if row["DropoutRate"] != "NA":
        row["DropoutRate"] = f"{100.0 * float(row['DropoutRate']):.4g}"
    if not int(row["NumSeqReads"]):
        row["AvgReadDepth"] = row["CV"] = "NA"
    return [{"label": label, "value": row[key]} for label, key in fields]


def _artifact(root: Path, path: Path, label: str) -> dict:
    return {"label": label, "path": path.relative_to(root).as_posix()}


def build_report(request: ReportInput, root: Path, threads: int, update_stage) -> dict:
    tables = root / SAMPLE / "tables"
    notes = []
    has_errors = has_base = has_context = True
    if request.mode == "alignment":
        update_stage("Aligning reads and calculating statistics")
        _align(request.files, root, threads)
        metadata = json.loads((root / SAMPLE / "run.json").read_text(encoding="utf-8"))
        if metadata.get("warning"):
            notes.append(metadata["warning"])
    else:
        update_stage("Calculating noise statistics")
        settings = get_settings()
        if request.mode == "bam":
            from .bam_input import analyze_bam_only
            results, notes, evidence = analyze_bam_only(request.files["bam"], depth_settings=settings)
            has_errors = evidence
        else:
            from .tsv_input import analyze_tsv
            files = request.files
            results, notes = analyze_tsv(files["ref_count"], files["read_ids"], files["cigar_md"],
                                         depth_settings=settings)
            has_errors = bool(results["summary"]["observable_reference_count"])
        has_base = has_errors and "error_bias" in results
        has_context = has_errors and "error_bias_kmer" in results
        if not has_base:
            results.pop("error_bias", None)
        if not has_context:
            results.pop("error_bias_kmer", None)
        save_outputs(results, str(tables), SAMPLE)
        save_summary_table(results, str(tables), SAMPLE, input_kind=request.mode)

    update_stage("Rendering figures")
    figures_dir = root / "figures"
    figures_dir.mkdir()
    plot_data = _load_panels(tables, has_errors=has_errors, has_base=has_base, has_context=has_context)
    figures = [_artifact(root, path, FIGURE_NAMES[path.stem.removesuffix(f"_{SAMPLE}")])
               for path in draw_panels(plot_data, SAMPLE, figures_dir)]
    table = tables / f"summary_table_{SAMPLE}.txt"
    artifacts = {
        table: "Sample summary (TSV)",
        tables / f"read_coverage_depth_count_{SAMPLE}.tsv": "Per-reference read counts (TSV)",
        tables / f"coverage_fit_{SAMPLE}.json": "Depth fit and AIC (JSON)",
    }
    if has_errors:
        artifacts[tables / f"per_position_error_rates_{SAMPLE}.tsv"] = "Position counts and rates (TSV)"
    if has_base:
        artifacts[tables / f"base_error_opportunities_{SAMPLE}.tsv"] = "Single-base counts and opportunities (TSV)"
    if has_context:
        artifacts[tables / f"context_error_opportunities_{SAMPLE}.tsv"] = "Context counts and opportunities (TSV)"
    return {
        "summary": _display_summary(table, request.mode),
        "notes": notes,
        "figures": figures,
        "downloads": [_artifact(root, path, label) for path, label in artifacts.items()
                      if path.is_file()],
    }

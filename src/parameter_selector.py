"""Select profile-mode parameters at a terminal."""

from itertools import zip_longest
from math import isfinite
from pathlib import Path
import shlex
from shutil import get_terminal_size
import subprocess
import sys
from textwrap import fill

from .io.profiles import RawProfile, available_profiles, read_profile, read_profile_sources
from .io.settings import get_settings
from .model.depth_recommendation import recommend_depth


def _choose(prompt, count, *, browse=None):
    while True:
        value = input(prompt).strip()
        if browse is not None and value.lower() == "p":
            browse()
            continue
        try:
            number = int(value)
        except ValueError:
            number = 0
        if 1 <= number <= count:
            return number - 1
        print(f"Enter a number from 1 to {count}.")


def _read_number(prompt, convert, minimum, *, optional=True):
    while True:
        value = input(prompt).strip()
        if not value and optional:
            return None
        try:
            number = convert(value)
            if number >= minimum and (convert is int or isfinite(number)):
                return number
        except ValueError:
            pass
        kind = "whole number" if convert is int else "number"
        hint = ", or press Enter" if optional else ""
        print(f"Enter a {kind} of at least {minimum}{hint}.")


def _path(prompt):
    while True:
        value = input(prompt)
        if value.strip():
            return value
        print("Enter a path.")


def _print_field(label: str, value: str, width: int) -> None:
    indent = f"    {label:<12}"
    print(fill(value, width=width, initial_indent=indent, subsequent_indent=" " * len(indent),
               break_long_words=False, break_on_hyphens=False))


def _print_profile_summary(profile: RawProfile, *, width: int,
                           heading: str = "Built-in profile ", compact: bool = False) -> None:
    zero = profile.total_references - profile.covered_references
    dropout = zero / profile.total_references
    substitution, insertion, deletion = (float(rates.mean()) * 1000 for rates in profile.position_rates)
    mean_format, cv_format, dropout_format, rate_format = (
        (".2f", ".4f", ".4%", ".3f") if compact else (".8g", ".8g", ".6%", ".6f")
    )
    coverage = (f"Mean {profile.empirical_mean:{mean_format}}× | CV {profile.empirical_cv:{cv_format}}"
                f" | Dropout {dropout:{dropout_format}}")
    if not compact:
        coverage += f" ({zero:,} of {profile.total_references:,})"
    print(f"\n{heading}{profile.profile_id}")
    _print_field("Coverage", coverage, width)
    _print_field("Errors ‰",
                 f"S {substitution:{rate_format}} | I {insertion:{rate_format}} | D {deletion:{rate_format}}"
                 f" | Total {substitution + insertion + deletion:{rate_format}}", width)


def _print_catalog_entry(profile: RawProfile, sources: dict, *, width: int,
                         number: int | None = None) -> None:
    source = sources["profiles"].get(profile.profile_id)
    heading = f"{number:2d}. " if number is not None else "Built-in profile "
    _print_profile_summary(profile, width=width, heading=heading, compact=number is not None)
    profile_length = len(profile.measured_total_rates)
    reference = f"{profile.total_references:,} sequences"
    if source is None:
        _print_field("Reference", f"{reference} | {profile_length:,} profile positions", width)
        _print_field("Source", "No bundled metadata for this profile.", width)
        return

    reference_nt = source["reference_nt"]
    if design := source.get("design_nt"):
        reference += f" | {design:,} nt design → {reference_nt:,} nt analyzed"
    else:
        reference += f" | up to {reference_nt:,} nt analyzed"
    if reference_nt != profile_length:
        reference += f" | {profile_length:,} profile positions"
    _print_field("Reference", reference, width)

    counts = [f"{entry['count']:,} {entry['label']}" for entry in source["read_counts"]]
    counts.append(f"{source['depth_reads']:,} reads used for coverage")
    for index, count in enumerate(counts):
        _print_field("Reads" if index == 0 else "", count, width)
    _print_field("Methods", f"{source['synthesis']} | {source['sequencing']}", width)

    study = sources["studies"][source["study"]]
    if "paper" in study:
        _print_field("Paper", study["paper"], width)
        _print_field("DOI", study["paper_url"], width)
    else:
        _print_field("Study", study["registered_title"], width)
        _print_field("Registry", study["registered_url"], width)
    if source["sample"] != profile.profile_id:
        _print_field("Sample", source["sample"], width)
    dataset_url = source.get("dataset_url", study["dataset_url"])
    if dataset_url != study.get("paper_url"):
        _print_field("Dataset", dataset_url, width)


def show_profile(profile_id: str) -> int:
    """Print the embedded empirical values and provenance for one profile."""
    _print_catalog_entry(read_profile(profile_id, use_kmer=False), read_profile_sources(),
                         width=get_terminal_size().columns)
    return 0


def show_profile_catalog(profiles: list[str] | None = None, *, interactive: bool = False) -> int:
    """Show every profile in menu order, optionally pausing between pages."""
    if profiles is None:
        profiles = available_profiles()
    if not profiles:
        raise ValueError("No bundled profiles are available.")
    sources = read_profile_sources()
    width = get_terminal_size().columns
    print("\nDNATerra noise profile catalog")
    for number, profile_id in enumerate(profiles, 1):
        _print_catalog_entry(read_profile(profile_id, use_kmer=False), sources, width=width, number=number)
        if interactive and (number % 4 == 0 or number == len(profiles)):
            if number == len(profiles):
                input("\nPress Enter to return to profile selection. ")
            elif input(f"\n[{number}/{len(profiles)}] Enter for more, Q to return. ").strip().lower() == "q":
                break
    return 0


def _print_preview(report):
    candidates = report["candidates"]
    observed = report["observed"]
    size = report["sampling_n"]
    threshold = report["threshold"]
    print(f"\nPreview uses {size:,} positive depths per distribution with seed {report['seed']}.")
    if observed is not None:
        print(f"The observation has {observed['n']:,} positive depths, "
              f"P99.9 {observed['p999']:,}, {observed['tail_count']:,} at depth >= {threshold}")
        print("Candidates are ordered by sampled KS, then the P99.9 gap.")

    columns = [
        ("Distribution", lambda row: row["distribution"]),
        ("Mean", lambda row: f"{row['mean']:.6g}"),
        ("CV", lambda row: f"{row['cv']:.6g}"),
        ("P99.9", lambda row: f"{row['p999']:,}"),
    ]
    if observed is not None:
        columns.append(("KS", lambda row: f"{row['ks']:.5g}"))
    if threshold is not None:
        columns.append((f"Sample >= {threshold}", lambda row: f"{row['sampled_tail_count']:,}"))
    if observed is not None and observed["n"] != size:
        columns.append(("At observed N (est.)", lambda row: f"{row['tail_count_at_observed_n']:,.2f}"))

    if candidates:
        rows = [[title for title, _ in columns]] + [
            [format_value(row) for _, format_value in columns] for row in candidates
        ]
        widths = [max(map(len, values)) for values in zip(*rows)]
        for index, row in enumerate(rows):
            prefix = " #." if index == 0 else f"{index:2d}."
            print(prefix, "  ".join(value.rjust(width) for value, width in zip(row, widths)))

    for entry in report["unavailable"]:
        print(f"{entry['distribution']} is unavailable ({entry['reason']}).")


def select_parameters(observed_depths: Path | None = None) -> int:
    """Preview candidates, print the command, and run it on request."""
    profiles = available_profiles()
    if not profiles:
        raise ValueError("No bundled profiles are available.")

    def print_menu():
        print("\nDNATerra profiles")
        entries = [f"{index:2d}. {profile}" for index, profile in enumerate(profiles, 1)]
        longest = max(map(len, entries))
        column_width = longest + 4
        if len(entries) > 1 and column_width + longest <= get_terminal_size().columns:
            split = (len(entries) + 1) // 2
            for left, right in zip_longest(entries[:split], entries[split:], fillvalue=""):
                print(f"{left:<{column_width}}{right}".rstrip())
        else:
            print("\n".join(entries))
        print(" P. Browse all noise profiles")

    def browse():
        show_profile_catalog(profiles, interactive=True)
        print_menu()

    try:
        print_menu()
        profile = profiles[_choose("Profile number or P to browse: ", len(profiles), browse=browse)]
        raw_profile = read_profile(profile, use_kmer=False)
        width = get_terminal_size().columns
        _print_profile_summary(raw_profile, width=width)
        _print_field("Profile", f"{len(raw_profile.measured_total_rates):,} positions", width)
        print()

        settings = get_settings()
        default_mean = settings.profile_mean if settings.profile_mean is not None else raw_profile.empirical_mean
        mean = _read_number(f"Positive mean [{default_mean:.8g}]: ", float, 1)
        chosen_mean = default_mean if mean is None else mean
        default_cv = settings.profile_cv
        if default_cv is None:
            default_cv = 0.0 if chosen_mean == 1 else raw_profile.empirical_cv
        cv = _read_number(f"Positive CV for distributions with a free CV [{default_cv:.8g}]: ", float, 0)
        default = "observed P99.9 + 1" if observed_depths is not None else "skip"
        threshold = _read_number(f"High-depth threshold [{default}]: ", int, 1)
        report = recommend_depth(profile, threshold=threshold, mean=mean, cv=cv, observed_depths=observed_depths)
        _print_preview(report)
        candidates = report["candidates"]
        if not candidates:
            raise ValueError("None of the distributions fit the requested parameters.")

        distribution = candidates[_choose("Distribution number: ", len(candidates))]["distribution"]
        reference = _path("Reference FASTA path: ")
        reference_count = _read_number("Reference sequence count: ", int, 1, optional=False)
        output = _path("Output directory: ")
        command = [
            "python", "-m", "src.cli", "profile", "--profile", profile, "--dist", distribution,
            f"--input={reference}", f"--reference-count={reference_count}", f"--output={output}",
        ]
        if mean is not None:
            command.append(f"--mean={mean}")
        if cv is not None:
            command.append(f"--cv={cv}")
        print("\n" + shlex.join(command), flush=True)
        if input("Run the simulation now? [y/N]: ").strip().lower() in {"y", "yes"}:
            return subprocess.run([sys.executable, *command[1:]], check=False).returncode
    except EOFError:
        print("\nSelection cancelled.")
    return 0

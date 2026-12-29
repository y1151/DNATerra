# DNATerra

DNATerra simulates sequencing reads for DNA storage research. It processes
reference libraries in chunks and can record the source and edit history of
each read. The distribution includes a small example, tests and 22 empirical
profiles. See [sources and licensing](THIRD_PARTY_NOTICES.md) for attribution.

This version uses the modular **src/** layout. Start from the repository root.
The [code map](REPRODUCIBILITY.md) connects the implementation to the paper
and distinguishes the software from the separate research archive.

## Installation

Use Python 3.10 or later. From the project root, install the simulator dependencies
and check the command-line entry points.

~~~sh
python -m pip install -r src/requirements.txt
~~~

Then run the simulator from the same project directory.

~~~sh
python -m src.cli --help
python -m src.cli profile --help
python -m src.cli explicit --help
~~~

Built-in profiles are loaded from [`src/profiles/`](src/profiles/README.md). Both modes take
an equal-length A/T/C/G FASTA, its total sequence count (`--reference-count`),
and a new output directory. The count must be a positive integer and include
every reference record in the FASTA. Profile runs also require `--dist`.
A completed run publishes `run.json` and its verified `artifacts/` directory together.

DNATerra uses the supplied count to plan the simulation. Reference format,
sequence length, and base checks sample the first four complete
records, or every record in a smaller file. Each worker opens the original FASTA
and reads its assigned references in file order. The scheduler sends chunk numbers
and workers load the corresponding entries from the shared read plan.
Profile planning uses the same tile writer in the standalone CLI and on Slurm.
For `--workers N`, the CLI reserves one CPU for coordination when possible
and uses up to `max(1, N - 1)` planning workers, bounded by the number of tiles.
One planning worker still uses vectorized tile construction. The same
worker limit applies to generation and to each enabled shuffle or merge stage.
Merging uses the lower of this limit and `[merge] max_workers` (8 by default).

~~~sh
python -m src.cli profile -i reference.fasta --reference-count 35556 -o run-profile \
  --profile Aging_0a_Twist_GCall --dist gamma --workers 4 --annotations edits
python -m src.cli explicit -i reference.fasta --reference-count 35556 -o run-explicit \
  --copies copies.tsv --events events.tsv --merge-files --annotations edits
~~~

Use the actual count for your FASTA. Python callers pass `reference_count`
when constructing a `RunSpec`.

The explicit copy table header is `reference_record_id<TAB>copy_count`. FASTA
reference record IDs are one-based. The optional event table header is
`read_id<TAB>position<TAB>type<TAB>base`. Sort events by one-based numeric read ID.
Positions are zero-based on the original reference. An insertion at position
`g` is before base `g`. Use `S`, `I` or `D` for the type and `.` for a deletion base.
Terminal insertions, overlapping events and deletion of every reference base
are input errors. To convert legacy explicit tables, add the TSV headers,
subtract one from each event position, use `.` for deletions, and sort
events by numeric read ID.

### Standalone simulator

Copy the entire `src/` directory into a runtime directory and keep its name
as `src`. Install NumPy and SciPy with `python -m pip install -r src/requirements.txt`
from the runtime directory. The configuration and bundled profiles load from
the copied `src/` tree.

Run `python -m src.cli` from the runtime directory. Reference and output paths
in this example are relative to that directory.

~~~sh
python -m src.cli profile \
  -i reference.fasta --reference-count 35556 -o run-profile --profile Aging_0a_Twist_GCall --dist gamma
~~~

### Configuration

Edit [src/config.ini](src/config.ini). Its English comments describe the
simulation defaults, profile overrides, output layout, shuffle window, and engine
tuning. DNATerra loads the file from its source directory regardless of the shell's
working directory. The entry point captures the settings for the run and
passes the required values to each stage. Changes apply to the next invocation.
CLI options such as `--workers` and `--shuffle` override the defaults for that run. Boolean options
also accept an explicit negative form, such as `--no-timestamp-suffix`.

Profile simulations use single-base preferences for substitutions and
insertions by default. Use `--use-kmer` to explicitly enable 4-mer preferences.
Use `--no-use-kmer` to explicitly select single-base preferences.

### Choosing memory settings

Memory use depends on chunk size, worker count and enabled features, so there
is no single minimum for all runs. Start with a small trial using the intended
outputs and measure peak memory. If memory is tight, reduce
`--reads-per-chunk` or `--workers`. For shuffling, you can also reduce
`window_chunks` in the `[shuffle]` section of [src/config.ini](src/config.ini).

The Linux benchmarks below used two 32-core nodes, 150-nt references and a
mean of 10 reads per covered strand (Supplementary Tables S5a and S7a).
Values are the highest peak on any one node, including file cache charged to
the job.

| Library | Stage | Reads per chunk | Parallelism | Peak per node (GiB) |
| --- | --- | ---: | --- | ---: |
| 10 GB | Generate reads only | 200,000 | 64 workers | 1.98 |
| 10 GB | Generate reads only | 800,000 | 64 workers | 5.51 |
| 1 TB | Generate reads with full annotations | 800,000 | 64 workers | 9.690 |
| 1 TB | Shuffle reads and annotations | 800,000 | Up to 32 windows on one node | 46.238 |

Budget separately for shuffling. The 1-TB run used eight chunks per window.

For a Windows laptop example, Fig. 3f and Supplementary Table S6d report
peak committed memory for the process tree. With 16 workers and 100,000
reads per chunk, generation alone used 1.653 GiB for a 1 GB library and
1.719 GiB for a 10 GB library. Supplementary Fig. S23 shows how the worker
count and chunk size affected runtime and memory on the 1 GB library.

### Interactive parameter selection

From the runtime directory, open the numbered terminal menu.

~~~sh
python -m src.cli select
~~~

At the profile selection prompt, type **P** and press Enter to browse all
bundled noise profiles. Press Enter to advance a page or **Q** and Enter to
return to the numbered menu. Each entry shows empirical coverage and error
parameters, source library sizes, synthesis and sequencing methods, and the
original paper or registered study and dataset.

After you choose a profile, the menu shows the empirical parameters again.
The mean and CV prompts show the
default values in brackets. Press Enter to accept them. The CV prompt applies
to distributions with a free CV. You can also enter a high-depth threshold.
Each eligible distribution shows its simulated P99.9 and the number of
sampled positive depths at or above the threshold, when supplied.
Choose a distribution, then enter the FASTA path, its sequence count, and the
output path. The menu prints the command and asks whether to start. Type
**Y** and press Enter to run it now, or press Enter to keep the command for later.

These commands show the full catalog or one profile directly.

~~~sh
python -m src.cli select --list-profiles
python -m src.cli select --show-profile independent_retrieval_A
~~~

For a comparison with empirical positive depths, supply the original
`read_coverage_depth_<sample>.npz` from the empirical statistics workflow.

~~~sh
python -m src.cli select --observed-depths path/to/read_coverage_depth_sample.npz
~~~

The comparison shows the observed P99.9 and threshold count and ranks the
candidate samples by KS. It reads the selected statistics file for this preview.

### Output and run records

- `--no-shuffle` writes reads in reference order, with adjacent reads from the
  same reference. Each FASTA header is `>seq_N`, where N is the one-based
  numeric read ID assigned during planning.
- `--merge-files` combines chunks into one FASTA per output order and one
  paired TSV when annotations are enabled. Merge workers copy chunks to
  positions determined by the chunk order. `--no-merge-files` keeps the chunks separate.
  `[merge] backend` selects buffered copying or the `auto` kernel-copy path.
  Auto tries `copy_file_range` through Python or directly on Linux x86-64, then
  `sendfile` where supported, and resumes with buffered copying when needed.
- `--shuffle` deterministically mixes records within consecutive windows.
  Change `[shuffle] window_chunks` in `src/config.ini` to set the window size. The
  default is eight chunks. A window of one shuffles each chunk separately.
  Shuffled FASTA headers use `>read_N` with the original numeric ID. For example,
  `seq_5` and `read_5` identify the same read regardless of its position in the
  file. Annotations use the matching ID in the first column and keep the same
  source ID (`ref_M`) and any CIGAR and MD fields.
  Shuffling reads one window in sequence when its input bytes, offsets, and
  permutation fit within `[shuffle] max_buffered_bytes` (256 MiB by default).
  Larger windows use file seeks with the same seeded order. Set the budget
  to 0 to use file seeks for every window. Separate windows can shuffle in
  parallel. `[shuffle] max_parallel_bytes` bounds their estimated working
  data (8 GiB by default).
- `--shuffle --keep-ordered` writes both orders under `artifacts/planned/` and
  `artifacts/shuffled/` from one simulation. The run totals count each
  simulated read once. When both orders are retained, `fasta_bytes` and
  `annotations_bytes` in `run.json` refer to the ordered files. For shuffled
  output alone they report the shuffled file sizes.
- `--ref-counts` writes `artifacts/ref_count.tsv` using the legacy headerless
  format, with one row per reference including zero-copy references.
- `--verbose` shows run stages and accepted reads and chunks on stderr. During postprocessing
  it shows progress by window for combined shuffle and merge, by chunk for
  individual output stages, and by reference for `ref_count.tsv`. Progress bars refresh in place in a terminal. Slurm logs and
  redirected stderr receive periodic lines at the rate set by
  `[execution] progress_interval_seconds`.
- `--timestamp-suffix` uses a single local timestamp for the output directory
  and merged FASTA and TSV filenames. `run.json` identifies the resulting files.

While the run is active, its progress record and verified chunks are in the
sibling work directory shown by `--verbose`. If a run is interrupted, rerun
the same command with `--resume` and the intended final output path. For a
timestamped run, pass its full timestamped directory name. Resume verifies the
inputs, simulation parameters, source version, and Python and library versions.
It prepares the plan again and regenerates missing or invalid chunks by their
original numbers. The worker count may change. Keep the work directory until
the run completes or you decide to discard it.

For chunk layout, `artifacts/chunk_index.tsv` lists the data files, their
relative paths and byte counts. `run.json` records the index location and
payload file count.

`run.json` records the working directory, the settings values, and the effective
run arguments. `config.settings_file` contains the INI path for a settings
snapshot loaded by `get_settings()`. Python-constructed or modified `Settings`
instances record `null` there and preserve their values in `config.settings_defaults`.

Under `provenance.inputs.reference`, `prefix_sha256` covers exactly the initial
`prefix_records` complete records and `prefix_bytes` raw bytes. The report also
records `size_bytes`, the supplied count as `n_records`, `mtime_ns`,
`ctime_ns`, and `count_method`.
Resume checks the reference prefix and file metadata and checks whole-file
SHA-256 digests for the empirical profile archives and explicit TSVs.

`reference_nt_exposure` counts original reference
positions across the generated reads. `error_rates_per_1000_reference_nt` uses
that denominator for applied substitutions, insertions, and deletions.
Mode parameters are under `config.profile` or
`config.explicit`. Profile error-rate overrides are stored as probabilities
(`--error-rate` takes per-mille values). For Beta runs, the `profile` summary
also records the effective bounds.

The simulator follows the flow in Fig. 1b. `src/cli.py` selects a workflow in
`src/mode/`. Both workflows use the shared workspace there for staging,
progress, timing, and run status. They call these stages in order.

- `src/io/` reads reference files, raw empirical profiles, and explicit input
  tables, prepares parameters, and writes the JSON and TSV run reports.
- `src/model/` compiles the noise model from the loaded empirical profile and
  effective parameters. This stage fits the read-depth distribution, calibrates
  position error rates, and builds base-selection probabilities.
- `src/planning/` uses the compiled model to draw copy counts, divide the work
  into chunks, and assign event budgets.
- `src/generation/` schedules chunks using the event source supplied by each
  mode. Workers assemble planned reference copies, apply edits, and write reads
  with their annotations.
- `src/postprocess/` shuffles or merges accepted chunks and summarizes read and reference counts.

`src/utils/` provides shared filesystem helpers for project paths and temporary
directory cleanup.


## Core regression tests

Run these tests from the project root or from a standalone runtime directory
containing the source tree. They use small synthetic FASTA inputs.

~~~sh
python -B -m unittest discover -s src/tests -v
~~~

The Linux replay requirements in [src/requirements-replay.txt](src/requirements-replay.txt) were checked with
Python 3.11.5. The replay tests cover both modes, dropout, 4-mer fallback,
worker-count reproducibility, input provenance and failure reporting.


## Small example

From this directory, choose a fresh output directory for each invocation.

~~~sh
python -B -m src.cli profile -i example/seq_n50_l150.fasta --reference-count 50 -o example-run --profile independent_retrieval_A --dist normal --mean 10 --workers 1 --reads-per-chunk 100 --seed 42 --merge-files --shuffle --annotations edits
~~~

## Reproduction and licensing

The simulator and tests are distributed here. The paper's separate code and
source-data archive contains the figure workflows and archived measurements.
The historical source-packaging utility under **src/tools/** expects a
different directory layout and is not needed to use this repository.

The DNATerra software is distributed under the [MIT license](LICENSE).
See [source credits](THIRD_PARTY_NOTICES.md) for the datasets underlying the
summary profiles.

# DNATerra Empirical Profiles

The bundled library contains 22 DNA storage profiles.
[manifest.tsv](manifest.tsv) maps the existing simulator profile IDs to their
empirical sample IDs and records the exported profile provenance. Use the
simulator profile ID with `python -m src.cli profile --profile ID --dist DISTRIBUTION`. The manifest identifies
17 original Illumina samples, three independent retrieval samples and
two external validation samples, all listed in Supplementary Table S1. Each profile
represents its own sample. Sample names containing PCR or aging conditions identify
the measurements for that sample.

[source_metadata.json](source_metadata.json) records study titles, source
datasets, experimental methods, and library counts for the terminal catalog.
Counts are labelled by processing stage. Coverage counts are from the
alignment statistics used to export the bundled profile.

Each profile provides four compact NumPy archives.

| File pattern | Contents used by the simulator |
| --- | --- |
| `read_coverage_depth_ID.npz` | Depth moments and dropout |
| `per_position_error_rates_ID.npz` | Position-specific substitution, insertion, and deletion rates |
| `error_bias_ID.npz` | Single-base substitution and insertion composition |
| `error_bias_kmer_ID.npz` | Context-specific substitution and insertion composition for `--use-kmer` |

The empirical workflow builds these files with
[export_profiles.py](../../reproducibility/01_empirical_noise/sequencing_statistics/export_profiles.py).
The profile archives ship with the simulator and load from this directory.

## Measurement definitions

- **Read depth.** With one sequencing-read count per reference, compute the mean
  and population coefficient of variation (standard deviation divided by mean)
  over references with a positive count. Dropout is the fraction of all
  references with zero reads. The simulator first selects the zero-depth
  references, then draws positive integer counts for the remainder. It fits
  the covered mean and CV to the distribution of those integer outputs.
  The run record reports the realized covered mean and CV.
- **Position error rates.** At each reference position the exposure is the
  number of canonical aligned query/reference nucleotide pairs plus the number
  of deleted reference nucleotides. Divide each edit count by that exposure.
  Substitution counts mismatched nucleotide pairs. Insertion counts inserted
  nucleotides at the gap before that position. Deletion counts deleted nucleotides.
  The pooled empirical rate divides total edit counts by total exposure, so
  it weights each position by its exposure. The arithmetic mean of the position
  rates weights each position equally. DNATerra applies the rate shape to
  full-length references and records its average on the simulated reference
  coordinates. Generated edit rates use generated reads times original
  reference length as their denominator.
- **Base composition.** Bias describes the conditional distribution of new
  bases when an edit occurs. Substitution rows condition on the original base
  and exclude that base from their possible outcomes. Insertion rows describe
  the composition of inserted bases. The alphabet order is A, T, C, G.
  The substitution 4-mer includes the original base and its three left
  neighbors. The insertion 4-mer comprises the four bases to the left of the
  insertion gap. At positions with insufficient left context, the simulator
  uses the single-base distributions. Empty 4-mer rows use the same sample's
  single-base distribution. The run record counts empty-row fallbacks separately
  for substitutions and insertions. A completed run with these fallbacks emits
  one INFO message with the totals.
- **Simulation model.** The simulator samples at most one edit per read and
  reference position. A deletion removes the reference base selected by
  the position error model. Empirical insertion and deletion counts are in
  nucleotides, including individual bases of multi-base alignment events.

The runtime position curve for PE-YAB uses the 117-nt design at reference
positions 34 through 150 (1-based, inclusive). The two flanking adapters are
33 nt each. The design contains more than 99.998% of the observable exposure.
Its preceding gap falls outside the design, so its insertion rate is zero in
the runtime curve. The empirical tables keep the full 183-nt coordinate
range and the original measurements. The base composition files use the
original counts from the full accepted alignments.
[Source design description](https://patentimages.storage.googleapis.com/1d/36/94/6f5d50a0306634/EP3346404A1.pdf#page=5)
and [data archive](https://www.ebi.ac.uk/goldman-srv/DNA-storage/).

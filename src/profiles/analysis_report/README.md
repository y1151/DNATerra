# DNATerra analysis report

Run one of the following commands on the machine holding the input files.

~~~sh
report=src/profiles/analysis_report/start.sh

bash "$report" align --ref reference.fasta --reads reads_R1.fastq.gz reads_R2.fastq.gz \
    --threads 8 --output output/noise-alignment
bash "$report" bam --bam aligned.bam --output output/noise-bam
bash "$report" tsv --ref-count ref_count.tsv --read-ids read_ids.tsv \
    --cigar-md annotations.tsv --output output/noise-simulation
~~~

For a single-end dataset, pass one file to **--reads**. Each command prints
the path to **report.html** after it finishes. Open that file in a browser
or copy it from the cluster. The summary and SVG figures are embedded and
work offline. Keep the report alongside its **sample/tables/** directory
if you want to open the detailed tables from the HTML. The run directory
also holds the original SVG files.

The optional interactive launcher is **start.sh serve**. Both launchers use
the same alignment, statistics, and plot code.

## Inputs

| Mode | Required files | Output |
| --- | --- | --- |
| Align reads | Reference FASTA and one FASTQ, or two mate FASTQ files for paired-end data. FASTQ may be gzip-compressed. | Paired reads are merged with fastp before BWA-MEM alignment. Reports include read depth, position-dependent errors, and single-base and context error spectra. |
| Analyze BAM | An aligned binary BAM with an **@SQ** dictionary. | Per-reference coverage and dropout use the BAM dictionary. Error rates and bias use canonical bases recovered from alignments with usable CIGAR, MD and read sequence, or explicit match operations. The report gives the evidence available. |
| Analyze simulator TSVs | All three tab-separated files from one run: reference counts, read-to-reference IDs, and CIGAR and MD annotations. | Coverage, dropout and positional IDS rates. Complete single-base and context spectra require sequence identities that these files do not carry. |

For the TSV mode, generate the simulator output with **--ref-counts**
and **--annotations edits**. Both **ref_count.tsv** and **annotations.tsv**
are headerless. Use the two ID columns from the same annotation file to
create the required mapping:

~~~sh
cut -f 1,2 annotations.tsv > read_ids.tsv
~~~

Use **annotations.tsv** as the CIGAR and MD input. Use a complete set of
outputs from one run, including zero-count reference strands.

## Dependencies

Python 3.10 or newer and the empirical-noise Python requirements
(**numpy**, **scipy**, **pysam**, and **matplotlib**). The alignment
mode also uses **bwa** and **samtools**, and needs **fastp** for paired-end
reads. On the Xi'an cluster the launcher automatically uses the
installed empirical workflow environment. On other systems, make the
tools available on **PATH** and start with the Python environment that
contains the dependencies.

The offline entry point is **offline.py**. The optional browser form lives in
**index.html** and **server.py**. The **alignment/** and **sequencing_statistics/** folders
hold the shared implementation used by this report and the paper's
reproducibility commands.

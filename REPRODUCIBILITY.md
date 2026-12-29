# From the paper to the code

The software in this repository corresponds to the **DNATerra/** directory
of the manuscript's code and source-data archive. The archive has a separate
top-level README with commands and the measured data for the paper.
The paths in the last column are relative to that archive.

| Paper item | Implementation in this repository | Archive workflow |
| --- | --- | --- |
| Fig. 1b, global planning | [Model](src/model/), [planning](src/planning/) | `reproduction/fig1/` |
| Fig. 1b, parallel generation and annotation | [Generation](src/generation/), [annotation writer](src/generation/annotations.py) | `reproduction/fig1/` |
| Fig. 1b, shuffling and merging | [Shuffling](src/postprocess/shuffle.py), [merging](src/postprocess/merge.py) | `reproduction/fig1/` |
| Fig. 2 and Figs. S1–S22 | [Profile catalog](src/profiles/README.md), [analysis report](src/profiles/analysis_report/) | `reproduction/fig2/` |
| Table 1 and Tables S1–S4 | [Annotation formats](src/generation/annotations.py), [profile manifest](src/profiles/manifest.tsv) | `reproduction/validation/` |
| Fig. 3, Fig. S23 and Tables S5–S8 | [Execution modes](src/mode/), [configuration](src/config.ini) | `reproduction/fig3/` and `reproduction/performance/` |
| Fig. 4 and Tables S9–S10 | [Read counts](src/postprocess/ref_counts.py), [annotations](src/generation/annotations.py) | `reproduction/fig4/` |

The [tests](src/tests/) check the software on small synthetic inputs.
Recalculating the paper's tables uses the archived measurements. Collecting
new benchmark measurements requires separate inputs, tools and computing
resources, described in the archive's individual workflow guides.

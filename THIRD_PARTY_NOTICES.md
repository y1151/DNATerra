# Software and data sources

The [MIT license](LICENSE) covers the DNATerra software and associated
documentation. Third-party datasets and software retain their original terms.
Installing the dependencies listed in the requirements files obtains them
from their respective publishers.

## Empirical profiles

The 22 profiles are DNATerra's numerical summaries of public experiments.
They describe read depth, position-dependent error rates and base preferences.
The source reads, reference collections and publications are not distributed
here. The [manifest](src/profiles/manifest.tsv) maps profile IDs to samples.
[Source metadata](src/profiles/source_metadata.json) supplies the study links,
accession numbers and measurement details. The table below supplements this
metadata with data citations. No endorsement by data providers is implied.

| Profiles | Source and attribution | Data record |
| --- | --- | --- |
| GenScript, Twist, ageing and PhiX | Gimpel et al., [A digital twin for DNA data storage](https://doi.org/10.1038/s41467-023-41729-1) | [ENA PRJEB65931](https://www.ebi.ac.uk/ena/browser/view/PRJEB65931) and [dt4dds archive](https://doi.org/10.5281/zenodo.8329043) |
| PE-YAB | Goldman et al., [Towards practical, high-capacity, low-maintenance information storage in synthesized DNA](https://doi.org/10.1038/nature11875) | [ENA ERR207813](https://www.ebi.ac.uk/ena/browser/view/ERR207813) |
| id20 | Organick et al., [Random access in large-scale DNA data storage](https://doi.org/10.1038/nbt.4079) | [University of Washington MISL, data-nbt17](https://github.com/uwmisl/data-nbt17) |
| P30 | Hao Qi, 2025, Sequencing Data with 10/30/60 PCR Cycles, associated with [Gao et al.](https://doi.org/10.1021/acssynbio.0c00419) | [IEEE DataPort](https://doi.org/10.21227/2nhg-c689), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| I16-S2-R1-001 | Philipp Antkowiak, 2020, File 1 – I16 – 100KB, [study](https://doi.org/10.1038/s41467-020-19148-3) | [Figshare](https://doi.org/10.6084/m9.figshare.12128994), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Independent retrievals A, B and C | Lifu Song, 2022, Three samples of the 100 independent retrievals, [study](https://doi.org/10.1038/s41467-022-33046-w) | [Figshare](https://doi.org/10.6084/m9.figshare.18515078.v1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| HFS-Pool-11.7K | Zhang et al., [From spacecraft ranging to massive DNA data storage](https://doi.org/10.1126/sciadv.aec1469) | [SRA SRR36290425](https://www.ncbi.nlm.nih.gov/sra/SRR36290425) and [reference design](https://github.com/dna-storage-lab/DNAStorage_LCRC) |
| ECS-Pool2 | Weigang Chen and Qi Ge, 2026, The encoded DNA sequences for joint payload and embedded index codes enable indel-resilient DNA data storage | [SRA SRR37687825](https://www.ncbi.nlm.nih.gov/sra/SRR37687825) and [Zenodo design](https://doi.org/10.5281/zenodo.19203651), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for the design |

The P30 entry in the archived source metadata links to the study.
Use the IEEE DataPort entry above for its sequencing dataset.
The summaries were calculated by the DNATerra authors. These credits do not
grant additional rights to the underlying collections.

## Earlier demonstration

The earlier demo used [DNA Fountain](https://github.com/TeamErlich/dna-fountain)
by Yaniv Erlich and Dina Zielinski under GPL-3.0-or-later. This release omits the
demo and its inputs. Historical copies retain their own notices and license.

# Gut CRISPR Spacer Dynamics Following Antibiotic Treatment

This project investigates how the CRISPR spacer repertoire in the human gut changes during and after a short course of antibiotics. The primary cohort is Anthony et al. (2022, PRJNA664754), comprising 19 participants with an assigned day 0. Willmann et al. (2015, PRJEB10391), comprising two participants treated with ciprofloxacin, is analyzed separately and is not pooled with the Anthony cohort. Participant 02, for whom day 0 could not be assigned, is excluded from temporal analyses.

A newly detected spacer cluster represents a change in detection, not necessarily spacer acquisition. The absence of a spacer call does not imply deletion. A shared CRISPR repeat does not establish that spacers belong to the same array or bacterial strain. A spacer match to a viral sequence does not demonstrate infection or causality. Genus-level taxonomic assignments do not provide strain-level identification.

## Data Sources

- **CRISPR spacers:** SpacerDB calls derived from publicly available metagenomes. The complete SpacerDB database, IMG/VR, and global viral catalogs were not downloaded. The list of screened sequencing runs was obtained from Supplementary Data File 2 of Roux et al., Nature Microbiology, 2026 (doi:10.1038/s41564-026-02480-7), using a copy hosted on the NERSC portal.
- **Sample metadata and experimental conditions:** `data/metadata/`. For the Anthony cohort, day 0 is assigned using the `_S04` sample alias suffix. Day 5 remains unassigned. Treatment is defined as days 0–4, early recovery as days 6–119, and late recovery as day 120 onwards.
- **Bacterial community composition:** precomputed Sandpiper profiles based on GTDB taxonomy. Profiles are unavailable for some sequencing runs, and missing values are not replaced with zeros.
- Raw FASTQ files, assemblies, and large intermediate tables are not included in this repository.

## Key Results

Across the 19 participants in the Anthony cohort, the number of detected spacer clusters decreased during antibiotic treatment compared with the pre-treatment period. At a coverage threshold of ≥ 1, the mean reduction was 293 clusters (participant-level bootstrap confidence interval: −405 to −190).

Spacer repertoire turnover was already high before antibiotic treatment. The Jaccard distance between pre-treatment samples collected at short time intervals was approximately 0.79, with antibiotic treatment associated with an additional increase of approximately 0.04.

By day 120 and later, spacer cluster richness recovered, but the original spacer repertoire did not. Median late-recovery richness reached approximately 0.95 of the richness in the last pre-treatment sample, whereas retention of the original repertoire was approximately 0.31.

Participants with greater losses in bacterial species richness also exhibited greater losses in spacer cluster richness (Spearman's ρ = 0.78 across 19 participants).

Eight selected strain-level cases provided insufficient evidence to establish specific evolutionary events. The only reconstructed CRISPR arrays (participant 15, repeat Ac_12822) shared no spacers. For two viruses in the Willmann cohort, viral read coverage and spacer detection did not establish a paired before-and-after observation. No protospacer allele could be called.

At the sequence level, using a coverage threshold of ≥ 1, approximately 60% of spacer clusters detected on day 120 or later had not been detected in any pre-treatment sample. Approximately 33% of pre-treatment clusters were detected again during late recovery. Around 90% of spacer clusters were detected in only one participant. Transient detection was the most frequent spacer fate category.

The two-participant Willmann cohort did not reproduce the reduction in spacer richness in both individuals and was therefore excluded from confirmatory statistical tests.

## Figures

### Spacer Richness During and After Antibiotic Treatment

Mean spacer cluster richness around the antibiotic treatment period. The data point corresponding to days 12–16 is omitted from the plotted line. The confirmed mean reduction of 293 clusters was calculated using all pre-treatment and treatment samples.

![Spacer richness](results/figures/stage7_relative_richness.png)

### Spacer Richness Recovery and Repertoire Retention

Spacer cluster richness recovers, but the original repertoire does not. Blue indicates clusters from the reference sample that remain detectable. Gray indicates clusters that were not detected in the reference sample. These observations do not demonstrate spacer acquisition.

![Spacer repertoire retention](results/figures/stage7_richness_retention.png)

### Association with Bacterial Community Dynamics

Changes in bacterial species richness and spacer cluster richness relative to the corresponding participant's mean pre-treatment values.

![Association with bacterial community dynamics](results/figures/stage7_community_link.png)

### Spacer Cluster Fate

Distribution of spacer cluster fate categories and the composition of the late-recovery repertoire, distinguishing clusters previously detected in pre-treatment samples from those not detected before treatment.

![Spacer cluster fate](results/figures/stage11_spacer_fate.png)

### Spacer Sharing Across Participants

The vast majority of spacer clusters are detected in only one participant, highlighting the individual-specific nature of CRISPR spacer repertoires.

![Spacer sharing](results/figures/stage11_sharing.png)

### CRISPR Array-Level Evidence

The reconstructed CRISPR arrays from participant 15 share no spacers. The scores displayed on the right indicate priorities for further investigation rather than confirmed evolutionary events.

![CRISPR array evidence](results/figures/stage11_array_evidence.png)

### Spacer–Phage Dynamics

Read coverage of three viruses in the Willmann cohort and coverage of the associated spacers do not coincide temporally.

![Spacer–phage dynamics](results/figures/stage11_spacer_phage.png)

## Repository Structure

| Path | Description |
|---|---|
| `results/figures/` | The seven figures presented above |
| `data/metadata/` | Studies, sample metadata, and sequencing run-to-sample mappings |
| `scripts/` | Sample catalog construction, spacer retrieval, and figure generation for stages 7 and 11 |
| `notebooks/` | Brief documentation of spacer tables, temporal analyses, statistical tests, and bacterial community analysis |
| `config.yaml` | Candidate studies and accepted experimental conditions |
| `environment.yml` | Python environment specification |

The repository does not contain access credentials, FASTQ files, SpacerDB exports, Sandpiper profiles, or large result tables.

## Reproducibility

Reproducing the figures requires local spacer tables and Sandpiper profiles, which are not included in this repository.

The sample catalog can be constructed using the following commands, provided that the required input files are available locally:

```bash
conda env create -f environment.yml
conda activate crispr-antibiotics
python scripts/fetch_sample_attributes.py
python scripts/build_catalogue.py
python -m unittest tests/test_catalogue.py
```

The `fetch_sample_attributes.py` script reads ENA sequencing run tables from `data/raw/ena/` and the sample list provided by Roux et al. These raw input tables are not included in the repository.

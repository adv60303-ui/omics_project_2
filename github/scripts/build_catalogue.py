#!/usr/bin/env python3
"""Build the antibiotic-cohort catalogue and its overlap with Roux et al.

Values that are not present in ENA, BioSample attributes, or a sample alias
are stored as the token ``missing``. Condition labels are copied from explicit
metadata words (baseline, control, antibiotics, post antibiotics, naive) and
are not inferred from a day number.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())
MISSING = CONFIG["missing_token"]
ENA = ROOT / CONFIG["paths"]["ena_dir"]
ATTR = ROOT / CONFIG["paths"]["ncbi_dir"] / "samples"
ROUX = ROOT / CONFIG["paths"]["roux_samples"]
META = ROOT / CONFIG["paths"]["metadata_dir"]
RESULTS = ROOT / CONFIG["paths"]["results_dir"]
FIG = RESULTS / "figures"
TABLES = RESULTS / "tables"
for path in (META, FIG, TABLES, ROOT / "logs"):
    path.mkdir(parents=True, exist_ok=True)

SAMPLE_COLUMNS = [
    "study_id",
    "run_accession",
    "sample_accession",
    "subject_id",
    "sampling_day",
    "antibiotic",
    "treatment_start",
    "treatment_end",
    "condition",
    "sequencing_platform",
    "read_length",
    "sequencing_depth",
    "fastq_url",
]
GUT_WORDS = ("gut", "stool", "feces", "faeces", "colon", "rectum", "cecum", "caecum", "ileum", "intestine")
DRUG_WORDS = (
    "cefotaxime",
    "ceftriaxone",
    "ciprofloxacin",
    "azithromycin",
    "amox",
    "ceftazidime",
    "piperacillin",
    "tazobactam",
    "avibactam",
)


def clean(value: str | None) -> str:
    if value is None:
        return MISSING
    text = str(value).strip()
    if text == "" or text.lower() in {"na", "n/a", "none", "not collected", "not provided"}:
        return MISSING
    return text


def attr_get(attrs: dict, *names: str) -> str:
    for name in names:
        if name in attrs and clean(attrs[name]) != MISSING:
            return clean(attrs[name])
    return MISSING


def load_attributes(sample: str) -> dict:
    path = ATTR / f"{sample}.json"
    if not path.exists():
        return {}
    payload = json.loads(path.read_text())
    return payload.get("attributes") or {}


def load_roux() -> dict[str, dict]:
    table = {}
    with ROUX.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            table[row["SRA run id"]] = row
    return table


def fastq_url(value: str) -> str:
    if clean(value) == MISSING:
        return MISSING
    parts = []
    for item in value.split(";"):
        item = item.strip()
        if not item:
            continue
        if item.startswith("ftp://") or item.startswith("http"):
            parts.append(item)
        else:
            parts.append("ftp://" + item)
    return ";".join(parts) if parts else MISSING


def read_length(read_count: str, base_count: str) -> str:
    try:
        reads = float(read_count)
        bases = float(base_count)
    except (TypeError, ValueError):
        return MISSING
    if reads <= 0 or bases <= 0:
        return MISSING
    return str(int(round(bases / reads)))


def is_gut(row: dict, attrs: dict) -> bool:
    blob = " ".join(
        [
            row.get("scientific_name", ""),
            row.get("host_body_site", ""),
            row.get("isolation_source", ""),
            row.get("environment_biome", ""),
            row.get("environment_feature", ""),
            row.get("environment_material", ""),
            attr_get(attrs, "isolation_source", "host body site", "host body product", "tissue_type", "env_medium", "environment (material)", "environment (feature)"),
        ]
    ).lower()
    if "mouse" in blob:
        return False
    return any(word in blob for word in GUT_WORDS)


def identifiers(study: str, row: dict, attrs: dict) -> tuple[str, str, str, str, str]:
    """Return subject, sampling day, antibiotic, condition, id_source."""
    subject = attr_get(attrs, "host subject id", "host_subject_id", "individual", "Participant")
    day = attr_get(attrs, "Timepoint", "time", "host_timepoint", "Day", "collection date", "collection_date")
    antibiotic = MISSING
    condition = MISSING
    source = "biosample"
    alias = clean(row.get("sample_alias"))
    group = attr_get(attrs, "group", "Group", "host_group")
    phase = attr_get(attrs, "Phase")
    kind = attr_get(attrs, "Type")
    chem = attr_get(attrs, "chem_administration")

    if chem != MISSING:
        antibiotic = chem
    elif group != MISSING and any(drug in group.lower() for drug in DRUG_WORDS):
        antibiotic = group
    control_arm = kind == "Control" or (
        group != MISSING and ("control - no treatment" in group.lower() or "placebo" in group.lower())
    )
    if control_arm:
        condition = "control"
        if antibiotic == MISSING:
            antibiotic = "none"
    elif phase == "antibiotics":
        condition = "treatment"
    elif group != MISSING and "post antibiotics" in group.lower():
        condition = "recovery"
    elif phase == "baseline" or (group != MISSING and re.search(r"\bnaive\b", group.lower())):
        condition = "baseline"

    if study == "Palleja_2018":
        match = re.fullmatch(r"ERAS(\d+)_Dag(\d+)(?:opt)?", alias)
        if match:
            subject = f"ERAS{match.group(1)}"
            day = match.group(2)
            source = "sample_alias"
    elif study == "Willmann_2015":
        match = re.fullmatch(r"TUE-S(\d+)_(\d+)", alias)
        if match:
            subject = f"S{match.group(1)}"
            day = match.group(2)
            source = "sample_alias"
    elif study == "Anthony_2022":
        match = re.fullmatch(r"(\d+)_S(\d+)", alias)
        if match and subject == MISSING:
            subject = match.group(1)
            source = "sample_alias"
        if day == MISSING and match:
            day = attr_get(attrs, "collection_date", "collection date")
    elif study == "Roodgar_2021" and subject == MISSING:
        subject = "MPS"
        source = "single_participant_study_alias"
        if day == MISSING:
            day = attr_get(attrs, "collection_date")
    elif study == "PRJNA715245":
        material = attr_get(attrs, "source_material_id")
        if material != MISSING:
            source = "source_material_id"
            named = re.search(r"(Amox|Ampicillin|Cipro|Doxy|Metronidazole)", material, re.I)
            if named and antibiotic == MISSING:
                antibiotic = material
            day_match = re.search(r"_(\d+d)_", material)
            if day_match:
                day = day_match.group(1)
            person = re.match(r"(CA\d+)", material)
            if person and subject == MISSING:
                subject = person.group(1)

    if study == "Stanford_ciprofloxacin" and antibiotic == MISSING:
        antibiotic = "ciprofloxacin"
        source = source + "+study_title"
    if study == "Willmann_2015" and antibiotic == MISSING:
        antibiotic = "ciprofloxacin"
        source = source + "+study_title"
    return subject, day, antibiotic, condition, source


def classify(study: dict, row: dict, attrs: dict) -> tuple[str, str]:
    strategy = (row.get("library_strategy") or "").upper()
    source = (row.get("library_source") or "").upper()
    name = (row.get("scientific_name") or "").lower()
    library = (row.get("library_name") or "").lower()
    if study["table"] == "virome" or "phage" in library or "virome" in library or "viral" in name:
        return "virome", "virome_project_or_library_name"
    if strategy in {"AMPLICON", "RNA-SEQ"} or source == "TRANSCRIPTOMIC" or "METATRANSCRIPT" in source:
        return "excluded", f"not_shotgun_dna:{strategy or source}"
    if strategy == "WGA":
        return "excluded", "whole_genome_amplification"
    if "mouse" in name:
        return "excluded", "not_human"
    if not is_gut(row, attrs):
        return "excluded", "body_site_not_gut_or_unresolved"
    return "candidate", "human_gut_shotgun"


def study_antibiotic(study_id: str, samples: pd.DataFrame) -> str:
    if samples.empty:
        return MISSING
    values = sorted({value for value in samples["antibiotic"] if value not in {MISSING, "none"}})
    if not values:
        return MISSING
    if len(values) > 4:
        return f"{len(values)} recorded regimens"
    return "; ".join(values)


# Citations kept only when the article title matches the ENA study title,
# or Europe PMC returned the paper for the accession itself and the titles agree.
VERIFIED_PUBLICATIONS = {
    "PRJEB58157": "2024, 10.1186/s40168-023-01746-0, Perturbation and resilience of the gut microbiome up to 3 months after beta-lactams exposure in healthy volunteers",
    "PRJEB58815": "2024, 10.1186/s40168-023-01746-0, same PrediRes paper; Europe PMC returned it for PRJEB58815",
    "PRJNA680579": "2021, 10.1101/gr.265058.120, Longitudinal linked-read sequencing reveals ecological and evolutionary responses of a human gut microbiome during antibiotic treatment",
    "PRJNA922086": "2024, 10.1038/s41467-024-52373-8, The DAV132 colon-targeted adsorbent does not interfere with plasma concentrations of antibiotics but prevents antibiotic-related dysbiosis",
}


def publication_for(bioproject: str, study_title: str) -> str:
    if bioproject in VERIFIED_PUBLICATIONS:
        return VERIFIED_PUBLICATIONS[bioproject]
    return MISSING


def main() -> None:
    roux = load_roux()
    records = []
    study_titles = {}
    for study in CONFIG["studies"]:
        path = ENA / f"{study['bioproject']}.runs.tsv"
        runs = pd.read_csv(path, sep="\t", dtype=str).fillna("")
        title_path = ENA / f"{study['bioproject']}.study.tsv"
        title = ""
        if title_path.exists():
            titles = pd.read_csv(title_path, sep="\t", dtype=str).fillna("")
            if not titles.empty and "study_title" in titles.columns:
                title = clean(titles.iloc[0]["study_title"])
        if title == MISSING or title == "":
            title = clean(runs.iloc[0]["study_title"] if len(runs) else "")
        study_titles[study["study_id"]] = title
        for row in runs.to_dict(orient="records"):
            attrs = load_attributes(row["sample_accession"])
            bucket, reason = classify(study, row, attrs)
            subject, day, antibiotic, condition, id_source = identifiers(study["study_id"], row, attrs)
            platform = clean(row.get("instrument_model")) or clean(row.get("instrument_platform"))
            records.append(
                {
                    "study_id": study["study_id"],
                    "bioproject": study["bioproject"],
                    "candidate_name": study["candidate_name"],
                    "run_accession": clean(row.get("run_accession")),
                    "sample_accession": clean(row.get("sample_accession")),
                    "subject_id": subject,
                    "sampling_day": day,
                    "antibiotic": antibiotic,
                    "treatment_start": MISSING,
                    "treatment_end": MISSING,
                    "condition": condition,
                    "sequencing_platform": platform,
                    "read_length": read_length(row.get("read_count"), row.get("base_count")),
                    "sequencing_depth": clean(row.get("read_count")),
                    "fastq_url": fastq_url(row.get("fastq_ftp")),
                    "library_strategy": clean(row.get("library_strategy")),
                    "library_source": clean(row.get("library_source")),
                    "scientific_name": clean(row.get("scientific_name")),
                    "sample_alias": clean(row.get("sample_alias")),
                    "analysis_set": bucket,
                    "exclusion_reason": reason,
                    "identifier_source": id_source,
                    "study_title": title,
                }
            )
    all_rows = pd.DataFrame(records)
    longitudinal_subjects = set()
    for (study_id, subject), group in all_rows[all_rows["analysis_set"] == "candidate"].groupby(["study_id", "subject_id"]):
        days = {day for day in group["sampling_day"] if day != MISSING}
        if subject != MISSING and len(days) >= 2:
            longitudinal_subjects.add((study_id, subject))
    primary_mask = all_rows.apply(
        lambda row: row["analysis_set"] == "candidate" and (row["study_id"], row["subject_id"]) in longitudinal_subjects,
        axis=1,
    )
    all_rows.loc[(all_rows["analysis_set"] == "candidate") & ~primary_mask, "analysis_set"] = "excluded"
    all_rows.loc[(all_rows["analysis_set"] == "excluded") & (all_rows["exclusion_reason"] == "human_gut_shotgun"), "exclusion_reason"] = "no_longitudinal_subject_or_time"

    primary = all_rows[primary_mask].copy()
    primary["analysis_set"] = "primary"
    all_rows.loc[primary_mask, "analysis_set"] = "primary"
    virome = all_rows[all_rows["analysis_set"] == "virome"].copy()
    excluded = all_rows[all_rows["analysis_set"] == "excluded"].copy()

    primary[SAMPLE_COLUMNS].to_csv(META / "samples.tsv", sep="\t", index=False)
    virome[SAMPLE_COLUMNS].to_csv(META / "virome_samples.tsv", sep="\t", index=False)
    excluded[SAMPLE_COLUMNS + ["exclusion_reason", "sample_alias", "library_strategy", "library_source"]].to_csv(
        META / "samples_excluded.tsv", sep="\t", index=False
    )

    study_rows = []
    for study in CONFIG["studies"]:
        sid = study["study_id"]
        block = primary[primary["study_id"] == sid]
        subjects = sorted({value for value in block["subject_id"] if value != MISSING})
        observed = block[block["sampling_day"] != MISSING] if not block.empty else block
        per_subject_days = observed.groupby("subject_id")["sampling_day"].nunique() if not observed.empty else pd.Series(dtype=int)
        study_block = all_rows[all_rows["study_id"] == sid]
        control = (study_block["condition"] == "control").any()
        virome_flag = study["table"] == "virome" or (not virome[virome["bioproject"] == study["bioproject"]].empty)
        if sid == "PrediRes":
            virome_flag = True
        study_rows.append(
            {
                "study_id": sid,
                "bioproject": study["bioproject"],
                "publication": publication_for(study["bioproject"], study_titles[sid]),
                "antibiotic": study_antibiotic(sid, block),
                "number_of_subjects": len(subjects),
                "number_of_samples": int(block["sample_accession"].nunique()) if not block.empty else 0,
                "number_of_timepoints": int(per_subject_days.max()) if len(per_subject_days) else 0,
                "control_group_available": "yes" if control else "no",
                "virome_available": "yes" if virome_flag else "no",
                "metadata_source": "ENA read_run portal and ENA sample XML",
            }
        )
    studies = pd.DataFrame(study_rows)
    studies.to_csv(META / "studies.tsv", sep="\t", index=False)

    def overlap_status(run: str) -> str:
        if run == MISSING or not re.fullmatch(r"[EDS]RR\d+", run):
            return "Unresolved because of missing identifiers"
        if run in roux:
            return "Processed by the original study"
        return "Not processed"

    overlap_rows = []
    for row in all_rows.itertuples(index=False):
        roux_row = roux.get(row.run_accession, {})
        overlap_rows.append(
            {
                "study_id": row.study_id,
                "run_accession": row.run_accession,
                "sample_accession": row.sample_accession,
                "subject_id": row.subject_id,
                "analysis_set": row.analysis_set,
                "overlap_status": overlap_status(row.run_accession),
                "spacerdb_hq_status": "unresolved",
                "roux_ecosystem": roux_row.get("predicted_ecosystem", MISSING),
                "roux_biosample": roux_row.get("biosample", MISSING),
                "roux_bioproject": roux_row.get("bioproject", MISSING),
            }
        )
    overlap = pd.DataFrame(overlap_rows)
    overlap.to_csv(RESULTS / "sample_overlap.tsv", sep="\t", index=False)

    dataset_rows = []
    for study in CONFIG["studies"]:
        sid = study["study_id"]
        block = overlap[overlap["study_id"] == sid]
        primary_block = primary[primary["study_id"] == sid]
        dataset_rows.append(
            {
                "study_id": sid,
                "bioproject": study["bioproject"],
                "n_runs_collected": int(len(block)),
                "n_primary_runs": int(len(primary_block)),
                "n_subjects_primary": int(primary_block["subject_id"].nunique()) if not primary_block.empty else 0,
                "n_processed_by_original_study": int((block["overlap_status"] == "Processed by the original study").sum()),
                "n_not_processed": int((block["overlap_status"] == "Not processed").sum()),
                "n_unresolved_missing_identifier": int((block["overlap_status"] == "Unresolved because of missing identifiers").sum()),
                "n_present_in_spacerdb_with_spacers": "unresolved",
                "n_processed_without_hq_spacers": "unresolved",
                "spacerdb_note": "Supplementary Data File 2 lists mined metagenomes, not retained high-quality spacers",
            }
        )
    dataset = pd.DataFrame(dataset_rows)
    dataset.to_csv(RESULTS / "dataset_overlap.tsv", sep="\t", index=False)

    participant_rows = []
    for (sid, subject), group in primary.groupby(["study_id", "subject_id"]):
        runs = set(group["run_accession"])
        processed = sum(run in roux for run in runs)
        participant_rows.append(
            {
                "study_id": sid,
                "subject_id": subject,
                "n_runs": len(runs),
                "n_timepoints": group["sampling_day"].nunique(),
                "n_processed_by_original_study": processed,
                "n_not_processed": len(runs) - processed,
            }
        )
    participants = pd.DataFrame(participant_rows)
    participants.to_csv(TABLES / "participant_overlap.tsv", sep="\t", index=False)

    rank_rows = []
    for study in CONFIG["studies"]:
        sid = study["study_id"]
        block = primary[primary["study_id"] == sid]
        if block.empty:
            continue
        depths = pd.to_numeric(block["sequencing_depth"], errors="coerce")
        observed = block[block["sampling_day"] != MISSING]
        per_subject = observed.groupby("subject_id")["sampling_day"].nunique()
        collected = overlap[(overlap["study_id"] == sid) & (overlap["analysis_set"] == "primary")]
        processed = (collected["overlap_status"] == "Processed by the original study").mean() if len(collected) else 0
        rank_rows.append(
            {
                "study_id": sid,
                "bioproject": study["bioproject"],
                "n_subjects": int(block["subject_id"].nunique()),
                "n_primary_runs": int(len(block)),
                "median_timepoints_per_subject": float(per_subject.median()),
                "max_timepoints_per_subject": int(per_subject.max()),
                "median_read_count": float(depths.median()),
                "fraction_of_runs_mined_by_roux": round(float(processed), 4),
                "control_group_available": studies.loc[studies["study_id"] == sid, "control_group_available"].iloc[0],
                "publication": studies.loc[studies["study_id"] == sid, "publication"].iloc[0],
            }
        )
    ranking = pd.DataFrame(rank_rows).sort_values(
        ["fraction_of_runs_mined_by_roux", "n_subjects", "median_timepoints_per_subject", "median_read_count"],
        ascending=[False, False, False, False],
    )
    ranking.insert(0, "rank", range(1, len(ranking) + 1))
    ranking.to_csv(TABLES / "dataset_ranking.tsv", sep="\t", index=False)

    plot = dataset.copy()
    plot["processed"] = pd.to_numeric(plot["n_processed_by_original_study"])
    plot["not_processed"] = pd.to_numeric(plot["n_not_processed"])
    long = plot.melt(
        id_vars="study_id",
        value_vars=["processed", "not_processed"],
        var_name="status",
        value_name="runs",
    )
    sns.set_theme(style="whitegrid", context="paper")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.barplot(data=long, x="study_id", y="runs", hue="status", ax=ax, palette=["#1b4f72", "#b0b7c3"])
    ax.set_xlabel("")
    ax.set_ylabel("Sequencing runs")
    ax.set_title("Runs mined by Roux et al. versus runs absent from that list")
    ax.tick_params(axis="x", rotation=40)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    fig.tight_layout()
    fig.savefig(FIG / "dataset_coverage.png", dpi=200)
    plt.close(fig)

    summary = {
        "n_runs": int(len(all_rows)),
        "n_primary": int(len(primary)),
        "n_virome": int(len(virome)),
        "n_excluded": int(len(excluded)),
        "exclusion_reasons": excluded["exclusion_reason"].value_counts().to_dict(),
        "conditions": primary["condition"].value_counts().to_dict(),
    }
    (ROOT / "logs" / "catalogue_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(studies.to_string(index=False))
    print(ranking.to_string(index=False))


if __name__ == "__main__":
    main()

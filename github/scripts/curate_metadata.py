#!/usr/bin/env python3
"""Validate run-versus-sample structure and recover published timelines.

Anthony day 0 is the collection date of alias _S04. That date sits 12–14 days
after _S01 and 35 days before _S11 for most volunteers, matching the published
day -14 and day 35 samples. Willmann alias suffixes 1–6 follow the six
published timepoints; suffix 6 is the only sample dated the following month.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MISSING = "missing"
WILLMANN_SCHEDULE = {
    1: (0, "baseline", "day 0, before treatment"),
    2: (1, "treatment", "day 1 of the 6-day course"),
    3: (3, "treatment", "day 3 of the 6-day course"),
    4: (6, "treatment", "day 6, last day of the 6-day course"),
    5: (8, "recovery", "2 days after treatment"),
    6: (34, "recovery", "28 days after treatment"),
}
ANTHONY_PAPER = "Anthony et al. 2022, Cell Reports, 10.1016/j.celrep.2022.110649"
WILLMANN_PAPER = "Willmann et al. 2015, Antimicrob Agents Chemother, 10.1128/aac.01504-15"
ANTHONY_REGIMEN = {
    "Azithromycin": "azithromycin oral dose pack, 500 mg on the first dose day then 250 mg daily, for 5 days",
    "Levofloxacin": "levofloxacin 750 mg orally for 5 days",
    "Cefpodoxime": "cefpodoxime 250 mg orally twice per day for 5 days",
    "Cefpodoxime with Azithromycin": "cefpodoxime 250 mg twice per day plus azithromycin 500 mg then 250 mg daily, both for 5 days",
}


def anthony_phase(study_day: int) -> tuple[str, str]:
    if study_day < 0:
        return "baseline", "collection date is before alias _S04, the sample aligned to published day 0"
    if study_day <= 4:
        return "treatment", "5-day course starting on published day 0; this sample falls on days 0-4"
    if study_day == 5:
        return MISSING, "day 5 is between a 5-day course starting on day 0 and the paper's statement that day 6 is the first post-treatment day"
    return "recovery", "paper states day 6 is the first day after the 5-day treatment"


def main() -> None:
    samples = pd.read_csv(ROOT / "data/metadata/samples.tsv", sep="\t", dtype=str)
    ena_frames = []
    for path in (ROOT / "data/raw/ena").glob("*.runs.tsv"):
        frame = pd.read_csv(path, sep="\t", dtype=str)
        ena_frames.append(frame[["run_accession", "sample_alias", "sample_accession", "collection_date"]])
    ena = pd.concat(ena_frames, ignore_index=True).drop_duplicates("run_accession")
    table = samples.merge(
        ena[["run_accession", "sample_alias", "collection_date"]].rename(columns={"collection_date": "ena_collection_date"}),
        on="run_accession",
        how="left",
    )

    curated_rows = []
    validation_rows = []
    run_rows = []

    for study_id, group in table.groupby("study_id", sort=True):
        per_sample = group.groupby("sample_accession").size()
        validation_rows.append(
            {
                "study_id": study_id,
                "n_runs": int(len(group)),
                "n_biological_samples": int(group["sample_accession"].nunique()),
                "n_subjects": int(group["subject_id"].nunique()),
                "max_runs_per_biological_sample": int(per_sample.max()),
                "samples_with_technical_replicates": int((per_sample > 1).sum()),
                "subject_id_status": "parsed_from_sample_alias" if study_id in {"Anthony_2022", "Willmann_2015", "Palleja_2018", "Roodgar_2021"} else "taken_from_biosample_attribute",
                "timeline_status": "recovered" if study_id in {"Anthony_2022", "Willmann_2015"} else "not_recovered",
                "notes": "",
            }
        )

    anthony = table[table["study_id"] == "Anthony_2022"].copy()
    anthony["sample_index"] = anthony["sample_alias"].str.extract(r"_S(\d+)$")[0].astype(int)
    anchors = (
        anthony.loc[anthony["sample_index"] == 4, ["subject_id", "sampling_day"]]
        .drop_duplicates("subject_id")
        .rename(columns={"sampling_day": "day0_date"})
    )
    anthony = anthony.merge(anchors, on="subject_id", how="left")
    anthony["collection_dt"] = pd.to_datetime(anthony["sampling_day"], errors="coerce")
    anthony["day0_dt"] = pd.to_datetime(anthony["day0_date"], errors="coerce")
    for row in anthony.itertuples(index=False):
        if pd.isna(row.day0_dt):
            study_day = MISSING
            condition = MISSING
            condition_source = "no _S04 sample, so published day 0 cannot be placed on the calendar"
            day_source = condition_source
            start = end = MISSING
        else:
            study_day_num = int((row.collection_dt - row.day0_dt).days)
            study_day = str(study_day_num)
            condition, condition_source = anthony_phase(study_day_num)
            day_source = f"{ANTHONY_PAPER}: study day is the collection date minus the date of alias _S04"
            start = str(row.day0_dt.date())
            end = str((row.day0_dt + pd.Timedelta(days=4)).date())
        regimen = ANTHONY_REGIMEN.get(row.antibiotic, MISSING)
        curated_rows.append(
            {
                "study_id": "Anthony_2022",
                "biological_sample_id": row.sample_accession,
                "subject_id": row.subject_id,
                "sample_alias": row.sample_alias,
                "sample_index": str(row.sample_index),
                "n_runs": "1",
                "collection_date": row.sampling_day,
                "study_day": study_day,
                "study_day_source": day_source,
                "antibiotic": row.antibiotic,
                "antibiotic_source": "BioSample attribute chem_administration",
                "regimen": regimen,
                "regimen_source": ANTHONY_PAPER if regimen != MISSING else MISSING,
                "treatment_start": start,
                "treatment_end": end,
                "treatment_window_source": f"{ANTHONY_PAPER}: treatment starts on day 0 and lasts 5 days" if start != MISSING else MISSING,
                "condition": condition,
                "condition_source": condition_source,
            }
        )
        run_rows.append(
            {
                "study_id": "Anthony_2022",
                "run_accession": row.run_accession,
                "biological_sample_id": row.sample_accession,
                "subject_id": row.subject_id,
                "is_technical_replicate": "no",
            }
        )

    willmann = table[table["study_id"] == "Willmann_2015"].copy()
    willmann["sample_index"] = willmann["sample_alias"].str.extract(r"_(\d+)$")[0].astype(int)
    for row in willmann.itertuples(index=False):
        study_day, condition, label = WILLMANN_SCHEDULE[int(row.sample_index)]
        curated_rows.append(
            {
                "study_id": "Willmann_2015",
                "biological_sample_id": row.sample_accession,
                "subject_id": row.subject_id,
                "sample_alias": row.sample_alias,
                "sample_index": str(row.sample_index),
                "n_runs": "1",
                "collection_date": row.ena_collection_date,
                "study_day": str(study_day),
                "study_day_source": f"{WILLMANN_PAPER}: alias suffix {row.sample_index} mapped in the published order ({label}); suffix 6 is the only sample with collection month 2014-01",
                "antibiotic": "ciprofloxacin",
                "antibiotic_source": f"{WILLMANN_PAPER} and ENA study title",
                "regimen": "ciprofloxacin 500 mg orally twice daily for 6 days",
                "regimen_source": WILLMANN_PAPER,
                "treatment_start": MISSING,
                "treatment_end": MISSING,
                "treatment_window_source": f"{WILLMANN_PAPER}: course occupies study days 1 through 6; calendar dates are month-resolution only",
                "condition": condition,
                "condition_source": f"{WILLMANN_PAPER}: {label}",
            }
        )
        run_rows.append(
            {
                "study_id": "Willmann_2015",
                "run_accession": row.run_accession,
                "biological_sample_id": row.sample_accession,
                "subject_id": row.subject_id,
                "is_technical_replicate": "no",
            }
        )

    other = table[~table["study_id"].isin(["Anthony_2022", "Willmann_2015"])]
    for (study_id, sample_id), group in other.groupby(["study_id", "sample_accession"]):
        first = group.iloc[0]
        curated_rows.append(
            {
                "study_id": study_id,
                "biological_sample_id": sample_id,
                "subject_id": first.subject_id,
                "sample_alias": first.sample_alias if "sample_alias" in group.columns else MISSING,
                "sample_index": MISSING,
                "n_runs": str(len(group)),
                "collection_date": first.sampling_day,
                "study_day": MISSING,
                "study_day_source": "not recovered in stage 5",
                "antibiotic": first.antibiotic,
                "antibiotic_source": "stage 2-4 biosample or study-title value",
                "regimen": MISSING,
                "regimen_source": MISSING,
                "treatment_start": MISSING,
                "treatment_end": MISSING,
                "treatment_window_source": "not recovered in stage 5",
                "condition": first.condition,
                "condition_source": "stage 2-4 explicit biosample label" if first.condition != MISSING else "not recovered in stage 5",
            }
        )
        for run in group.itertuples(index=False):
            run_rows.append(
                {
                    "study_id": study_id,
                    "run_accession": run.run_accession,
                    "biological_sample_id": sample_id,
                    "subject_id": run.subject_id,
                    "is_technical_replicate": "yes" if len(group) > 1 else "no",
                }
            )

    curated = pd.DataFrame(curated_rows)
    runs = pd.DataFrame(run_rows)
    validation = pd.DataFrame(validation_rows)
    meta = ROOT / "data/metadata"
    results = ROOT / "results"
    curated.to_csv(meta / "samples_curated.tsv", sep="\t", index=False)
    runs.to_csv(meta / "run_to_sample.tsv", sep="\t", index=False)
    validation.to_csv(results / "metadata_validation.tsv", sep="\t", index=False)
    print(validation.to_string(index=False))
    ant = curated[curated.study_id == "Anthony_2022"]
    print("anthony conditions", ant.condition.value_counts().to_dict())
    print("anthony missing day0 subjects", sorted(ant.loc[ant.study_day == MISSING, "subject_id"].unique()))
    print("willmann", curated.loc[curated.study_id == "Willmann_2015", ["subject_id", "sample_index", "study_day", "condition", "collection_date"]].sort_values(["subject_id", "sample_index"]).to_string(index=False))


if __name__ == "__main__":
    main()

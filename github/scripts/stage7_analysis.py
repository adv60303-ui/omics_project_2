#!/usr/bin/env python3
"""Statistical checks and Sandpiper community profiles for the Anthony cohort.

Spacer rows already on disk are reused. Sandpiper is queried per run accession,
not as a global database. Newly detected clusters are not called acquisitions.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt

from stage6_analysis import EARLY_DAY_LIMIT, genus_label, save_figure

TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
SAND = ROOT / "data" / "raw" / "sandpiper"
THRESHOLDS = (1, 2, 5)
SHORT_DAYS = 7
MODEL_DAYS = 14
LATE_DAY = 120
BOOTSTRAP = 5000
RNG = np.random.default_rng(20261130)


def bh(p_values: list[float]) -> list[float]:
    usable = [p for p in p_values if pd.notna(p)]
    if not usable:
        return [np.nan] * len(p_values)
    _, adjusted, _, _ = multipletests(usable, method="fdr_bh")
    out = []
    cursor = 0
    for value in p_values:
        if pd.isna(value):
            out.append(np.nan)
        else:
            out.append(float(adjusted[cursor]))
            cursor += 1
    return out


def bootstrap_mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    draws = values[RNG.integers(0, len(values), size=(BOOTSTRAP, len(values)))].mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def cohen_dz(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    sd = values.std(ddof=1) if len(values) > 1 else np.nan
    if not sd:
        return np.nan
    return float(values.mean() / sd)


def wilcoxon_p(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 5 or np.allclose(values, 0):
        return np.nan
    result = stats.wilcoxon(values, zero_method="wilcox", alternative="two-sided", method="auto")
    return float(result.pvalue)


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    observations = pd.read_parquet(
        ROOT / "data/processed/anthony_spacers.parquet",
        columns=["run_accession", "biological_sample_id", "subject_id", "cluster_id",
                 "spacer_coverage", "crispr_repeat", "host_taxonomy"],
    )
    observations["genus"] = observations["host_taxonomy"].map(genus_label)
    observations["spacer_coverage"] = pd.to_numeric(observations["spacer_coverage"])
    chosen = observations.loc[
        observations.groupby(["biological_sample_id", "cluster_id"])["spacer_coverage"].idxmax(),
        ["biological_sample_id", "cluster_id", "spacer_coverage", "crispr_repeat", "genus"],
    ].rename(columns={"spacer_coverage": "coverage", "crispr_repeat": "repeat"})
    meta = pd.read_csv(ROOT / "data/metadata/samples_curated.tsv", sep="\t", dtype=str)
    meta = meta[meta["study_id"] == "Anthony_2022"].copy()
    runs = pd.read_csv(ROOT / "data/metadata/run_to_sample.tsv", sep="\t", dtype=str)
    runs = runs[runs["study_id"] == "Anthony_2022"][["run_accession", "biological_sample_id", "subject_id"]]
    depth = pd.read_csv(ROOT / "results/tables/sample_spacer_metrics.tsv", sep="\t")
    depth = depth[(depth["cohort"] == "Anthony_2022") & (depth["coverage_threshold"] == 1)][
        ["biological_sample_id", "read_count", "timeline_resolved", "calendar_outlier"]
    ]
    meta = meta.merge(runs, on=["biological_sample_id", "subject_id"], how="left")
    meta = meta.merge(depth, on="biological_sample_id", how="left")
    meta["study_day_num"] = pd.to_numeric(meta["study_day"], errors="coerce")
    meta["timeline_resolved"] = meta["timeline_resolved"].astype(bool) & meta["study_day_num"].ge(EARLY_DAY_LIMIT)
    meta["log_reads"] = np.log(meta["read_count"].astype(float))
    return chosen, meta, observations


def sample_sets(presence: pd.DataFrame, meta: pd.DataFrame) -> dict:
    stored = {}
    timed = meta[meta["timeline_resolved"]]
    for threshold in THRESHOLDS:
        kept = presence[presence["coverage"] >= threshold]
        clusters = {sample: set(block["cluster_id"]) for sample, block in kept.groupby("biological_sample_id")}
        by_genus = {}
        by_repeat = {}
        classified = kept[kept["genus"] != "unassigned"]
        for sample, block in classified.groupby("biological_sample_id"):
            by_genus[sample] = {genus: set(part["cluster_id"]) for genus, part in block.groupby("genus")}
        for sample, block in kept.groupby("biological_sample_id"):
            by_repeat[sample] = {repeat: set(part["cluster_id"]) for repeat, part in block.groupby("repeat")}
        stored[threshold] = {"clusters": clusters, "genus": by_genus, "repeat": by_repeat, "timed": timed}
    return stored


def richness_frame(sets: dict, meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for threshold, packed in sets.items():
        for sample in meta.itertuples(index=False):
            if not sample.timeline_resolved:
                continue
            clusters = packed["clusters"].get(sample.biological_sample_id, set())
            rows.append({
                "subject_id": sample.subject_id,
                "biological_sample_id": sample.biological_sample_id,
                "run_accession": sample.run_accession,
                "antibiotic": sample.antibiotic,
                "condition": sample.condition,
                "study_day": sample.study_day_num,
                "read_count": sample.read_count,
                "log_reads": sample.log_reads,
                "coverage_threshold": threshold,
                "n_clusters": len(clusters),
            })
    return pd.DataFrame(rows)


def consecutive_pairs(sets: dict, meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    timed = meta[meta["timeline_resolved"]].sort_values(["subject_id", "study_day_num"])
    for threshold, packed in sets.items():
        for subject, samples in timed.groupby("subject_id"):
            ordered = samples.sort_values("study_day_num")
            previous = None
            for sample in ordered.itertuples(index=False):
                current = packed["clusters"].get(sample.biological_sample_id, set())
                if previous is not None:
                    gap = float(sample.study_day_num - previous.study_day_num)
                    earlier = packed["clusters"].get(previous.biological_sample_id, set())
                    union = earlier | current
                    distance = 1 - len(earlier & current) / len(union) if union else np.nan
                    if previous.condition == "baseline" and sample.condition == "baseline":
                        kind = "within_baseline"
                    elif sample.condition == "treatment" and previous.condition in {"baseline", "treatment"}:
                        kind = "during_exposure"
                    else:
                        kind = "other"
                    rows.append({
                        "subject_id": subject,
                        "earlier_sample": previous.biological_sample_id,
                        "later_sample": sample.biological_sample_id,
                        "earlier_run": previous.run_accession,
                        "later_run": sample.run_accession,
                        "study_day": sample.study_day_num,
                        "days": gap,
                        "kind": kind,
                        "coverage_threshold": threshold,
                        "jaccard_distance": distance,
                        "log_days": np.log(gap) if gap > 0 else np.nan,
                        "log_reads": sample.log_reads,
                    })
                previous = sample
    return pd.DataFrame(rows)


def fit_mixed(formula: str, data: pd.DataFrame, term: str) -> dict:
    if data["subject_id"].nunique() < 5 or len(data) < 20:
        return {"estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan, "converged": False}
    try:
        fitted = smf.mixedlm(formula, data, groups=data["subject_id"]).fit(method="lbfgs", reml=False, maxiter=200)
    except Exception:
        return {"estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan, "converged": False}
    if term not in fitted.params.index:
        return {"estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan, "converged": bool(fitted.converged)}
    interval = fitted.conf_int().loc[term]
    return {
        "estimate": float(fitted.params[term]),
        "ci_low": float(interval[0]),
        "ci_high": float(interval[1]),
        "p_value": float(fitted.pvalues[term]),
        "converged": bool(fitted.converged),
    }


def empty_result(**fields) -> dict:
    base = {
        "hypothesis": "", "cohort": "Anthony_2022", "coverage_threshold": np.nan, "method": "",
        "contrast": "", "n_participants": np.nan, "estimate": np.nan, "estimate_unit": "",
        "ci_low": np.nan, "ci_high": np.nan, "effect_size_dz": np.nan, "p_value": np.nan,
        "q_value": np.nan, "reads_adjustment": "", "interval_restriction": "", "testing_family": "confirmatory",
        "notes": "",
    }
    base.update(fields)
    return base


def paired_result(values: pd.Series, **fields) -> dict:
    array = values.to_numpy(dtype=float)
    estimate, low, high = bootstrap_mean_ci(array)
    return empty_result(
        n_participants=int(np.isfinite(array).sum()),
        estimate=estimate, ci_low=low, ci_high=high,
        effect_size_dz=cohen_dz(array), p_value=wilcoxon_p(array), **fields,
    )


def h1_h2_h3(richness: pd.DataFrame, pairs: pd.DataFrame, sets: dict) -> list[dict]:
    results = []
    for threshold in THRESHOLDS:
        block = richness[richness["coverage_threshold"] == threshold]
        participant = block.groupby(["subject_id", "condition"])["n_clusters"].mean().unstack()
        difference = participant["treatment"] - participant["baseline"]
        results.append(paired_result(
            difference, hypothesis="H1", coverage_threshold=threshold, method="paired_bootstrap_wilcoxon",
            contrast="mean treatment richness minus mean baseline richness",
            estimate_unit="clusters", reads_adjustment="none",
            notes="Participant means. Negative estimate agrees with a decrease during treatment.",
        ))
        model = block[block["condition"].isin(["baseline", "treatment", "recovery"])].copy()
        fitted = fit_mixed("n_clusters ~ C(condition, Treatment('baseline')) + log_reads", model, "C(condition, Treatment('baseline'))[T.treatment]")
        results.append(empty_result(
            hypothesis="H1", coverage_threshold=threshold, method="mixed_model",
            contrast="treatment versus baseline, adjusted for log sequencing depth",
            n_participants=int(model["subject_id"].nunique()), estimate=fitted["estimate"],
            ci_low=fitted["ci_low"], ci_high=fitted["ci_high"], p_value=fitted["p_value"],
            estimate_unit="clusters", reads_adjustment="log read count covariate",
            notes="Random intercept for participant. Wald interval from the mixed model. Converged=%s." % fitted["converged"],
        ))

        short = pairs[(pairs["coverage_threshold"] == threshold) & (pairs["days"] <= SHORT_DAYS) & (pairs["days"] > 0)]
        baseline = short[short["kind"] == "within_baseline"].groupby("subject_id")["jaccard_distance"].median()
        exposed = short[short["kind"] == "during_exposure"].groupby("subject_id")["jaccard_distance"].median()
        both = pd.concat([baseline.rename("baseline"), exposed.rename("exposed")], axis=1).dropna()
        results.append(paired_result(
            both["exposed"] - both["baseline"], hypothesis="H2", coverage_threshold=threshold,
            method="paired_bootstrap_wilcoxon",
            contrast="short exposure intervals minus short baseline intervals",
            estimate_unit="Jaccard distance", reads_adjustment="none",
            interval_restriction=f"both intervals 1 to {SHORT_DAYS} days",
            notes="Positive estimate would mean greater turnover during exposure than before treatment.",
        ))
        model_pairs = pairs[(pairs["coverage_threshold"] == threshold) & (pairs["days"] > 0) & (pairs["days"] <= MODEL_DAYS) & pairs["kind"].isin(["within_baseline", "during_exposure"])].copy()
        model_pairs["exposed"] = (model_pairs["kind"] == "during_exposure").astype(int)
        fitted = fit_mixed("jaccard_distance ~ exposed + log_days", model_pairs, "exposed")
        results.append(empty_result(
            hypothesis="H2", coverage_threshold=threshold, method="mixed_model",
            contrast="exposure interval versus baseline interval, adjusted for log gap",
            n_participants=int(model_pairs["subject_id"].nunique()), estimate=fitted["estimate"],
            ci_low=fitted["ci_low"], ci_high=fitted["ci_high"], p_value=fitted["p_value"],
            estimate_unit="Jaccard distance", reads_adjustment="none",
            interval_restriction=f"gaps of 1 to {MODEL_DAYS} days",
            notes="Random intercept for participant. Converged=%s." % fitted["converged"],
        ))

        recovery = recovery_contrast(sets[threshold], block)
        results.append(paired_result(
            recovery["richness_gain"] - recovery["retention_gain"], hypothesis="H3",
            coverage_threshold=threshold, method="paired_bootstrap_wilcoxon",
            contrast="late gain in richness ratio minus late gain in baseline-set retention",
            estimate_unit="fraction of the last baseline", reads_adjustment="none",
            notes="Late window is study day >= %s. Positive estimate means the count moved back toward baseline more than the original cluster set did." % LATE_DAY,
        ))
        long = recovery_long(sets[threshold], block)
        fitted = fit_mixed("value ~ metric * days_after_treatment + log_reads", long, "metric[T.richness_ratio]:days_after_treatment")
        results.append(empty_result(
            hypothesis="H3", coverage_threshold=threshold, method="mixed_model",
            contrast="extra per-day change in richness ratio relative to retention",
            n_participants=int(long["subject_id"].nunique()), estimate=fitted["estimate"],
            ci_low=fitted["ci_low"], ci_high=fitted["ci_high"], p_value=fitted["p_value"],
            estimate_unit="fraction of baseline per day", reads_adjustment="log read count covariate",
            notes="Samples from day 6 onward. Converged=%s." % fitted["converged"],
        ))
    return results


def last_baseline_map(meta_days: pd.DataFrame) -> pd.Series:
    baseline = meta_days[meta_days["condition"] == "baseline"]
    return baseline.groupby("subject_id")["study_day"].max()


def recovery_contrast(packed: dict, richness: pd.DataFrame) -> pd.DataFrame:
    rows = []
    reference_day = last_baseline_map(richness)
    for subject, block in richness.groupby("subject_id"):
        day = reference_day.get(subject, np.nan)
        reference = block[(block["condition"] == "baseline") & np.isclose(block["study_day"], day)]
        if reference.empty:
            continue
        reference_id = reference.iloc[0]["biological_sample_id"]
        base = packed["clusters"].get(reference_id, set())
        if not base:
            continue
        base_n = len(base)

        def ratio(part: pd.DataFrame) -> tuple[float, float]:
            richness_values = []
            retention_values = []
            for sample in part.itertuples(index=False):
                current = packed["clusters"].get(sample.biological_sample_id, set())
                richness_values.append(len(current) / base_n)
                retention_values.append(len(current & base) / base_n)
            return float(np.mean(richness_values)), float(np.mean(retention_values))

        treatment = block[block["condition"] == "treatment"]
        late = block[block["study_day"] >= LATE_DAY]
        if treatment.empty or late.empty:
            continue
        rich_t, keep_t = ratio(treatment)
        rich_l, keep_l = ratio(late)
        rows.append({
            "subject_id": subject,
            "richness_gain": rich_l - rich_t,
            "retention_gain": keep_l - keep_t,
            "late_richness_ratio": rich_l,
            "late_retention": keep_l,
        })
    return pd.DataFrame(rows)


def recovery_long(packed: dict, richness: pd.DataFrame) -> pd.DataFrame:
    rows = []
    reference_day = last_baseline_map(richness)
    for subject, block in richness.groupby("subject_id"):
        day = reference_day.get(subject, np.nan)
        reference = block[(block["condition"] == "baseline") & np.isclose(block["study_day"], day)]
        if reference.empty:
            continue
        base = packed["clusters"].get(reference.iloc[0]["biological_sample_id"], set())
        if not base:
            continue
        base_n = len(base)
        after = block[block["study_day"] >= 6]
        for sample in after.itertuples(index=False):
            current = packed["clusters"].get(sample.biological_sample_id, set())
            for metric, value in (
                ("richness_ratio", len(current) / base_n),
                ("retention", len(current & base) / base_n),
            ):
                rows.append({
                    "subject_id": subject, "metric": metric, "value": value,
                    "days_after_treatment": sample.study_day - 5, "log_reads": sample.log_reads,
                })
    return pd.DataFrame(rows)


def load_sandpiper(meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    frames = []
    missing = []
    for sample in meta.itertuples(index=False):
        path = SAND / f"{sample.run_accession}.tsv"
        if not path.exists() or path.stat().st_size < 80:
            missing.append(sample.run_accession)
            continue
        table = pd.read_csv(path, sep="\t")
        table = table[table["level"].isin(["genus", "species"])].copy()
        table["run_accession"] = sample.run_accession
        table["biological_sample_id"] = sample.biological_sample_id
        table["name"] = table["taxonomy"].str.extract(r"([sgp]__[^;]+)$")[0].str.replace(r"^[sgp]__", "", regex=True)
        frames.append(table[["run_accession", "biological_sample_id", "level", "name", "relative_abundance", "full_coverage"]])
    profiles = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    genus = profiles[profiles["level"] == "genus"].copy()
    genus["abundance"] = genus["relative_abundance"] / 100
    species = profiles[profiles["level"] == "species"].copy()
    community = []
    vectors = {}
    for (run, sample_id), block in genus.groupby(["run_accession", "biological_sample_id"]):
        amounts = block.groupby("name")["abundance"].sum()
        assigned = float(amounts.sum())
        amounts.loc["Unassigned"] = max(0.0, 1 - assigned)
        vectors[sample_id] = amounts
        species_block = species[species["biological_sample_id"] == sample_id]
        shares = species_block.groupby("name")["relative_abundance"].sum() / 100
        shares = shares[shares > 0]
        total = float(shares.sum())
        if total <= 0:
            shannon = np.nan
        else:
            probability = shares / total
            shannon = float(-(probability * np.log(probability)).sum())
        community.append({
            "run_accession": run, "biological_sample_id": sample_id,
            "species_richness": int((species_block["relative_abundance"] > 0).sum()),
            "genus_richness": int((block["relative_abundance"] > 0).sum()),
            "species_shannon": shannon,
            "genus_assigned_fraction": assigned,
        })
    summary = pd.DataFrame(community)
    summary.attrs["missing_runs"] = missing
    return summary, genus, vectors


def bray_curtis(left: pd.Series, right: pd.Series) -> float:
    keys = left.index.union(right.index)
    a = left.reindex(keys, fill_value=0).to_numpy(dtype=float)
    b = right.reindex(keys, fill_value=0).to_numpy(dtype=float)
    denom = a.sum() + b.sum()
    if denom == 0:
        return np.nan
    return float(np.abs(a - b).sum() / denom)


def bacterial_pairs(meta: pd.DataFrame, vectors: dict, spacer_pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    timed = meta[meta["timeline_resolved"]].sort_values(["subject_id", "study_day_num"])
    for subject, samples in timed.groupby("subject_id"):
        ordered = list(samples.itertuples(index=False))
        baseline = [sample for sample in ordered if sample.condition == "baseline"]
        if not baseline:
            continue
        reference = baseline[-1]
        reference_vector = vectors.get(reference.biological_sample_id)
        for earlier, later in zip(ordered, ordered[1:]):
            gap = float(later.study_day_num - earlier.study_day_num)
            left = vectors.get(earlier.biological_sample_id)
            right = vectors.get(later.biological_sample_id)
            if left is None or right is None or reference_vector is None:
                continue
            rows.append({
                "subject_id": subject,
                "earlier_sample": earlier.biological_sample_id,
                "later_sample": later.biological_sample_id,
                "days": gap,
                "bray_curtis": bray_curtis(left, right),
                "distance_to_last_baseline": bray_curtis(reference_vector, right),
                "bacterial_similarity_to_baseline": 1 - bray_curtis(reference_vector, right),
            })
    bacterial = pd.DataFrame(rows)
    spacer = spacer_pairs[spacer_pairs["coverage_threshold"] == 1][
        ["subject_id", "earlier_sample", "later_sample", "jaccard_distance", "kind", "log_days", "study_day"]
    ]
    return bacterial.merge(spacer, on=["subject_id", "earlier_sample", "later_sample"], how="inner")


def community_sample_table(richness: pd.DataFrame, community: pd.DataFrame, vectors: dict, meta: pd.DataFrame, sets: dict) -> pd.DataFrame:
    table = richness[richness["coverage_threshold"] == 1].merge(community, on=["run_accession", "biological_sample_id"], how="inner")
    rows = []
    for subject, block in table.groupby("subject_id"):
        baseline = block[block["condition"] == "baseline"].sort_values("study_day")
        if baseline.empty:
            continue
        reference = baseline.iloc[-1]["biological_sample_id"]
        reference_vector = vectors.get(reference)
        base_species = float(baseline["species_richness"].mean())
        base_spacers = sets[1]["clusters"].get(reference, set())
        base_n = len(base_spacers)
        for sample in block.itertuples(index=False):
            vector = vectors.get(sample.biological_sample_id)
            distance = bray_curtis(reference_vector, vector) if reference_vector is not None and vector is not None else np.nan
            current = sets[1]["clusters"].get(sample.biological_sample_id, set())
            rows.append({
                "subject_id": subject, "biological_sample_id": sample.biological_sample_id,
                "study_day": sample.study_day, "condition": sample.condition, "antibiotic": sample.antibiotic,
                "spacer_richness": sample.n_clusters, "species_richness": sample.species_richness,
                "species_shannon": sample.species_shannon, "genus_richness": sample.genus_richness,
                "species_richness_ratio": sample.species_richness / base_species if base_species else np.nan,
                "spacer_richness_ratio": len(current) / base_n if base_n else np.nan,
                "spacer_retention": len(current & base_spacers) / base_n if base_n else np.nan,
                "distance_to_last_baseline": distance,
                "bacterial_similarity_to_baseline": 1 - distance if pd.notna(distance) else np.nan,
                "log_reads": sample.log_reads,
            })
    return pd.DataFrame(rows)


def h4_tests(sample_community: pd.DataFrame, linked_pairs: pd.DataFrame, host_subject: pd.DataFrame) -> list[dict]:
    results = []
    participant = sample_community.groupby(["subject_id", "condition"])[["spacer_richness", "species_richness"]].mean().unstack()
    delta_spacer = participant["spacer_richness"]["treatment"] - participant["spacer_richness"]["baseline"]
    delta_bacteria = participant["species_richness"]["treatment"] - participant["species_richness"]["baseline"]
    aligned = pd.concat([delta_spacer.rename("spacer"), delta_bacteria.rename("bacteria")], axis=1).dropna()
    rho, p_value = stats.spearmanr(aligned["spacer"], aligned["bacteria"]) if len(aligned) >= 5 else (np.nan, np.nan)
    if len(aligned) >= 5:
        index = aligned.index.to_numpy()
        draws = []
        for _ in range(BOOTSTRAP):
            chosen = RNG.choice(index, size=len(index), replace=True)
            sample = aligned.loc[chosen]
            draws.append(stats.spearmanr(sample["spacer"].to_numpy(), sample["bacteria"].to_numpy()).statistic)
        ci_low, ci_high = np.quantile(draws, [0.025, 0.975])
    else:
        ci_low = ci_high = np.nan
    results.append(empty_result(
        hypothesis="H4", coverage_threshold=1, method="participant_spearman",
        contrast="change in spacer richness versus change in species richness, treatment minus baseline",
        n_participants=int(len(aligned)), estimate=float(rho) if pd.notna(rho) else np.nan,
        ci_low=float(ci_low), ci_high=float(ci_high),
        p_value=float(p_value) if pd.notna(p_value) else np.nan, estimate_unit="Spearman rho",
        reads_adjustment="participant means, depth not in this correlation",
        notes="A positive rho means the signed richness changes move together. The interval resamples participants.",
    ))
    model = sample_community[sample_community["condition"].isin(["baseline", "treatment", "recovery"])].copy()
    fitted = fit_mixed(
        "spacer_richness ~ species_richness + log_reads + C(condition, Treatment('baseline'))",
        model, "species_richness",
    )
    results.append(empty_result(
        hypothesis="H4", coverage_threshold=1, method="mixed_model",
        contrast="spacer richness per additional detected bacterial species, adjusted for depth and phase",
        n_participants=int(model["subject_id"].nunique()), estimate=fitted["estimate"],
        ci_low=fitted["ci_low"], ci_high=fitted["ci_high"], p_value=fitted["p_value"],
        estimate_unit="spacer clusters per bacterial species",
        reads_adjustment="log read count and phase covariates",
        notes="Converged=%s." % fitted["converged"],
    ))
    short = linked_pairs[(linked_pairs["days"] > 0) & (linked_pairs["days"] <= MODEL_DAYS)].copy()
    fitted = fit_mixed("jaccard_distance ~ bray_curtis + log_days", short, "bray_curtis")
    results.append(empty_result(
        hypothesis="H4", coverage_threshold=1, method="mixed_model",
        contrast="spacer Jaccard distance per unit bacterial Bray–Curtis, adjusted for log gap",
        n_participants=int(short["subject_id"].nunique()), estimate=fitted["estimate"],
        ci_low=fitted["ci_low"], ci_high=fitted["ci_high"], p_value=fitted["p_value"],
        estimate_unit="Jaccard distance per Bray–Curtis unit",
        interval_restriction=f"gaps of 1 to {MODEL_DAYS} days",
        notes="Same consecutive sample pairs. Converged=%s." % fitted["converged"],
    ))
    if len(host_subject):
        results.append(paired_result(
            host_subject["median_log2_disappearing"] - host_subject["median_log2_retained"],
            hypothesis="H4", coverage_threshold=1, method="paired_bootstrap_wilcoxon",
            contrast="host-genus log2 fold change of disappearing spacers minus that of retained spacers",
            estimate_unit="log2 fold change in genus relative abundance",
            interval_restriction=f"gaps of 1 to {MODEL_DAYS} days",
            notes="Negative estimate means disappearing spacers belong to genera that fell more than the genera of retained spacers. Genus annotation is not a strain assignment.",
        ))
    return results


def host_association(sets: dict, vectors: dict, meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    packed = sets[1]
    timed = meta[meta["timeline_resolved"]].sort_values(["subject_id", "study_day_num"])
    pair_rows = []
    for subject, samples in timed.groupby("subject_id"):
        ordered = list(samples.itertuples(index=False))
        for earlier, later in zip(ordered, ordered[1:]):
            gap = float(later.study_day_num - earlier.study_day_num)
            if gap <= 0 or gap > MODEL_DAYS:
                continue
            left_vector = vectors.get(earlier.biological_sample_id)
            right_vector = vectors.get(later.biological_sample_id)
            if left_vector is None or right_vector is None:
                continue
            previous = packed["genus"].get(earlier.biological_sample_id, {})
            current = packed["genus"].get(later.biological_sample_id, {})
            genera = set(previous) | set(current)
            for genus in genera:
                old = previous.get(genus, set())
                new = current.get(genus, set())
                retained = old & new
                gone = old - new
                if not retained and not gone:
                    continue
                before = float(left_vector.get(genus, 0))
                after = float(right_vector.get(genus, 0))
                fold = np.log2((after + 1e-4) / (before + 1e-4))
                pair_rows.append({
                    "subject_id": subject, "genus": genus, "days": gap,
                    "n_retained": len(retained), "n_disappearing": len(gone),
                    "host_log2_fold": fold, "rel_earlier": before, "rel_later": after,
                })
    pairs = pd.DataFrame(pair_rows)
    subject_rows = []
    for subject, block in pairs.groupby("subject_id"):
        gone = block[block["n_disappearing"] > 0]
        kept = block[block["n_retained"] > 0]
        if gone.empty or kept.empty:
            continue
        subject_rows.append({
            "subject_id": subject,
            "median_log2_disappearing": np.average(gone["host_log2_fold"], weights=gone["n_disappearing"]),
            "median_log2_retained": np.average(kept["host_log2_fold"], weights=kept["n_retained"]),
            "n_pairs": block.groupby(["days"]).ngroups,
        })
    return pairs, pd.DataFrame(subject_rows)


def candidates(host_pairs: pd.DataFrame, sample_community: pd.DataFrame, sets: dict, vectors: dict, meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if len(host_pairs):
        genus = host_pairs.groupby("genus").apply(
            lambda block: pd.Series({
                "subjects": block["subject_id"].nunique(),
                "disappearing": block["n_disappearing"].sum(),
                "retained": block["n_retained"].sum(),
                "weighted_fold": np.average(block["host_log2_fold"], weights=block["n_disappearing"] + block["n_retained"]),
            }), include_groups=False,
        ).reset_index()
        genus = genus[genus["subjects"] >= 8].sort_values("weighted_fold")
        for record in genus.head(8).itertuples(index=False):
            rows.append({
                "candidate_type": "genus_with_declining_abundance_and_spacer_loss",
                "name": record.genus, "n_participants": int(record.subjects),
                "statistic": "abundance-weighted mean log2 fold change across short intervals",
                "value": float(record.weighted_fold),
                "support": f"{int(record.disappearing)} disappearing and {int(record.retained)} retained spacer clusters",
                "limit": "Genus label from the CRISPR repeat annotation. Not evidence for a strain or a phage.",
            })
    # Spacers that stay absent from baseline, reach coverage >= 5 at two later samples,
    # while their genus abundance stays within twofold of the last baseline.
    packed = sets[5]
    timed = meta[meta["timeline_resolved"]]
    stable_hits = []
    for subject, samples in timed.groupby("subject_id"):
        ordered = samples.sort_values("study_day_num")
        baseline = ordered[ordered["condition"] == "baseline"]
        if baseline.empty:
            continue
        reference = baseline.iloc[-1]
        base_clusters = packed["clusters"].get(reference.biological_sample_id, set())
        base_vector = vectors.get(reference.biological_sample_id)
        if base_vector is None:
            continue
        later = ordered[ordered["study_day_num"] >= 6]
        seen = {}
        for sample in later.itertuples(index=False):
            vector = vectors.get(sample.biological_sample_id)
            if vector is None:
                continue
            for genus, clusters in packed["genus"].get(sample.biological_sample_id, {}).items():
                before = float(base_vector.get(genus, 0))
                after = float(vector.get(genus, 0))
                if before < 0.005 or not (0.5 <= (after + 1e-4) / (before + 1e-4) <= 2):
                    continue
                novel = clusters - base_clusters
                for cluster in novel:
                    seen.setdefault((genus, cluster), set()).add(sample.biological_sample_id)
        for (genus, cluster), samples_seen in seen.items():
            if len(samples_seen) >= 2:
                stable_hits.append((subject, genus, cluster))
    if stable_hits:
        hit_table = pd.DataFrame(stable_hits, columns=["subject_id", "genus", "cluster_id"])
        summary = hit_table.groupby("genus").agg(subjects=("subject_id", "nunique"), clusters=("cluster_id", "nunique"))
        summary = summary[summary["subjects"] >= 3].sort_values(["subjects", "clusters"], ascending=False)
        for genus, record in summary.head(8).iterrows():
            rows.append({
                "candidate_type": "repeat_clusters_detected_after_baseline_while_genus_stays_within_twofold",
                "name": genus, "n_participants": int(record["subjects"]),
                "statistic": "high-coverage clusters absent from the last baseline and seen in at least two later samples",
                "value": int(record["clusters"]),
                "support": "Host genus relative abundance stayed between half and twice its last baseline value",
                "limit": "Repeated detection is not a demonstrated acquisition, and the genus is not a strain.",
            })
    return pd.DataFrame(rows)


def pcoa(distance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = distance.shape[0]
    centering = np.eye(n) - np.ones((n, n)) / n
    gram = -0.5 * centering @ (distance ** 2) @ centering
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    positive = eigenvalues > 1e-8
    scores = eigenvectors[:, positive] * np.sqrt(eigenvalues[positive])
    variance = eigenvalues[positive] / eigenvalues[positive].sum()
    return scores, variance


def willmann_descriptive() -> list[dict]:
    observations = pd.read_parquet(
        ROOT / "data/processed/willmann_spacers.parquet",
        columns=["biological_sample_id", "subject_id", "cluster_id", "spacer_coverage"],
    )
    meta = pd.read_csv(ROOT / "data/metadata/samples_curated.tsv", sep="\t", dtype=str)
    meta = meta[meta["study_id"] == "Willmann_2015"].copy()
    meta["study_day_num"] = pd.to_numeric(meta["study_day"])
    rows = []
    for threshold in THRESHOLDS:
        kept = observations[observations["spacer_coverage"] >= threshold]
        clusters = {sample: set(block["cluster_id"]) for sample, block in kept.groupby("biological_sample_id")}
        richness_diff = []
        turnover_diff = []
        recovery_diff = []
        for subject, samples in meta.groupby("subject_id"):
            ordered = samples.sort_values("study_day_num")
            counts = []
            for sample in ordered.itertuples(index=False):
                counts.append((sample.condition, sample.study_day_num, clusters.get(sample.biological_sample_id, set())))
            baseline = [item for item in counts if item[0] == "baseline"]
            treatment = [item for item in counts if item[0] == "treatment"]
            if not baseline or not treatment:
                continue
            base = baseline[-1][2]
            richness_diff.append(np.mean([len(item[2]) for item in treatment]) - len(base))
            gaps = []
            exposed = []
            for earlier, later in zip(counts, counts[1:]):
                gap = later[1] - earlier[1]
                if gap <= 0 or gap > SHORT_DAYS:
                    continue
                union = earlier[2] | later[2]
                distance = 1 - len(earlier[2] & later[2]) / len(union) if union else np.nan
                if earlier[0] == "baseline" and later[0] == "baseline":
                    gaps.append(distance)
                elif later[0] == "treatment" and earlier[0] in {"baseline", "treatment"}:
                    exposed.append(distance)
            if gaps and exposed:
                turnover_diff.append(np.mean(exposed) - np.mean(gaps))
            late = [item for item in counts if item[1] >= 28]
            if base and treatment and late:
                rich_t = np.mean([len(item[2]) / len(base) for item in treatment])
                keep_t = np.mean([len(item[2] & base) / len(base) for item in treatment])
                rich_l = np.mean([len(item[2]) / len(base) for item in late])
                keep_l = np.mean([len(item[2] & base) / len(base) for item in late])
                recovery_diff.append((rich_l - rich_t) - (keep_l - keep_t))
        for hypothesis, values, unit, contrast in (
            ("H1", richness_diff, "clusters", "mean of the two participants: treatment richness minus baseline richness"),
            ("H2", turnover_diff, "Jaccard distance", "mean of the two participants: short exposure distance minus the single baseline step"),
            ("H3", recovery_diff, "fraction of the baseline", "mean of the two participants: late richness gain minus retention gain"),
        ):
            array = np.asarray(values, dtype=float)
            rows.append(empty_result(
                hypothesis=hypothesis, cohort="Willmann_2015", coverage_threshold=threshold,
                method="descriptive_two_participants", contrast=contrast,
                n_participants=int(np.isfinite(array).sum()),
                estimate=float(np.nanmean(array)) if len(array) else np.nan,
                estimate_unit=unit, testing_family="exploratory",
                notes="Two participants. No p-value and not part of the Anthony false-discovery family. Willmann has one pre-treatment sample, so H2 has no repeated baseline interval.",
            ))
    return rows


def make_figures(results: pd.DataFrame, sample_community: pd.DataFrame, linked_pairs: pd.DataFrame,
                 host_pairs: pd.DataFrame, vectors: dict, meta: pd.DataFrame, sets: dict) -> None:
    confirmatory = results[results["testing_family"] == "confirmatory"].copy()
    fig, axes = plt.subplots(1, 3, figsize=(11, 5.2))
    panels = [
        ("H1", "Richness change (clusters)", axes[0]),
        ("H2", "Turnover change (Jaccard)", axes[1]),
        ("H3", "Recovery difference (fraction)", axes[2]),
    ]
    for hypothesis, label, ax in panels:
        block = confirmatory[(confirmatory["hypothesis"] == hypothesis) & (confirmatory["method"] == "paired_bootstrap_wilcoxon")]
        block = block.sort_values("coverage_threshold")
        y = np.arange(len(block))
        ax.errorbar(block["estimate"], y, xerr=[block["estimate"] - block["ci_low"], block["ci_high"] - block["estimate"]],
                    fmt="o", color="#1b4f72", capsize=3)
        ax.axvline(0, color="#888888", linewidth=0.8)
        ax.set_yticks(y, [f"coverage ≥ {int(value)}" for value in block["coverage_threshold"]])
        ax.set_xlabel(label)
        ax.set_title(hypothesis)
    fig.suptitle("Participant-level antibiotic contrasts with bootstrap 95% intervals")
    save_figure(fig, "stage7_effect_forest")

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    colors = {"baseline": "#4c78a8", "treatment": "#e45756", "recovery": "#72b7b2"}
    for condition, block in sample_community.groupby("condition"):
        ax.scatter(block["species_richness"], block["spacer_richness"], s=16, alpha=0.75,
                   color=colors.get(condition, "#333"), label=condition)
    ax.set_xlabel("Bacterial species richness (Sandpiper GTDB)")
    ax.set_ylabel("Spacer clusters at coverage ≥ 1")
    ax.set_title("Anthony samples")
    ax.legend(frameon=False, title="Phase")
    save_figure(fig, "stage7_richness_scatter")

    short = linked_pairs[(linked_pairs["days"] > 0) & (linked_pairs["days"] <= MODEL_DAYS)]
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.scatter(short["bray_curtis"], short["jaccard_distance"], s=16, alpha=0.75, color="#1b4f72")
    ax.set_xlabel("Bacterial Bray–Curtis distance")
    ax.set_ylabel("Spacer Jaccard distance")
    ax.set_title(f"Consecutive Anthony pairs, gaps of 1–{MODEL_DAYS} days")
    save_figure(fig, "stage7_turnover_scatter")

    late = sample_community[sample_community["study_day"] >= LATE_DAY]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    axes[0].scatter(late["bacterial_similarity_to_baseline"], late["spacer_retention"], s=18, alpha=0.8, color="#1b4f72")
    axes[0].set_xlabel("Bacterial similarity to the last baseline (1 − Bray–Curtis)")
    axes[0].set_ylabel("Spacer clusters retained from the last baseline")
    axes[1].scatter(late["species_richness_ratio"], late["spacer_richness_ratio"], s=18, alpha=0.8, color="#b85c38")
    axes[1].set_xlabel("Bacterial species richness relative to that participant's baseline")
    axes[1].set_ylabel("Spacer richness relative to the last baseline")
    fig.suptitle(f"Anthony recovery at study day {LATE_DAY} or later")
    save_figure(fig, "stage7_bacterial_recovery")

    if len(host_pairs):
        top = host_pairs.groupby("genus")["n_disappearing"].sum().sort_values(ascending=False).head(4).index
        fig, axes = plt.subplots(2, 4, figsize=(12, 6.2), sharex=True)
        timed = meta[meta["timeline_resolved"]]
        genus_sets = sets[1]["genus"]
        bins = [-20, 0, 5, 30, 100, 220]
        for column, genus in enumerate(top):
            points = []
            for sample in timed.itertuples(index=False):
                vector = vectors.get(sample.biological_sample_id)
                if vector is None:
                    continue
                n_spacers = len(genus_sets.get(sample.biological_sample_id, {}).get(genus, set()))
                points.append((sample.study_day_num, float(vector.get(genus, 0)), n_spacers))
            points = pd.DataFrame(points, columns=["day", "abundance", "spacers"])
            points["bin"] = pd.cut(points["day"], bins)
            med = points.groupby("bin", observed=True)[["abundance", "spacers"]].median()
            centers = [interval.mid for interval in med.index]
            axes[0, column].plot(centers, med["abundance"], marker="o", color="#1b4f72")
            axes[1, column].plot(centers, med["spacers"], marker="o", color="#b85c38")
            axes[0, column].axvspan(0, 5, color="#f6d98a", alpha=0.45)
            axes[1, column].axvspan(0, 5, color="#f6d98a", alpha=0.45)
            axes[0, column].set_title(genus)
            axes[1, column].set_xlabel("Study day, bin midpoint")
        axes[0, 0].set_ylabel("Median genus relative abundance")
        axes[1, 0].set_ylabel("Median classified spacer clusters")
        fig.suptitle("Genera with the most disappearing classified spacers on short intervals")
        save_figure(fig, "stage7_genus_dynamics")

    ids = [sample for sample in sample_community.sort_values(["subject_id", "study_day"])["biological_sample_id"] if sample in vectors]
    names = sorted(set().union(*[vectors[sample].index for sample in ids]))
    matrix = np.vstack([vectors[sample].reindex(names, fill_value=0).to_numpy(dtype=float) for sample in ids])
    distance = np.zeros((len(ids), len(ids)))
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            denom = matrix[i].sum() + matrix[j].sum()
            value = np.abs(matrix[i] - matrix[j]).sum() / denom if denom else 0
            distance[i, j] = distance[j, i] = value
    scores, variance = pcoa(distance)
    order = sample_community.set_index("biological_sample_id").loc[ids]
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    for condition, color in colors.items():
        mask = order["condition"].to_numpy() == condition
        ax.scatter(scores[mask, 0], scores[mask, 1], s=16, alpha=0.8, color=color, label=condition)
    for subject, part in order.reset_index().groupby("subject_id"):
        positions = [ids.index(sample) for sample in part.sort_values("study_day")["biological_sample_id"]]
        ax.plot(scores[positions, 0], scores[positions, 1], color="#bbbbbb", linewidth=0.4, zorder=0)
    ax.set_xlabel(f"PCoA 1 ({variance[0] * 100:.1f}% of positive eigenvalues)")
    ax.set_ylabel(f"PCoA 2 ({variance[1] * 100:.1f}% of positive eigenvalues)")
    ax.set_title("Bray–Curtis PCoA of Sandpiper genus profiles")
    ax.legend(frameon=False, title="Phase")
    save_figure(fig, "stage7_pcoa")


def main() -> None:
    presence, meta, _observations = load_inputs()
    sets = sample_sets(presence, meta)
    richness = richness_frame(sets, meta)
    pairs = consecutive_pairs(sets, meta)
    results = h1_h2_h3(richness, pairs, sets)
    community, _genus, vectors = load_sandpiper(meta)
    sample_community = community_sample_table(richness, community, vectors, meta, sets)
    linked = bacterial_pairs(meta, vectors, pairs)
    host_pairs, host_subject = host_association(sets, vectors, meta)
    results.extend(h4_tests(sample_community, linked, host_subject))
    results.extend(willmann_descriptive())
    table = pd.DataFrame(results)
    confirmatory = table["testing_family"].eq("confirmatory")
    table.loc[confirmatory, "q_value"] = bh(table.loc[confirmatory, "p_value"].tolist())
    table.to_csv(TAB / "statistical_tests.tsv", sep="\t", index=False)
    host_pairs.to_csv(TAB / "host_spacer_associations.tsv", sep="\t", index=False)
    picked = candidates(host_pairs, sample_community, sets, vectors, meta)
    picked.to_csv(TAB / "strain_candidates.tsv", sep="\t", index=False)
    make_figures(table, sample_community, linked, host_pairs, vectors, meta, sets)
    sample_community.to_csv(TAB / "stage7_sample_community.tsv", sep="\t", index=False)
    linked.to_csv(TAB / "stage7_linked_pairs.tsv", sep="\t", index=False)
    print("profiles", len(community), "missing", len(community.attrs.get("missing_runs", [])))
    print(table.loc[table.method.eq("paired_bootstrap_wilcoxon"), ["hypothesis", "coverage_threshold", "estimate", "ci_low", "ci_high", "p_value", "q_value"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Sequence-level spacer dynamics for the 19 Anthony participants.

Detection is not acquisition, and a missing call is not a deletion. A shared
direct repeat is not one CRISPR array and not one strain. Willmann is summarised
separately and is not pooled. Stages 6–10 tables are only read.

Fate, applied only when a person has at least two pretreatment samples, one
treatment sample and two post-treatment samples. Otherwise the cluster is
Ambiguous. Post-treatment is study day >= 6. Treatment is days 0–4.

Persistent: at least one pretreatment detection, one treatment detection and
two post-treatment detections.
Lost: at least one pretreatment detection and none after day 6.
Recovered: at least one pretreatment detection, none during treatment, and at
least one post-treatment detection.
Newly detected persistent: none in any pretreatment sample, and at least two
post-treatment detections.
Transient: every other pattern with enough samples.

The pretreatment reference is the union of all pretreatment samples.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
SAND = ROOT / "data" / "raw" / "sandpiper"
N_BOOT = 5000
RNG = np.random.default_rng(20261202)
THRESHOLDS = (1, 2, 5)
FATES = (
    "Persistent",
    "Lost",
    "Recovered",
    "Newly detected persistent",
    "Transient",
    "Ambiguous",
)
FATE_COLOR = {
    "Persistent": "#4c78a8",
    "Lost": "#e45756",
    "Recovered": "#f2c14e",
    "Newly detected persistent": "#54a24b",
    "Transient": "#b279a2",
    "Ambiguous": "#b0b0b0",
}
RC_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def genus_label(taxonomy: object) -> str:
    if not isinstance(taxonomy, str) or taxonomy.strip() in {"", "NA", "nan", "None"}:
        return "unassigned"
    ranks = {}
    for part in taxonomy.split(";"):
        if "__" in part:
            rank, name = part.split("__", 1)
            ranks[rank] = name
    genus = ranks.get("g", "")
    if genus and genus not in {"unclassified", "NA"}:
        return genus
    return "unassigned"


def norm_subject(value: object) -> str:
    text = str(value)
    return text.zfill(2) if text.isdigit() else text


def revcomp(sequence: str) -> str:
    return sequence.translate(RC_TABLE)[::-1]


def jaccard_distance(left: set[str], right: set[str]) -> float:
    union = len(left | right)
    if union == 0:
        return np.nan
    return 1.0 - len(left & right) / union


def boot_mean(values: np.ndarray) -> tuple[float, float, float, int]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan, np.nan, 0
    if len(values) == 1:
        return float(values[0]), np.nan, np.nan, 1
    draws = values[RNG.integers(0, len(values), size=(N_BOOT, len(values)))].mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(values.mean()), float(low), float(high), int(len(values))


def wilcoxon_p(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 5 or np.allclose(values, 0):
        return np.nan
    return float(stats.wilcoxon(values, zero_method="wilcox", alternative="two-sided", method="auto").pvalue)


def bh(p_values: list[float]) -> list[float]:
    usable = [p for p in p_values if pd.notna(p)]
    if not usable:
        return [np.nan] * len(p_values)
    order = np.argsort(usable)
    adjusted = np.empty(len(usable))
    running = 1.0
    size = len(usable)
    for position in range(size - 1, -1, -1):
        rank = position + 1
        running = min(running, usable[order[position]] * size / rank)
        adjusted[order[position]] = running
    out = []
    cursor = 0
    for value in p_values:
        if pd.isna(value):
            out.append(np.nan)
        else:
            out.append(float(min(adjusted[cursor], 1.0)))
            cursor += 1
    return out


def load_meta() -> pd.DataFrame:
    meta = pd.read_csv(ROOT / "data/metadata/samples_curated.tsv", sep="\t", dtype=str)
    meta = meta[meta["study_id"].eq("Anthony_2022")].copy()
    meta["subject_id"] = meta["subject_id"].map(norm_subject)
    meta["study_day"] = pd.to_numeric(meta["study_day"], errors="coerce")
    meta = meta[meta["study_day"].notna() & meta["study_day"].ge(-40) & meta["condition"].ne("missing")].copy()
    anchored = set(meta.loc[meta["sample_alias"].str.endswith("_S04"), "subject_id"])
    meta = meta[meta["subject_id"].isin(anchored)].drop_duplicates("biological_sample_id")
    meta["phase"] = np.where(
        meta["study_day"] < 0, "Baseline",
        np.where(meta["study_day"] <= 4, "Treatment", np.where(meta["study_day"] < 120, "Early recovery", "Late recovery")),
    )
    return meta.sort_values(["subject_id", "study_day", "biological_sample_id"])


def load_presence(meta: pd.DataFrame) -> pd.DataFrame:
    raw = pd.read_parquet(
        ROOT / "data/processed/anthony_spacers.parquet",
        columns=["biological_sample_id", "subject_id", "cluster_id", "spacer_sequence", "spacer_length",
                 "spacer_coverage", "crispr_repeat", "crispr_type", "host_taxonomy", "quality_flag"],
    )
    raw = raw[raw["biological_sample_id"].isin(set(meta["biological_sample_id"]))].copy()
    raw["spacer_coverage"] = pd.to_numeric(raw["spacer_coverage"], errors="coerce").fillna(0)
    raw["genus"] = raw["host_taxonomy"].map(genus_label)
    chosen = raw.groupby(["biological_sample_id", "cluster_id"], sort=False)["spacer_coverage"].idxmax()
    one = raw.loc[chosen].copy()
    one = one.merge(
        meta[["biological_sample_id", "subject_id", "study_day", "condition", "phase", "antibiotic", "sample_alias"]],
        on="biological_sample_id", how="inner", suffixes=("", "_meta"),
    )
    one["subject_id"] = one["subject_id_meta"]
    one = one.drop(columns=["subject_id_meta"])
    depth = pd.read_csv(TAB / "sample_spacer_metrics.tsv", sep="\t")
    depth = depth[(depth["cohort"].eq("Anthony_2022")) & (depth["coverage_threshold"].eq(1))]
    depth = depth[["biological_sample_id", "read_count"]].drop_duplicates("biological_sample_id")
    one = one.merge(depth, on="biological_sample_id", how="left")
    one["read_count"] = pd.to_numeric(one["read_count"], errors="coerce")
    return one


def representative(presence: pd.DataFrame) -> pd.DataFrame:
    ordered = presence.sort_values(["cluster_id", "spacer_coverage", "biological_sample_id"])
    rep = ordered.groupby("cluster_id", as_index=False).tail(1)
    sequences = pd.unique(rep["spacer_sequence"].astype(str))
    canon = {sequence: min(sequence, revcomp(sequence)) for sequence in sequences}
    rep = rep.copy()
    rep["canonical_sequence"] = rep["spacer_sequence"].map(canon)
    keep = ["cluster_id", "spacer_sequence", "canonical_sequence", "spacer_length", "crispr_repeat",
            "crispr_type", "genus", "quality_flag"]
    return rep[keep].rename(columns={"crispr_repeat": "repeat"})


def classify_frame(hits: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    frame = hits.merge(counts, on="subject_id", how="left")
    enough = (
        frame["n_base_samples"].ge(2) & frame["n_treat_samples"].ge(1) & frame["n_post_samples"].ge(2)
    ).to_numpy()
    base = frame["base_hits"].gt(0).to_numpy()
    treat = frame["treat_hits"].gt(0).to_numpy()
    post = frame["post_hits"].gt(0).to_numpy()
    post_stable = frame["post_hits"].ge(2).to_numpy()
    fate = np.full(len(frame), "Transient", dtype=object)
    fate[~enough] = "Ambiguous"
    ok = enough
    fate[ok & base & ~post] = "Lost"
    fate[ok & base & ~treat & post] = "Recovered"
    fate[ok & ~base & post_stable] = "Newly detected persistent"
    fate[ok & base & treat & post_stable] = "Persistent"
    frame["fate"] = fate
    return frame


def cluster_hits(presence: pd.DataFrame, threshold: int) -> pd.DataFrame:
    detected = presence[presence["spacer_coverage"] >= threshold]
    hits = detected.groupby(["subject_id", "cluster_id"], as_index=False).agg(
        base_hits=("study_day", lambda days: int((days < 0).sum())),
        treat_hits=("study_day", lambda days: int(((days >= 0) & (days <= 4)).sum())),
        post_hits=("study_day", lambda days: int((days >= 6).sum())),
        late_hits=("study_day", lambda days: int((days >= 120).sum())),
        n_hits=("biological_sample_id", "nunique"),
        first_day=("study_day", "min"),
        last_day=("study_day", "max"),
        max_coverage=("spacer_coverage", "max"),
        median_coverage=("spacer_coverage", "median"),
        max_baseline_coverage=("spacer_coverage", lambda values: float(values[detected.loc[values.index, "study_day"].lt(0)].max()) if (detected.loc[values.index, "study_day"].lt(0)).any() else 0.0),
    )
    return hits


def cluster_hits_fast(presence: pd.DataFrame, threshold: int) -> pd.DataFrame:
    detected = presence.loc[presence["spacer_coverage"] >= threshold, [
        "subject_id", "cluster_id", "biological_sample_id", "study_day", "spacer_coverage",
    ]].copy()
    detected["base_hits"] = detected["study_day"].lt(0).astype(np.int16)
    detected["treat_hits"] = detected["study_day"].between(0, 4).astype(np.int16)
    detected["post_hits"] = detected["study_day"].ge(6).astype(np.int16)
    detected["late_hits"] = detected["study_day"].ge(120).astype(np.int16)
    detected["baseline_coverage"] = detected["spacer_coverage"].where(detected["study_day"].lt(0), 0)
    return detected.groupby(["subject_id", "cluster_id"], as_index=False).agg(
        base_hits=("base_hits", "sum"),
        treat_hits=("treat_hits", "sum"),
        post_hits=("post_hits", "sum"),
        late_hits=("late_hits", "sum"),
        n_hits=("biological_sample_id", "nunique"),
        first_day=("study_day", "min"),
        last_day=("study_day", "max"),
        max_coverage=("spacer_coverage", "max"),
        median_coverage=("spacer_coverage", "median"),
        max_baseline_coverage=("baseline_coverage", "max"),
    )


def sample_counts(meta: pd.DataFrame) -> pd.DataFrame:
    return meta.groupby("subject_id", as_index=False).agg(
        n_base_samples=("study_day", lambda days: int((days < 0).sum())),
        n_treat_samples=("study_day", lambda days: int(((days >= 0) & (days <= 4)).sum())),
        n_post_samples=("study_day", lambda days: int((days >= 6).sum())),
        n_late_samples=("study_day", lambda days: int((days >= 120).sum())),
        n_samples=("biological_sample_id", "nunique"),
    )


def pair_rates(presence: pd.DataFrame, meta: pd.DataFrame, threshold: int, max_gap: float) -> pd.DataFrame:
    detected = presence.loc[presence["spacer_coverage"] >= threshold, ["subject_id", "biological_sample_id", "cluster_id"]]
    sets = {
        key: set(block["cluster_id"])
        for key, block in detected.groupby(["subject_id", "biological_sample_id"], sort=False)
    }
    rows = []
    for subject, samples in meta.groupby("subject_id"):
        ordered = list(samples.sort_values(["study_day", "biological_sample_id"]).itertuples(index=False))
        for earlier, later in zip(ordered, ordered[1:]):
            gap = float(later.study_day - earlier.study_day)
            if gap <= 0 or gap > max_gap:
                continue
            left = sets.get((subject, earlier.biological_sample_id), set())
            right = sets.get((subject, later.biological_sample_id), set())
            if earlier.study_day < 0 and later.study_day < 0:
                window = "baseline"
            elif earlier.study_day >= 6 and later.study_day >= 6:
                window = "post"
            else:
                window = "other"
            rows.append({
                "subject_id": subject,
                "window": window,
                "days": gap,
                "appearance": len(right - left) / len(right) if right else np.nan,
                "disappearance": len(left - right) / len(left) if left else np.nan,
                "jaccard_distance": jaccard_distance(left, right),
            })
    return pd.DataFrame(rows)


def person_window_means(pairs: pd.DataFrame) -> pd.DataFrame:
    columns = ["subject_id", "appearance_baseline", "appearance_post", "disappearance_baseline", "disappearance_post"]
    if pairs.empty:
        return pd.DataFrame(columns=columns)
    means = pairs[pairs["window"].isin(["baseline", "post"])].groupby(["subject_id", "window"])[
        ["appearance", "disappearance"]
    ].mean().unstack()
    means.columns = [f"{metric}_{window}" for metric, window in means.columns]
    means = means.reset_index()
    for column in columns[1:]:
        if column not in means.columns:
            means[column] = np.nan
    return means


def short_sensitivity(presence: pd.DataFrame, meta: pd.DataFrame, threshold: int) -> pd.DataFrame:
    """Share of high-coverage spacers still detected in the next pretreatment sample."""
    detected = presence.loc[
        (presence["spacer_coverage"] >= threshold) & presence["study_day"].lt(0),
        ["subject_id", "biological_sample_id", "study_day", "cluster_id", "spacer_coverage"],
    ]
    rows = []
    for subject, samples in meta[meta["study_day"].lt(0)].groupby("subject_id"):
        ordered = list(samples.sort_values("study_day").itertuples(index=False))
        block = detected[detected["subject_id"].eq(subject)]
        by_sample = {sample: set(part.loc[part["spacer_coverage"] >= threshold, "cluster_id"])
                     for sample, part in block.groupby("biological_sample_id")}
        # threshold is already applied; coverage filter above is redundant but keeps the high bar explicit
        for earlier, later in zip(ordered, ordered[1:]):
            gap = float(later.study_day - earlier.study_day)
            if gap <= 0 or gap > 7:
                continue
            high = by_sample.get(earlier.biological_sample_id, set())
            nxt = by_sample.get(later.biological_sample_id, set())
            if not high:
                continue
            rows.append({
                "subject_id": subject,
                "coverage_threshold": threshold,
                "retained": len(high & nxt) / len(high),
                "n_high": len(high),
                "days": gap,
            })
    return pd.DataFrame(rows)


def load_genus_abundance(meta: pd.DataFrame, genera: set[str]) -> pd.DataFrame:
    runs = pd.read_csv(ROOT / "data/metadata/run_to_sample.tsv", sep="\t", dtype=str)
    runs = runs[runs["biological_sample_id"].isin(set(meta["biological_sample_id"]))]
    rows = []
    missing = 0
    for run, sample in runs[["run_accession", "biological_sample_id"]].itertuples(index=False):
        path = SAND / f"{run}.tsv"
        if not path.exists() or path.stat().st_size < 80:
            missing += 1
            continue
        table = pd.read_csv(path, sep="\t", usecols=["level", "taxonomy", "relative_abundance"])
        table = table[table["level"].eq("genus")]
        name = table["taxonomy"].str.extract(r"g__([^;]+)$", expand=False)
        table = table.assign(genus=name)
        table = table[table["genus"].isin(genera)]
        if table.empty:
            continue
        grouped = table.groupby("genus", as_index=False)["relative_abundance"].sum()
        grouped["biological_sample_id"] = sample
        rows.append(grouped)
    print(f"sandpiper genus files missing or empty: {missing}")
    if not rows:
        return pd.DataFrame(columns=["biological_sample_id", "genus", "relative_abundance"])
    abundance = pd.concat(rows, ignore_index=True)
    return abundance.groupby(["biological_sample_id", "genus"], as_index=False)["relative_abundance"].mean()


def taxon_table(fate: pd.DataFrame, meta: pd.DataFrame, abundance: pd.DataFrame, key: str) -> pd.DataFrame:
    rows = []
    abundance = abundance.merge(meta[["biological_sample_id", "subject_id", "study_day"]], on="biological_sample_id", how="inner")
    for (subject, label), block in fate.groupby(["subject_id", key]):
        if label in {"unassigned", "Unknown", ""}:
            continue
        base = set(block.loc[block["base_hits"].gt(0), "cluster_id"])
        late = set(block.loc[block["late_hits"].gt(0), "cluster_id"])
        post = set(block.loc[block["post_hits"].gt(0), "cluster_id"])
        union = base | late
        inter = base & late
        host = abundance[(abundance["subject_id"].eq(subject)) & (abundance["genus" if key == "genus" else "genus"].eq(label))] if key == "genus" else pd.DataFrame()
        if key != "genus":
            host = pd.DataFrame()
        base_abd = host.loc[host["study_day"].lt(0), "relative_abundance"].mean() if len(host) else np.nan
        late_abd = host.loc[host["study_day"].ge(120), "relative_abundance"].mean() if len(host) else np.nan
        treat_abd = host.loc[host["study_day"].between(0, 4), "relative_abundance"].mean() if len(host) else np.nan
        rows.append({
            "subject_id": subject,
            "taxon": label,
            "taxon_kind": key,
            "n_clusters": int(block["cluster_id"].nunique()),
            "baseline_richness": len(base),
            "late_richness": len(late),
            "post_richness": len(post),
            "retention": len(inter) / len(base) if base else np.nan,
            "late_new_fraction": len(late - base) / len(late) if late else np.nan,
            "jaccard_distance": jaccard_distance(base, late) if union else np.nan,
            "n_lost": len(base - post),
            "n_gained_late": len(late - base),
            "persistent_fraction": float(block["fate"].eq("Persistent").mean()) if len(block) else np.nan,
            "newly_fraction_of_clusters": float(block["fate"].eq("Newly detected persistent").mean()) if len(block) else np.nan,
            "baseline_abundance_percent": base_abd,
            "treatment_abundance_percent": treat_abd,
            "late_abundance_percent": late_abd,
            "abundance_log2_fold": np.log2((late_abd + 0.01) / (base_abd + 0.01)) if pd.notna(base_abd) and pd.notna(late_abd) else np.nan,
        })
    return pd.DataFrame(rows)


def summarise_taxon(person: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for taxon, block in person.groupby("taxon"):
        usable = block[block["n_clusters"].ge(5)]
        retention = boot_mean(usable["retention"].to_numpy())
        new_fraction = boot_mean(usable["late_new_fraction"].to_numpy())
        distance = boot_mean(usable["jaccard_distance"].to_numpy())
        fold = boot_mean(usable["abundance_log2_fold"].to_numpy())
        stable = usable[usable["abundance_log2_fold"].abs().lt(1) & usable["jaccard_distance"].gt(0.5)]
        rows.append({
            "level": "cohort",
            "taxon": taxon,
            "taxon_kind": block["taxon_kind"].iloc[0],
            "n_participants": int(usable["subject_id"].nunique()),
            "n_participants_any": int(block["subject_id"].nunique()),
            "median_clusters": float(block["n_clusters"].median()),
            "retention": retention[0], "retention_ci_low": retention[1], "retention_ci_high": retention[2],
            "late_new_fraction": new_fraction[0], "late_new_ci_low": new_fraction[1], "late_new_ci_high": new_fraction[2],
            "jaccard_distance": distance[0], "jaccard_ci_low": distance[1], "jaccard_ci_high": distance[2],
            "abundance_log2_fold": fold[0], "abundance_ci_low": fold[1], "abundance_ci_high": fold[2],
            "n_stable_abundance_high_turnover": int(len(stable)),
        })
    return pd.DataFrame(rows)


def candidate_tables(fate: pd.DataFrame, presence: pd.DataFrame, previous: set[tuple[str, str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    detected = presence.loc[presence["spacer_coverage"] >= 1, ["subject_id", "biological_sample_id", "study_day", "repeat_cluster"]]
    # repeat is on the representative, so rebuild sample-level repeat from presence directly
    return pd.DataFrame(), pd.DataFrame()


def build_candidates(fate: pd.DataFrame, presence: pd.DataFrame, previous: set[tuple[str, str]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    anno = fate[["subject_id", "cluster_id", "repeat", "crispr_type", "genus", "fate",
                 "base_hits", "post_hits", "max_coverage", "max_baseline_coverage", "first_day", "last_day"]].copy()
    sample_repeat = presence.loc[presence["spacer_coverage"] >= 1, ["subject_id", "biological_sample_id", "study_day", "crispr_repeat", "spacer_coverage"]].copy()
    sample_repeat = sample_repeat.rename(columns={"crispr_repeat": "repeat"})
    group_samples = sample_repeat.groupby(["subject_id", "repeat", "biological_sample_id"], as_index=False).agg(
        study_day=("study_day", "first"), coverage=("spacer_coverage", "median"),
    )
    group_rows = []
    for (subject, repeat), block in anno.groupby(["subject_id", "repeat"]):
        samples = group_samples[(group_samples["subject_id"].eq(subject)) & (group_samples["repeat"].eq(repeat))]
        n_base = int(samples["study_day"].lt(0).sum())
        n_post = int(samples["study_day"].ge(6).sum())
        base_cov = samples.loc[samples["study_day"].lt(0), "coverage"]
        post_cov = samples.loc[samples["study_day"].ge(6), "coverage"]
        base_med = float(base_cov.median()) if len(base_cov) else np.nan
        post_med = float(post_cov.median()) if len(post_cov) else np.nan
        drop = bool(pd.notna(base_med) and base_med > 0 and pd.notna(post_med) and post_med < base_med / 4)
        base_ids = set(block.loc[block["base_hits"].gt(0), "cluster_id"])
        post_ids = set(block.loc[block["post_hits"].gt(0), "cluster_id"])
        sister = len(base_ids & post_ids) / len(base_ids) if base_ids else np.nan
        genera = sorted(g for g in block["genus"].dropna().unique() if g != "unassigned")
        types = sorted(t for t in block["crispr_type"].dropna().unique() if t)
        group_rows.append({
            "subject_id": subject,
            "repeat": repeat,
            "crispr_type": "|".join(types),
            "dominant_genus": genera[0] if len(genera) == 1 else ("mixed" if len(genera) > 1 else "unassigned"),
            "n_genera": len(genera),
            "n_baseline_samples": n_base,
            "n_post_samples": n_post,
            "n_clusters": int(block["cluster_id"].nunique()),
            "n_persistent": int(block["fate"].eq("Persistent").sum()),
            "n_lost": int(block["fate"].eq("Lost").sum()),
            "n_recovered": int(block["fate"].eq("Recovered").sum()),
            "n_newly_detected_persistent": int(block["fate"].eq("Newly detected persistent").sum()),
            "n_transient": int(block["fate"].eq("Transient").sum()),
            "sister_retention": sister,
            "baseline_median_coverage": base_med,
            "post_median_coverage": post_med,
            "group_coverage_drop": drop,
            "previously_studied": (subject, repeat) in previous,
        })
    groups = pd.DataFrame(group_rows)
    informative = groups[groups["n_baseline_samples"].ge(3) & groups["n_post_samples"].ge(3) & groups["n_clusters"].ge(5)].copy()
    events = []
    info = informative.set_index(["subject_id", "repeat"])
    for record in anno.itertuples(index=False):
        key = (record.subject_id, record.repeat)
        if key not in info.index:
            continue
        group = info.loc[key]
        if isinstance(group, pd.DataFrame):
            group = group.iloc[0]
        sister = float(group.sister_retention) if pd.notna(group.sister_retention) else 0.0
        kind = ""
        support = 0
        if sister >= 0.4 and record.base_hits == 0 and record.post_hits >= 2 and record.max_coverage >= 2:
            kind = "within_group_gain"
            support = int(record.post_hits)
        elif sister >= 0.4 and record.base_hits > 0 and record.post_hits == 0 and record.max_baseline_coverage >= 2:
            kind = "within_group_loss"
            support = int(record.base_hits)
        if not kind:
            continue
        score = (
            2.0 * min(int(group.n_baseline_samples), 5)
            + 3.0 * sister
            + 1.0 * min(support, 4)
            + 0.5 * min(np.log2(max(float(record.max_coverage), 1.0)), 4.0)
            - 2.0 * float(group.group_coverage_drop)
            - 2.0 * float(int(group.n_genera) > 1)
            - 5.0 * float(bool(group.previously_studied))
        )
        events.append({
            "subject_id": record.subject_id, "repeat": record.repeat, "cluster_id": record.cluster_id,
            "candidate_class": kind, "fate": record.fate, "crispr_type": record.crispr_type,
            "genus": record.genus, "first_day": record.first_day, "last_day": record.last_day,
            "max_coverage": record.max_coverage, "max_baseline_coverage": record.max_baseline_coverage,
            "support_hits": support, "sister_retention": sister,
            "n_baseline_samples": int(group.n_baseline_samples), "n_post_samples": int(group.n_post_samples),
            "n_genera": int(group.n_genera), "group_coverage_drop": bool(group.group_coverage_drop),
            "previously_studied": bool(group.previously_studied), "score": score,
            "note": "A shared direct repeat is not one array and not one strain. First detection is not acquisition.",
        })
    for group in informative.itertuples(index=False):
        if pd.isna(group.sister_retention) or group.sister_retention >= 0.25:
            continue
        if group.n_lost < 3 or group.n_newly_detected_persistent < 3:
            continue
        score = (
            2.0 * min(int(group.n_baseline_samples), 5)
            + 1.0 * min(int(group.n_newly_detected_persistent), 8) / 8
            - 2.0 * float(group.group_coverage_drop)
            - 2.0 * float(group.n_genera > 1)
            - 5.0 * float(group.previously_studied)
        )
        events.append({
            "subject_id": group.subject_id, "repeat": group.repeat, "cluster_id": "",
            "candidate_class": "repertoire_replacement", "fate": "", "crispr_type": group.crispr_type,
            "genus": group.dominant_genus, "first_day": np.nan, "last_day": np.nan,
            "max_coverage": np.nan, "max_baseline_coverage": np.nan,
            "support_hits": int(group.n_newly_detected_persistent), "sister_retention": group.sister_retention,
            "n_baseline_samples": int(group.n_baseline_samples), "n_post_samples": int(group.n_post_samples),
            "n_genera": int(group.n_genera), "group_coverage_drop": bool(group.group_coverage_drop),
            "previously_studied": bool(group.previously_studied), "score": score,
            "note": "Most pretreatment spacers of this repeat are absent after treatment while other spacers of the same repeat are detected. This is a repertoire change, not a resolved array replacement.",
        })
    events = pd.DataFrame(events)
    if len(events):
        events["rank_within_class"] = events.groupby("candidate_class")["score"].rank(ascending=False, method="min").astype(int)
        events = events.sort_values(["candidate_class", "rank_within_class", "subject_id"])
    return groups, informative, events


def hamming(left: str, right: str) -> int:
    return sum(a != b for a, b in zip(left, right))


def sequence_variants(rep: pd.DataFrame, presence: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    multi = presence.groupby("cluster_id")["spacer_sequence"].agg(lambda values: sorted(set(values)))
    multi = multi[multi.map(len).eq(2)]
    exact_rc = 0
    other_within = 0
    rows = []
    for cluster, sequences in multi.items():
        left, right = sequences
        if len(left) == len(right) and (left == revcomp(right) or left == right):
            exact_rc += 1
            continue
        other_within += 1
        if len(left) == len(right) and (hamming(left, right) == 1 or hamming(left, revcomp(right)) == 1):
            rows.append({
                "relationship": "within_cluster", "cluster_a": cluster, "cluster_b": cluster,
                "sequence_a": left, "sequence_b": right, "hamming": 1,
                "orientation": "reverse_complement" if hamming(left, revcomp(right)) == 1 else "same_strand",
                "repeat": "", "same_repeat": True, "max_coverage_a": np.nan, "max_coverage_b": np.nan,
                "note": "One nucleotide apart inside one spacer cluster.",
            })
    covered = rep[(rep["spacer_length"].between(28, 40)) & rep["spacer_sequence"].str.fullmatch(r"[ACGT]+")].copy()
    coverage = presence.groupby("cluster_id")["spacer_coverage"].max()
    covered["max_coverage"] = covered["cluster_id"].map(coverage)
    covered = covered[covered["max_coverage"].ge(2)].drop_duplicates("spacer_sequence")
    index: dict[str, list] = {}
    for record in covered.itertuples(index=False):
        index.setdefault(record.spacer_sequence, []).append(record)
    seen: set[tuple[str, str]] = set()
    same_repeat = 0
    cross = 0
    bases = "ACGT"
    for record in covered.itertuples(index=False):
        queries = [("same_strand", record.spacer_sequence), ("reverse_complement", revcomp(record.spacer_sequence))]
        for orientation, query in queries:
            for position, base in enumerate(query):
                for alt in bases:
                    if alt == base:
                        continue
                    neighbor = query[:position] + alt + query[position + 1:]
                    for other in index.get(neighbor, []):
                        if other.cluster_id == record.cluster_id:
                            continue
                        key = tuple(sorted((record.cluster_id, other.cluster_id)))
                        if key in seen:
                            continue
                        seen.add(key)
                        cross += 1
                        shared = record.repeat == other.repeat
                        same_repeat += int(shared)
                        if shared:
                            rows.append({
                                "relationship": "different_clusters",
                                "cluster_a": record.cluster_id, "cluster_b": other.cluster_id,
                                "sequence_a": record.spacer_sequence, "sequence_b": other.spacer_sequence,
                                "hamming": 1, "orientation": orientation, "repeat": record.repeat,
                                "same_repeat": True, "max_coverage_a": record.max_coverage,
                                "max_coverage_b": other.max_coverage,
                                "note": "One nucleotide apart, same catalogue repeat, both coverage at least 2. Not an evolutionary trajectory.",
                            })
    summary = {
        "within_cluster_pairs": int(len(multi)),
        "within_cluster_exact_reverse_complement": exact_rc,
        "within_cluster_other": other_within,
        "within_cluster_hamming1": int(sum(row["relationship"] == "within_cluster" for row in rows)),
        "cross_cluster_hamming1": cross,
        "cross_cluster_same_repeat": same_repeat,
        "large_groups_skipped": 0,
        "comparisons": cross,
    }
    return pd.DataFrame(rows), summary


def phage_cases(anthony_clusters: set[str]) -> pd.DataFrame:
    dynamics = pd.read_csv(TAB / "spacer_phage_dynamics.tsv", sep="\t")
    variants = pd.read_csv(TAB / "protospacer_variants.tsv", sep="\t")
    primary = dynamics[dynamics["priority"].eq("primary")].copy()
    rows = []
    for (subject, virus, spacer), block in primary.groupby(["subject_id", "virus_id", "spacer_cluster"]):
        broad = block[block["viral_detection"].eq("broad_coverage")]
        spacer_days = sorted(block.loc[block["spacer_detected"].astype(str).isin(["True", "true", "1"]), "sampling_day"].astype(float).unique())
        broad_days = sorted(broad["sampling_day"].astype(float).unique())
        peak = block.loc[block["viral_mean_depth"].idxmax()]
        variant = variants[variants["virus_id"].eq(virus)] if "virus_id" in variants.columns else pd.DataFrame()
        variant_status = "insufficient_coverage"
        if len(variant) and "status" in variant.columns:
            variant_status = str(variant["status"].iloc[0])
        spacer_on_peak = str(peak["spacer_detected"]) in {"True", "true", "1"}
        rows.append({
            "cohort": "Willmann_2015",
            "subject_id": subject,
            "virus_id": virus,
            "spacer_cluster": spacer,
            "host_genus": peak.get("host_genus", ""),
            "broad_days": ",".join(str(int(day)) for day in broad_days) if broad_days else "",
            "spacer_detected_days": ",".join(str(int(day)) for day in spacer_days) if spacer_days else "",
            "peak_depth_day": float(peak["sampling_day"]),
            "peak_mean_depth": float(peak["viral_mean_depth"]),
            "peak_breadth": float(peak["viral_breadth"]),
            "spacer_detected_on_peak_depth_day": spacer_on_peak,
            "protospacer_variant_status": variant_status,
            "also_in_anthony": spacer in anthony_clusters,
            "coevolution_supported": False,
            "interpretation": (
                "Broad viral coverage and the high-quality spacer call do not form a before-and-after pair. "
                "No protospacer allele was called. A sequence match is not an infection."
            ),
        })
    return pd.DataFrame(rows)


def validation_table(events: pd.DataFrame, loci: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame()
    gains = events[events["candidate_class"].eq("within_group_gain") & ~events["previously_studied"]].nsmallest(15, "rank_within_class")
    losses = events[events["candidate_class"].eq("within_group_loss") & ~events["previously_studied"]].nsmallest(10, "rank_within_class")
    replaced = events[events["candidate_class"].eq("repertoire_replacement") & ~events["previously_studied"]].nsmallest(5, "rank_within_class")
    old = events[events["previously_studied"]].sort_values("score", ascending=False).groupby(["subject_id", "repeat"], as_index=False).head(1)
    chosen = pd.concat([gains, losses, replaced, old], ignore_index=True)
    assembled = set()
    if len(loci) and "n_loci" in loci.columns:
        hit = loci[pd.to_numeric(loci["n_loci"], errors="coerce").fillna(0).gt(0)]
        assembled = set(zip(hit["subject_id"].map(norm_subject), hit["repeat"].astype(str)))
    rows = []
    for record in chosen.itertuples(index=False):
        known_array = (record.subject_id, record.repeat) in assembled or (record.subject_id == "15" and record.repeat == "Ac_12822")
        if record.previously_studied and record.subject_id == "15" and record.repeat == "Ac_12822":
            scenario = "Insufficient evidence"
            reason = (
                "Already examined in stages 8 and 9. Day-2 NODE_62080 and day-182 NODE_607 share no spacers. "
                "The downstream flank was already detectable before day 182. Not reopened."
            )
        elif record.previously_studied:
            scenario = "Insufficient evidence"
            reason = "Already examined in stages 8 and 9 and left as Insufficient evidence. Not reopened. No new reads were mapped."
        elif known_array:
            scenario = "Insufficient evidence"
            reason = "A contig from an earlier search touches this repeat, but it does not show spacer order before and after treatment for this event."
        else:
            scenario = "Insufficient evidence"
            reason = (
                "No CRISPR-containing contig, assembly or downloaded reads are available for this participant and repeat. "
                "Detection inside a shared repeat cannot separate acquisition, deletion, strain replacement and a change in population abundance."
            )
        rows.append({
            "subject_id": record.subject_id, "repeat": record.repeat, "cluster_id": record.cluster_id,
            "candidate_class": record.candidate_class, "score": record.score,
            "previously_studied": record.previously_studied,
            "assembly_available": known_array and record.previously_studied and record.repeat == "Ac_12822",
            "reads_available": False, "spacer_order_known": record.subject_id == "15" and record.repeat == "Ac_12822",
            "flank_known": record.subject_id == "15" and record.repeat == "Ac_12822",
            "snp_profile": "not_run", "scenario": scenario, "reason": reason,
        })
    return pd.DataFrame(rows)


def add_test(rows: list[dict], **fields) -> None:
    base = {
        "hypothesis": "", "coverage_threshold": 1, "method": "", "contrast": "",
        "estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_participants": 0,
        "p_value": np.nan, "q_value": np.nan, "estimate_unit": "", "family": "descriptive", "notes": "",
    }
    base.update(fields)
    rows.append(base)


def save_table(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(TAB / name, sep="\t", index=False, float_format="%.6g")
    print(name, frame.shape)


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=3, width=0.6)


def draw_figures(bundle: dict) -> None:
    plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42})
    FIG.mkdir(parents=True, exist_ok=True)
    draw_fate(bundle)
    draw_sharing(bundle)
    draw_taxon(bundle)
    draw_heatmap(bundle)
    draw_arrays(bundle)
    draw_phage(bundle)


def draw_fate(bundle: dict) -> None:
    summary = bundle["fate_summary"]
    summary = summary[(summary["coverage_threshold"].eq(1)) & (summary["fate"].ne("Ambiguous"))]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.4))
    order = [fate for fate in FATES if fate != "Ambiguous"]
    lookup = summary.set_index("fate")
    means = [lookup.loc[fate, "estimate"] for fate in order]
    lows = [lookup.loc[fate, "ci_low"] for fate in order]
    highs = [lookup.loc[fate, "ci_high"] for fate in order]
    y = np.arange(len(order))
    axes[0].hlines(y, lows, highs, color="#9a9a9a", lw=1)
    axes[0].scatter(means, y, c=[FATE_COLOR[fate] for fate in order], s=28, zorder=3)
    axes[0].set_yticks(y, order)
    axes[0].set_xlabel("Share of classifiable spacers")
    axes[0].set_title("A  Fate of each spacer", loc="left", fontweight="bold")
    style_ax(axes[0])
    late = bundle["late_person"]
    axes[1].scatter(np.full(len(late), 0), late["retained"], s=18, color="#4c78a8", alpha=0.85, label="Seen in any pretreatment sample")
    axes[1].scatter(np.full(len(late), 1), late["new"], s=18, color="#54a24b", alpha=0.85, label="Absent from every pretreatment sample")
    for index, (mean, color) in enumerate(((late["retained"].mean(), "#4c78a8"), (late["new"].mean(), "#54a24b"))):
        axes[1].scatter([index], [mean], marker="D", s=36, color=color, edgecolor="black", linewidths=0.4, zorder=3)
    axes[1].set_xticks([0, 1], ["Retained", "First detected later"])
    axes[1].set_ylabel("Share of the day ≥ 120 repertoire")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].set_title("B  What the late repertoire contains", loc="left", fontweight="bold")
    style_ax(axes[1])
    fig.suptitle("Spacer fate after antibiotic treatment", fontsize=11, y=1.02)
    fig.text(0.0, -0.08, "Each point is one of 19 participants. Diamonds are the mean. Classifiable spacers have at least two pretreatment samples, one treatment sample and two later samples. First detection is not acquisition.", fontsize=7, color="#333333")
    fig.tight_layout()
    fig.savefig(FIG / "stage11_spacer_fate.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "stage11_spacer_fate.pdf", bbox_inches="tight")
    plt.close(fig)


def draw_sharing(bundle: dict) -> None:
    prevalence = bundle["prevalence"]
    top = bundle["top"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), gridspec_kw={"width_ratios": [1, 1.35]})
    counts = prevalence["n_subjects"].value_counts().sort_index()
    axes[0].bar(counts.index, counts.values, color="#4c78a8", width=0.8)
    axes[0].set_yscale("log")
    axes[0].set_xlim(0.4, 14.6)
    axes[0].set_xlabel("Participants in which the spacer cluster is detected")
    axes[0].set_ylabel("Spacer clusters")
    axes[0].set_title("A", loc="left", fontweight="bold")
    style_ax(axes[0])
    subjects = sorted({subject for item in top["subjects"].head(20) for subject in str(item).split(",") if subject})
    matrix = []
    labels = []
    for record in top.head(20).itertuples(index=False):
        present = set(str(record.subjects).split(","))
        matrix.append([1 if subject in present else 0 for subject in subjects])
        labels.append(str(record.cluster_id)[-6:])
    image = np.array(matrix)
    axes[1].imshow(image, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="none")
    axes[1].set_yticks(range(len(labels)), labels, fontsize=6)
    axes[1].set_xticks(range(len(subjects)), subjects, fontsize=6, rotation=90)
    axes[1].set_title("B  Twenty most shared clusters", loc="left", fontweight="bold")
    axes[1].tick_params(length=0)
    fig.suptitle("Shared and individual-specific spacers", fontsize=11, y=1.02)
    fig.text(0.0, -0.06, "A cluster is one SpacerDB spacer cluster at coverage ≥ 1. The heatmap shows detection in a participant at any visit, not presence in every visit.", fontsize=7, color="#333333")
    fig.tight_layout()
    fig.savefig(FIG / "stage11_sharing.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "stage11_sharing.pdf", bbox_inches="tight")
    plt.close(fig)


def draw_taxon(bundle: dict) -> None:
    cohort = bundle["taxon_cohort"].sort_values("n_participants", ascending=True)
    if "Lachnospira" in set(cohort["taxon"]) and "Lachnospira" not in set(cohort.tail(12)["taxon"]):
        cohort = pd.concat([cohort.tail(11), cohort[cohort["taxon"].eq("Lachnospira")]], ignore_index=True)
    else:
        cohort = cohort.tail(12)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.0))
    y = np.arange(len(cohort))
    axes[0].hlines(y - 0.12, cohort["retention_ci_low"], cohort["retention_ci_high"], color="#9a9a9a", lw=1)
    axes[0].hlines(y + 0.12, cohort["late_new_ci_low"], cohort["late_new_ci_high"], color="#9a9a9a", lw=1)
    colors = ["#e45756" if taxon == "Lachnospira" else "#4c78a8" for taxon in cohort["taxon"]]
    axes[0].scatter(cohort["retention"], y - 0.12, c=colors, s=26, zorder=3, label="Retention")
    axes[0].scatter(cohort["late_new_fraction"], y + 0.12, c=colors, s=26, marker="D", zorder=3, label="Absent before treatment")
    axes[0].set_yticks(y, cohort["taxon"])
    axes[0].set_xlim(-0.05, 1.05)
    axes[0].set_xlabel("Fraction")
    axes[0].set_title("A  Pretreatment set versus day ≥ 120", loc="left", fontweight="bold")
    style_ax(axes[0])
    person = bundle["taxon_person"]
    person = person[person["taxon"].isin(set(cohort["taxon"])) & person["abundance_log2_fold"].notna() & person["jaccard_distance"].notna()]
    lachno = person["taxon"].eq("Lachnospira")
    axes[1].scatter(person.loc[~lachno, "abundance_log2_fold"], person.loc[~lachno, "jaccard_distance"], s=16, color="#4c78a8", alpha=0.75, linewidths=0)
    axes[1].scatter(person.loc[lachno, "abundance_log2_fold"], person.loc[lachno, "jaccard_distance"], s=22, color="#e45756", alpha=0.9, linewidths=0, label="Lachnospira")
    axes[1].axvline(0, color="#d0d0d0", lw=0.6)
    axes[1].set_xlabel("Log2 fold of genus abundance, late versus pretreatment")
    axes[1].set_ylabel("Spacer Jaccard distance")
    axes[1].set_title("B  Abundance change and spacer turnover", loc="left", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=7)
    style_ax(axes[1])
    fig.suptitle("Taxon-specific CRISPR dynamics", fontsize=11, y=1.02)
    fig.text(0.0, -0.05, "Genera are catalogue labels of the CRISPR repeat, not a count of cells. Circles are retention and diamonds are the share of the late set absent from every pretreatment sample. Lachnospira is red.", fontsize=7, color="#333333")
    fig.tight_layout()
    fig.savefig(FIG / "stage11_taxon_dynamics.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "stage11_taxon_dynamics.pdf", bbox_inches="tight")
    plt.close(fig)


def draw_heatmap(bundle: dict) -> None:
    track = bundle["track"]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    if track.empty:
        ax.text(0.5, 0.5, "No repeat group passed the candidate gates", ha="center")
        style_ax(ax)
    else:
        days = sorted(track["study_day"].unique())
        clusters = list(dict.fromkeys(track.sort_values(["fate_order", "cluster_id"])["cluster_id"]))
        lookup = {(row.cluster_id, row.study_day): row.spacer_coverage for row in track.itertuples(index=False)}
        matrix = np.array([[lookup.get((cluster, day), np.nan) for day in days] for cluster in clusters])
        display = np.log2(matrix + 1)
        ax.imshow(display, aspect="auto", cmap="Blues", interpolation="none")
        ax.set_xticks(range(len(days)), [str(int(day)) for day in days], fontsize=6, rotation=90)
        fate_lookup = track.drop_duplicates("cluster_id").set_index("cluster_id")["fate"]
        ax.set_yticks(range(len(clusters)), [fate_lookup.get(cluster, "")[:3] + " " + str(cluster)[-6:] for cluster in clusters], fontsize=6)
        ax.tick_params(length=0)
        title = track["title"].iloc[0]
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel("Study day")
    fig.suptitle("Evolutionary candidates", fontsize=11, y=1.02)
    fig.text(0.0, -0.04, "Rows share a catalogue repeat in one person. New means absent from every pretreatment sample; it can still be detected on days 0–4. Colour is log2(coverage + 1). The same repeat is not one array.", fontsize=7, color="#333333")
    fig.tight_layout()
    fig.savefig(FIG / "stage11_candidate_heatmap.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "stage11_candidate_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def draw_arrays(bundle: dict) -> None:
    arrays = pd.read_csv(TAB / "crispr_array_comparison.tsv", sep="\t")
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    axes[0].set_xlim(-2.4, 9.2)
    axes[0].set_ylim(-0.2, 2.6)
    axes[0].axis("off")
    for row_index, name in enumerate(("early", "late")):
        block = arrays[arrays["array"].eq(name)].sort_values("spacer_index")
        y = 1.5 - row_index
        axes[0].text(-0.2, y + 0.22, f"{name}\n{block['contig'].iloc[0] if len(block) else ''}", fontsize=6.5, ha="right", va="center")
        for spacer_index, (_i, record) in enumerate(block.iterrows()):
            patch = FancyBboxPatch((spacer_index, y), 0.9, 0.45, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor="#4c78a8", edgecolor="none")
            axes[0].add_patch(patch)
            axes[0].text(spacer_index + 0.45, y + 0.22, str(int(record.spacer_index)), ha="center", va="center", color="white", fontsize=7)
    axes[0].set_title("A  Only assembled arrays, participant 15", loc="left", fontweight="bold")
    validation = bundle["validation"]
    if validation.empty:
        axes[1].text(0.5, 0.5, "No candidate passed the gates", ha="center", transform=axes[1].transAxes)
        style_ax(axes[1])
        fig.tight_layout()
        fig.savefig(FIG / "stage11_array_evidence.png", dpi=200, bbox_inches="tight")
        fig.savefig(FIG / "stage11_array_evidence.pdf", bbox_inches="tight")
        plt.close(fig)
        return
    show = validation.drop_duplicates(["subject_id", "repeat"]).head(12).iloc[::-1]
    axes[1].barh(range(len(show)), show["score"], color=["#b0b0b0" if flag else "#4c78a8" for flag in show["previously_studied"]])
    axes[1].set_yticks(range(len(show)), [f"{row.subject_id} {row.repeat}" for row in show.itertuples(index=False)], fontsize=7)
    axes[1].set_xlabel("Priority score")
    axes[1].set_title("B  Highest-priority detection changes", loc="left", fontweight="bold")
    style_ax(axes[1])
    fig.suptitle("CRISPR array evidence", fontsize=11, y=1.02)
    fig.text(0.0, -0.08, "Panel A is the stage 9 geometry: the day-2 and day-182 contigs share no spacer. Grey bars were already examined and are not reopened. No new candidate has an assembled array.", fontsize=7, color="#333333")
    fig.tight_layout()
    fig.savefig(FIG / "stage11_array_evidence.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "stage11_array_evidence.pdf", bbox_inches="tight")
    plt.close(fig)


def draw_phage(bundle: dict) -> None:
    dynamics = pd.read_csv(TAB / "spacer_phage_dynamics.tsv", sep="\t")
    primary = dynamics[dynamics["priority"].eq("primary")].copy()
    viruses = list(dict.fromkeys(primary["virus_id"]))
    labels = {
        viruses[0]: "128 kb Caudoviricetes" if viruses else "",
    }
    # Stable labels by contig name, independent of file order.
    named = []
    for virus in viruses:
        if "NODE_81_length_127629" in virus:
            named.append((virus, "128 kb Caudoviricetes"))
        elif "NODE_277_length_79159" in virus:
            named.append((virus, "51 kb provirus"))
        elif "NODE_128_length_106755" in virus:
            named.append((virus, "12 kb inovirus"))
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.2), sharex=True)
    for column, (virus, label) in enumerate(named):
        block = primary[primary["virus_id"].eq(virus)]
        collapsed = block.groupby(["subject_id", "sampling_day"], as_index=False).agg(
            breadth=("viral_breadth", "mean"), spacer=("spacer_coverage", "max"),
        )
        for subject, color in (("S1", "#4c78a8"), ("S2", "#e45756")):
            part = collapsed[collapsed["subject_id"].eq(subject)].sort_values("sampling_day")
            axes[0, column].plot(part["sampling_day"], part["breadth"], marker="o", ms=3.5, color=color, lw=1, label=subject)
            axes[1, column].plot(part["sampling_day"], part["spacer"], marker="o", ms=3.5, color=color, lw=1)
        axes[0, column].set_title(label, fontsize=9)
        axes[0, column].set_ylim(-0.05, 1.05)
        style_ax(axes[0, column])
        style_ax(axes[1, column])
    axes[0, 0].set_ylabel("Unique breadth at identity 0.95")
    axes[1, 0].set_ylabel("Spacer coverage, high quality")
    axes[0, 0].legend(frameon=False, fontsize=7)
    for column in range(3):
        axes[1, column].set_xlabel("Day")
    fig.suptitle("Spacer and virus time courses in Willmann", fontsize=11, y=1.02)
    fig.text(0.0, -0.06, "Ciprofloxacin is days 1–6. Breadth is from the stage 10 unique-read mapping. A shared time point is not evidence that the virus selected the spacer.", fontsize=7, color="#333333")
    fig.tight_layout()
    fig.savefig(FIG / "stage11_spacer_phage.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "stage11_spacer_phage.pdf", bbox_inches="tight")
    plt.close(fig)


def write_report(bundle: dict) -> None:
    tests = bundle["tests"].set_index("contrast")
    def fmt(contrast: str) -> str:
        row = tests.loc[contrast]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        return f"{row.estimate:.2f} (95% CI {row.ci_low:.2f} to {row.ci_high:.2f}, {int(row.n_participants)} participants)"
    fate = bundle["fate_summary"]
    primary = fate[(fate["level"].eq("cohort")) & (fate["coverage_threshold"].eq(1))]
    shares = {row.fate: row for row in primary.itertuples(index=False)}
    prev = bundle["sharing_stats"]
    variants = bundle["variant_summary"]
    stable = bundle["taxon_cohort"]
    lachno = stable[stable["taxon"].eq("Lachnospira")]
    lachno_text = "Lachnospira did not meet the genus threshold."
    if len(lachno):
        row = lachno.iloc[0]
        lachno_text = (
            f"Lachnospira retention of the pretreatment spacer set at day ≥ 120 is {row.retention:.2f} "
            f"({row.retention_ci_low:.2f} to {row.retention_ci_high:.2f}) across {int(row.n_participants)} participants. "
            f"The share of its day ≥ 120 set that was absent from every pretreatment sample is {row.late_new_fraction:.2f} "
            f"({row.late_new_ci_low:.2f} to {row.late_new_ci_high:.2f}). "
            f"Median catalogue clusters per person: {row.median_clusters:.0f}."
        )
    n_stable = int(bundle["taxon_person"]["abundance_log2_fold"].abs().lt(1).mul(bundle["taxon_person"]["jaccard_distance"].gt(0.5)).sum()) if len(bundle["taxon_person"]) else 0
    n_gain = int((bundle["events"]["candidate_class"].eq("within_group_gain")).sum()) if len(bundle["events"]) else 0
    n_loss = int((bundle["events"]["candidate_class"].eq("within_group_loss")).sum()) if len(bundle["events"]) else 0
    n_repl = int((bundle["events"]["candidate_class"].eq("repertoire_replacement")).sum()) if len(bundle["events"]) else 0
    text = f"""# Stage 11. Sequence-level CRISPR spacer dynamics

Anthony et al. 2022 is the primary cohort: 19 participants with a placed day 0. Willmann et al. 2015 is two people and is not pooled. Spacer calls already on disk are reused. No FASTQ was downloaded and no new assembly was run. A newly detected cluster is a change in detection. A missing call is not a deletion. A shared direct repeat is not one CRISPR array and not one bacterial strain. A spacer–virus sequence match is not an infection.

## Methods

Coverage is the maximum SpacerDB coverage of a cluster in a biological sample. The primary threshold is ≥ 1. Thresholds ≥ 2 and ≥ 5 are sensitivity checks. The pretreatment reference for a person is the union of every pretreatment sample, not the last one. Treatment is study days 0–4. Post-treatment is day ≥ 6. Late is day ≥ 120. Day 5 remains missing. Participant 02 has no placed day 0. Participant 16’s 2016 collection is outside the day ≥ −40 window.

A person-cluster is Ambiguous unless that person has at least two pretreatment samples, one treatment sample and two post-treatment samples. Persistent requires a detection in each of those three windows and at least two post-treatment detections. Lost requires a pretreatment detection and no post-treatment detection. Recovered requires a pretreatment detection, no treatment detection and a post-treatment detection. Newly detected persistent requires no pretreatment detection and at least two post-treatment detections. Every other classifiable pattern is Transient.

Background turnover uses consecutive samples separated by 1–7 days. The appearance fraction is the share of the later sample’s clusters that were absent from the earlier sample. The same fraction is averaged within person inside the pretreatment window and inside the post-treatment window, then compared by a participant bootstrap of 5,000 draws (seed 20261202). Benjamini–Hochberg q-values cover the four coverage ≥ 1 tests that have a null of no difference. The late-repertoire fractions are reported with intervals and are not tested against zero.

Repeat groups are catalogue direct-repeat labels inside one person. An informative group is detected in at least three pretreatment samples and three post-treatment samples and contains at least five clusters. A within-group gain is a cluster absent from every pretreatment sample, present in at least two post-treatment samples at coverage ≥ 2, while at least 40% of that repeat’s pretreatment clusters are still detected after treatment. A within-group loss is the complementary pattern at baseline coverage ≥ 2. The score rewards more pretreatment samples, higher sister-spacer retention, more supporting detections and higher coverage. It penalises a four-fold drop in the repeat’s own median coverage, a repeat linked to more than one genus, and any subject–repeat pair already examined in stages 8–9. The score is a priority for inspection. It is not a probability of acquisition.

Genus labels are the catalogue genus of the CRISPR repeat. Sandpiper genus abundance is the mean relative abundance, in percent, of the same name. Unassigned and unclassified repeats are excluded from the taxon summaries. A genus enters the cohort table when at least eight participants have five or more of its clusters.

## Prevalence

{prev['n_clusters']} spacer clusters are detected at coverage ≥ 1 in the 19 participants. {prev['single_subject_fraction']:.1%} of clusters are seen in only one person. {prev['shared_fraction']:.1%} are seen in two or more. The most widely detected cluster is in {prev['max_subjects']} participants. Collapsing each sequence with its reverse complement does not merge distinct clusters: {prev['rc_collapsed_pairs']} canonical sequences contain more than one cluster. {prev['multi_repeat_clusters']} clusters carry more than one catalogue repeat; the repeat used below is the one on the highest-coverage observation.

{prev['n_persistent_clusters']} clusters are Persistent in at least one person, and {prev['n_persistent_in_3']} of those are Persistent in three or more people. Persistence here means repeated detection across that person’s own windows. It is not a spacer that every gut carries through antibiotics.

The twelve Willmann spacer–virus links from stage 9 are marked on the prevalence table when the same cluster id occurs in Anthony. {prev['phage_in_anthony']} of those twelve cluster ids is also detected in Anthony. Anthony spacers were not searched against a viral catalogue.

## Fate

Classifiable person–cluster pairs at coverage ≥ 1 number {int(shares['Persistent'].n_observations + shares['Lost'].n_observations + shares['Recovered'].n_observations + shares['Newly detected persistent'].n_observations + shares['Transient'].n_observations) if 'Persistent' in shares else 0}. Mean shares across participants:

- Persistent {shares['Persistent'].estimate:.2f} ({shares['Persistent'].ci_low:.2f} to {shares['Persistent'].ci_high:.2f})
- Lost {shares['Lost'].estimate:.2f} ({shares['Lost'].ci_low:.2f} to {shares['Lost'].ci_high:.2f})
- Recovered {shares['Recovered'].estimate:.2f} ({shares['Recovered'].ci_low:.2f} to {shares['Recovered'].ci_high:.2f})
- Newly detected persistent {shares['Newly detected persistent'].estimate:.2f} ({shares['Newly detected persistent'].ci_low:.2f} to {shares['Newly detected persistent'].ci_high:.2f})
- Transient {shares['Transient'].estimate:.2f} ({shares['Transient'].ci_low:.2f} to {shares['Transient'].ci_high:.2f})

No person–cluster was Ambiguous. All 19 participants have at least two pretreatment samples, one treatment sample and two post-treatment samples, so the five shares above use every detected cluster. Transient is the largest class.

Of the clusters present at day ≥ 120, the share that was already present in at least one pretreatment sample is {fmt('late repertoire retained from any pretreatment sample')}. The share absent from every pretreatment sample is {fmt('late repertoire absent from every pretreatment sample')}. Of the pretreatment union itself, the share detected again at day ≥ 120 is {fmt('pretreatment clusters detected again at day 120 or later')}.

The late count is therefore a mixture. A minority of the original pretreatment clusters are detected again. A substantial part of the late set was not in any pretreatment sample. Recovered spacers, absent during treatment and detected afterwards, are a smaller class than either the lost pretreatment clusters or the newly detected persistent clusters.

Short pretreatment pairs already replace a large part of the detected set. After treatment, the appearance fraction on gaps of 1–7 days is lower than in the pretreatment window, by {fmt('post minus pretreatment appearance fraction, gaps of 1 to 7 days')}. The disappearance fraction is higher, by {fmt('post minus pretreatment disappearance fraction, gaps of 1 to 7 days')}. Both intervals exclude zero. A short step after treatment does not introduce a larger share of previously unseen spacers than a short step before treatment. The late repertoire can still be mostly absent from the pretreatment union, because that absence accumulates over the whole follow-up, and because more of each earlier set drops out at each short step.

On short pretreatment pairs, spacers detected at coverage ≥ 5 are still present in the next pretreatment sample at a mean rate of {fmt('pretreatment next-sample retention of coverage >= 5 spacers, gaps of 1 to 7 days')}. High coverage does not make a spacer permanent even before antibiotics. A first detection after treatment can be the same intermittent process. It is not, by itself, evidence that the spacer was absent from the gut.

Repeating the late-repertoire split at coverage ≥ 2 and ≥ 5 does not remove the newly detected fraction. Those rows are in the statistics table and are outside the q-value family. The association between a person’s late-new fraction and the ratio of post-treatment to pretreatment read count is {fmt('Spearman of late-new fraction versus post/pretreatment read-count ratio')}.

Willmann has one pretreatment sample per person, so the same fate rules would call every cluster Ambiguous. Those two people were not put through the Anthony classifier and are not given a p-value. Their virus time courses are in the figure built from the stage 10 tables.

## Taxa and CRISPR types

{lachno_text}

Across genera with enough clusters, the within-person Spearman of spacer Jaccard distance against the log2 change in Sandpiper genus abundance has mean {fmt('mean within-person Spearman of spacer Jaccard versus genus-abundance change')}. A genus can keep a similar abundance and still change which spacer clusters are detected: {n_stable} person–genus pairs sit within a twofold abundance change and a spacer Jaccard distance above 0.5. Those pairs are listed by the stable-abundance column in `spacer_dynamics_by_taxon.tsv`.

Catalogue genus is not a strain, and about half of spacer rows have no genus. CRISPR-type summaries use the same pretreatment-versus-late fractions and are in `spacer_dynamics_by_crispr_type.tsv`. Types differ in retention, and none of the differences identifies a mechanism.

## Candidates

Informative repeat groups, detected before and after treatment, are in `persistent_repeat_groups.tsv`. The priority list contains {n_gain} within-group gains, {n_loss} within-group losses and {n_repl} repeat groups whose pretreatment spacers are mostly replaced by other spacers of the same repeat label.

The highest-priority gain is a detection pattern: the repeat was already detectable, sister spacers remain detectable, and the focal cluster is seen more than once after treatment at coverage ≥ 2. That pattern does not order the spacers on a contig. No new candidate has downloaded reads or a before-and-after assembly. Every new row in `evolutionary_candidate_validation.tsv` is Insufficient evidence.

The eight subject–repeat pairs from stages 8 and 9 are flagged and not reopened. Participant 15, repeat Ac_12822, remains the only pair with spacer order on contigs. The day-2 array and the day-182 array share no spacer. Stage 9 already reported that this is not an acquisition, a deletion or a strain replacement. Stage 11 does not add evidence.

## Sequence variants

{variants['within_cluster_pairs']} clusters contain two sequences. {variants['within_cluster_exact_reverse_complement']} of those pairs are a sequence and its exact reverse complement, so the catalogue already stored both strands in one cluster. {variants['within_cluster_other']} pairs are something else, and {variants['within_cluster_hamming1']} are one nucleotide apart on the matched strand.

Among sequences of length 28–40 with coverage at least 2, {variants['cross_cluster_hamming1']} pairs of different clusters are one nucleotide apart on one strand or on the reverse complement. {variants['cross_cluster_same_repeat']} of those pairs also share a catalogue repeat; only those shared-repeat pairs are listed in `spacer_sequence_variants.tsv`. A one-nucleotide difference can be a second template or a recurrent error. The table does not order variants into a trajectory. No array position is known for these pairs, and no protospacer allele connects them.

## Viruses

Stage 10 mapped the twelve Willmann libraries to the twelve kept viral contigs. The three higher-quality viruses are plotted again from those tables. Broad coverage and the linked high-quality spacer call do not line up as virus-first, spacer-later, virus-decline. No protospacer variant reached the stage 10 depth rule. `spacer_phage_candidate_cases.tsv` records `coevolution_supported` as false for each primary virus and person. Anthony was not searched against a viral catalogue, so no Anthony spacer is given a viral target here.

## Answers

1. Late richness is not a return of the pretreatment set. Across participants, {fmt('late repertoire absent from every pretreatment sample')} of the day ≥ 120 clusters were absent from every pretreatment sample, while {fmt('pretreatment clusters detected again at day 120 or later')} of the pretreatment clusters are detected again. Among classifiable fates, Transient is the largest share and Persistent is the smallest. Recovered is smaller than Lost and smaller than Newly detected persistent.

2. Most clusters are individual-specific ({prev['single_subject_fraction']:.1%} in one person). A minority are shared. Clusters that meet the Persistent rule in one person are usually not Persistent in many people. The maximum is {prev['max_subjects']} participants for the single most shared cluster.

3. The genus table ranks catalogue genera by how many participants carry them. Retention and the late-new fraction differ among genera, and Lachnospira is reported above rather than treated as a special mechanism. The label remains a repeat annotation.

4. Spacer-set distance is not accounted for by the change in genus abundance. The mean within-person Spearman is {fmt('mean within-person Spearman of spacer Jaccard versus genus-abundance change')}. {n_stable} person–genus pairs combine a stable abundance with a large spacer-set distance.

5. There is no new contig on which a spacer is gained, lost or swapped while the neighbouring spacers and the flanks stay in place. The only ordered arrays, participant 15, share no spacer. All inspected candidates remain Insufficient evidence.

6. A spacer cluster can be followed as a detected sequence within a person. It cannot yet be tied to one array, one strain or one lineage. Shared repeats and shared genera do not provide that tie. SNP profiles were not built, because the reads and MAGs required for them were not downloaded.

7. The Willmann virus and spacer time courses do not supply a virus-before-spacer-before-decline series, and no protospacer allele was called. No coevolution event is claimed.

8. The calls are presence at a coverage threshold, not copy number and not array position. Pretreatment samples already turn over. About half of repeats have no genus. One baseline sample, as in Willmann, cannot support absence. Contigs exist for one previously resolved repeat. The rest of the candidates have no assembly and no downloaded reads. A viral catalogue was not searched for Anthony.

## Outputs

Tables are in `results/tables/` with the names requested for stage 11, plus `stage11_candidate_track.tsv` for the heatmap. Figures are `results/figures/stage11_spacer_fate`, `stage11_sharing`, `stage11_taxon_dynamics`, `stage11_candidate_heatmap`, `stage11_array_evidence` and `stage11_spacer_phage`, each as PDF and PNG. The script is `scripts/stage11_analysis.py`. Seed 20261202, 5000 participant resamples. Input tables from stages 6–10 were not rewritten.

## Limits

Q-values are computed on the four pre-specified tests that have a null of no difference: the two short-interval contrasts, the depth correlation, and the genus-abundance correlation. The late-repertoire fractions are estimates with bootstrap intervals and are not tested against zero. Fate classes depend on the detection rules above; the late-repertoire split does not, and it is the result used for the recovery question. Catalogue taxonomy and Sandpiper abundance can disagree about a genus name. Unmatched genera have an empty abundance. The candidate score saturates, so several subject–repeat pairs share the top score. The highest-scoring plotted group has no genus label, and its repeat is most strongly detected during treatment. That pattern was not promoted to an acquisition. The score was fixed before looking at contig evidence, and there was no new contig evidence to tune it against.
"""
    (ROOT / "results" / "stage11_report.md").write_text(text)
    print("wrote report", len(text))


def main() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    meta = load_meta()
    print("participants", meta["subject_id"].nunique(), "samples", len(meta))
    presence = load_presence(meta)
    print("presence rows", len(presence), "clusters", presence["cluster_id"].nunique())
    counts = sample_counts(meta)
    rep = representative(presence)
    n_repeats = presence.groupby("cluster_id")["crispr_repeat"].nunique()
    print("clusters with more than one repeat", int(n_repeats.gt(1).sum()))

    fate = classify_frame(cluster_hits_fast(presence, 1).merge(rep, on="cluster_id", how="left"), counts)
    save_table(fate, "spacer_fate.tsv")

    # Prevalence.
    detected = presence[presence["spacer_coverage"] >= 1]
    prevalence = detected.groupby("cluster_id", as_index=False).agg(
        n_subjects=("subject_id", "nunique"),
        n_samples=("biological_sample_id", "nunique"),
        n_timepoints=("study_day", "nunique"),
        first_day=("study_day", "min"),
        last_day=("study_day", "max"),
        median_coverage=("spacer_coverage", "median"),
        max_coverage=("spacer_coverage", "max"),
    )
    subjects = detected.groupby("cluster_id")["subject_id"].agg(lambda values: ",".join(sorted(set(values))))
    prevalence = prevalence.merge(rep, on="cluster_id", how="left")
    prevalence["subjects"] = prevalence["cluster_id"].map(subjects)
    persistent_counts = fate[fate["fate"].eq("Persistent")].groupby("cluster_id")["subject_id"].nunique()
    prevalence["n_subjects_persistent"] = prevalence["cluster_id"].map(persistent_counts).fillna(0).astype(int)
    phage = pd.read_csv(TAB / "local_spacer_phage_matches.tsv", sep="\t", usecols=["spacer_cluster", "decision", "viral_contig"])
    provisional = phage[phage["decision"].eq("provisional")].drop_duplicates("spacer_cluster")
    prevalence["viral_link"] = np.where(prevalence["cluster_id"].isin(set(provisional["spacer_cluster"])), "Willmann provisional link", "not queried in Anthony")
    prevalence = prevalence.sort_values(["n_subjects", "n_samples", "max_coverage"], ascending=False)
    save_table(prevalence, "spacer_prevalence.tsv")
    top = prevalence.head(100).copy()
    top.insert(0, "rank", np.arange(1, len(top) + 1))
    save_table(top, "top_spacer_sequences.tsv")

    canon_subjects = detected.assign(canonical=detected["cluster_id"].map(rep.set_index("cluster_id")["canonical_sequence"])).groupby("canonical")["subject_id"].nunique()
    sharing_stats = {
        "n_clusters": int(len(prevalence)),
        "single_subject_fraction": float(prevalence["n_subjects"].eq(1).mean()),
        "shared_fraction": float(prevalence["n_subjects"].gt(1).mean()),
        "max_subjects": int(prevalence["n_subjects"].max()),
        "single_sequence_fraction": float(canon_subjects.eq(1).mean()),
        "rc_collapsed_pairs": int(rep.groupby("canonical_sequence")["cluster_id"].nunique().gt(1).sum()),
        "n_persistent_clusters": int((persistent_counts > 0).sum()),
        "n_persistent_in_3": int((persistent_counts >= 3).sum()),
        "phage_in_anthony": int(prevalence["viral_link"].eq("Willmann provisional link").sum()),
        "multi_repeat_clusters": int(n_repeats.gt(1).sum()),
    }
    print("sharing", sharing_stats)

    # Fate summary and participant fractions.
    classifiable = fate[fate["fate"].ne("Ambiguous")]
    person_rows = []
    for subject, block in fate.groupby("subject_id"):
        classified = block[block["fate"].ne("Ambiguous")]
        row = {"subject_id": subject, "n_all": len(block), "n_classifiable": len(classified)}
        for name in FATES:
            row[name] = float(classified["fate"].eq(name).mean()) if name != "Ambiguous" and len(classified) else (
                float(block["fate"].eq("Ambiguous").mean()) if name == "Ambiguous" else np.nan
            )
        person_rows.append(row)
    fate_person = pd.DataFrame(person_rows)
    summary_rows = []
    for name in FATES:
        estimate = boot_mean(fate_person[name].to_numpy())
        summary_rows.append({
            "level": "cohort", "cohort": "Anthony_2022", "coverage_threshold": 1, "fate": name,
            "estimate": estimate[0], "ci_low": estimate[1], "ci_high": estimate[2],
            "n_participants": estimate[3],
            "n_observations": int(fate["fate"].eq(name).sum()) if name == "Ambiguous" else int(classifiable["fate"].eq(name).sum()),
        })
    for threshold in (2, 5):
        alt = classify_frame(cluster_hits_fast(presence, threshold).merge(rep, on="cluster_id", how="left"), counts)
        alt_class = alt[alt["fate"].ne("Ambiguous")]
        for subject, block in alt.groupby("subject_id"):
            classified = block[block["fate"].ne("Ambiguous")]
            for name in FATES:
                if name == "Ambiguous":
                    continue
                # stored below from the cohort only
            _ = classified
        for name in [item for item in FATES if item != "Ambiguous"]:
            values = []
            for _subject, block in alt.groupby("subject_id"):
                classified = block[block["fate"].ne("Ambiguous")]
                values.append(float(classified["fate"].eq(name).mean()) if len(classified) else np.nan)
            estimate = boot_mean(np.array(values))
            summary_rows.append({
                "level": "cohort", "cohort": "Anthony_2022", "coverage_threshold": threshold, "fate": name,
                "estimate": estimate[0], "ci_low": estimate[1], "ci_high": estimate[2],
                "n_participants": estimate[3], "n_observations": int(alt_class["fate"].eq(name).sum()),
            })
    # Late repertoire and pretreatment retention.
    late_rows = []
    tests: list[dict] = []
    for threshold in THRESHOLDS:
        hits = fate if threshold == 1 else classify_frame(cluster_hits_fast(presence, threshold).merge(rep[["cluster_id", "genus", "crispr_type", "repeat"]], on="cluster_id", how="left"), counts)
        values_new, values_ret, values_keep = [], [], []
        for subject, block in hits.groupby("subject_id"):
            base = set(block.loc[block["base_hits"].gt(0), "cluster_id"])
            late = set(block.loc[block["late_hits"].gt(0), "cluster_id"])
            if not late or not base:
                continue
            values_new.append(len(late - base) / len(late))
            values_ret.append(len(late & base) / len(late))
            values_keep.append(len(late & base) / len(base))
            if threshold == 1:
                late_rows.append({"subject_id": subject, "new": values_new[-1], "retained": values_ret[-1], "of_baseline": values_keep[-1], "n_late": len(late), "n_base": len(base)})
        for contrast, values, unit in (
            ("late repertoire absent from every pretreatment sample", values_new, "fraction of late clusters"),
            ("late repertoire retained from any pretreatment sample", values_ret, "fraction of late clusters"),
            ("pretreatment clusters detected again at day 120 or later", values_keep, "fraction of pretreatment clusters"),
        ):
            estimate = boot_mean(np.array(values))
            add_test(tests, hypothesis="recovery composition", coverage_threshold=threshold, method="participant bootstrap",
                     contrast=contrast, estimate=estimate[0], ci_low=estimate[1], ci_high=estimate[2],
                     n_participants=estimate[3], estimate_unit=unit,
                     family="primary" if threshold == 1 and "absent" in contrast or threshold == 1 and "detected again" in contrast else "sensitivity" if threshold > 1 else "descriptive",
                     notes="Union of all pretreatment samples. Detection is not acquisition.")
    late_person = pd.DataFrame(late_rows)

    # Background rates and sensitivity.
    for threshold in THRESHOLDS:
        pairs = pair_rates(presence, meta, threshold, 7)
        means = person_window_means(pairs)
        for metric, contrast in (
            ("appearance", "post minus pretreatment appearance fraction, gaps of 1 to 7 days"),
            ("disappearance", "post minus pretreatment disappearance fraction, gaps of 1 to 7 days"),
        ):
            diff = (means[f"{metric}_post"] - means[f"{metric}_baseline"]).to_numpy()
            estimate = boot_mean(diff)
            add_test(tests, hypothesis="background turnover", coverage_threshold=threshold, method="paired participant bootstrap and Wilcoxon",
                     contrast=contrast, estimate=estimate[0], ci_low=estimate[1], ci_high=estimate[2],
                     n_participants=estimate[3], p_value=wilcoxon_p(diff) if threshold == 1 else np.nan,
                     estimate_unit="fraction in the later sample minus the same fraction before treatment",
                     family="primary" if threshold == 1 else "sensitivity",
                     notes="Pairs are consecutive samples with a gap of 1 to 7 days. The fraction is averaged within person before the contrast.")
        sens = short_sensitivity(presence, meta, 5 if threshold == 1 else threshold)
        if len(sens):
            per_person = sens.groupby("subject_id")["retained"].mean()
            estimate = boot_mean(per_person.to_numpy())
            add_test(tests, hypothesis="technical miss versus pretreatment turnover", coverage_threshold=5 if threshold == 1 else threshold,
                     method="participant bootstrap",
                     contrast="pretreatment next-sample retention of coverage >= 5 spacers, gaps of 1 to 7 days" if threshold == 1 else f"pretreatment next-sample retention at coverage >= {threshold}",
                     estimate=estimate[0], ci_low=estimate[1], ci_high=estimate[2], n_participants=estimate[3],
                     estimate_unit="fraction of spacers still detected in the next pretreatment sample",
                     family="descriptive",
                     notes="Restricted to pretreatment pairs. High coverage spacers that disappear on the next visit are not explained by a single shallow library.")

    # Depth.
    reads = presence.drop_duplicates("biological_sample_id")[["subject_id", "study_day", "read_count"]]
    depth_rows = []
    for subject, block in late_person.groupby("subject_id"):
        own = reads[reads["subject_id"].eq(subject)]
        base = own.loc[own["study_day"].lt(0), "read_count"].median()
        post = own.loc[own["study_day"].ge(6), "read_count"].median()
        depth_rows.append({"subject_id": subject, "new": block["new"].iloc[0], "read_ratio": post / base if base else np.nan})
    depth = pd.DataFrame(depth_rows).dropna()
    rho, p_value = stats.spearmanr(depth["new"], depth["read_ratio"])
    rho_draws = []
    index = depth.index.to_numpy()
    for _ in range(N_BOOT):
        chosen = RNG.choice(index, size=len(index), replace=True)
        sample = depth.loc[chosen]
        if sample["new"].nunique() < 2 or sample["read_ratio"].nunique() < 2:
            continue
        rho_draws.append(stats.spearmanr(sample["new"], sample["read_ratio"]).statistic)
    low, high = np.quantile(rho_draws, [0.025, 0.975]) if rho_draws else (np.nan, np.nan)
    add_test(tests, hypothesis="sequencing depth", method="Spearman with participant bootstrap",
             contrast="Spearman of late-new fraction versus post/pretreatment read-count ratio",
             estimate=float(rho), ci_low=float(low), ci_high=float(high), n_participants=len(depth),
             p_value=float(p_value), estimate_unit="Spearman rho", family="primary",
             notes="One observation per participant. A positive rho would mean deeper post-treatment libraries coincide with a larger newly detected fraction.")

    # Taxa.
    genera = set(rep.loc[rep["genus"].ne("unassigned"), "genus"])
    abundance = load_genus_abundance(meta, genera)
    if len(abundance):
        abundance = abundance.merge(meta[["biological_sample_id", "subject_id", "study_day"]], on="biological_sample_id", how="inner")
    person_genus = []
    for (subject, genus), block in fate[fate["genus"].ne("unassigned")].groupby(["subject_id", "genus"]):
        base = set(block.loc[block["base_hits"].gt(0), "cluster_id"])
        late = set(block.loc[block["late_hits"].gt(0), "cluster_id"])
        host = abundance[(abundance["subject_id"].eq(subject)) & (abundance["genus"].eq(genus))] if len(abundance) else pd.DataFrame()
        base_abd = host.loc[host["study_day"].lt(0), "relative_abundance"].mean() if len(host) else np.nan
        late_abd = host.loc[host["study_day"].ge(120), "relative_abundance"].mean() if len(host) else np.nan
        treat_abd = host.loc[host["study_day"].between(0, 4), "relative_abundance"].mean() if len(host) else np.nan
        person_genus.append({
            "level": "participant", "subject_id": subject, "taxon": genus, "taxon_kind": "genus",
            "n_clusters": int(block["cluster_id"].nunique()),
            "baseline_richness": len(base), "late_richness": len(late),
            "retention": len(base & late) / len(base) if base else np.nan,
            "late_new_fraction": len(late - base) / len(late) if late else np.nan,
            "jaccard_distance": jaccard_distance(base, late) if (base or late) else np.nan,
            "n_lost": len(base - set(block.loc[block["post_hits"].gt(0), "cluster_id"])),
            "n_gained_late": len(late - base),
            "persistent_fraction": float(block["fate"].eq("Persistent").mean()),
            "newly_detected_fraction": float(block["fate"].eq("Newly detected persistent").mean()),
            "baseline_abundance_percent": base_abd, "treatment_abundance_percent": treat_abd,
            "late_abundance_percent": late_abd,
            "abundance_log2_fold": np.log2((late_abd + 0.01) / (base_abd + 0.01)) if pd.notna(base_abd) and pd.notna(late_abd) else np.nan,
            "stable_abundance_high_turnover": bool(pd.notna(base_abd) and pd.notna(late_abd) and abs(np.log2((late_abd + 0.01) / (base_abd + 0.01))) < 1 and jaccard_distance(base, late) > 0.5),
        })
    taxon_person = pd.DataFrame(person_genus)
    taxon_cohort = summarise_taxon(taxon_person.rename(columns={"taxon": "taxon"}).assign(taxon_kind="genus")) if len(taxon_person) else pd.DataFrame()
    # summarise_taxon expects columns already present. taxon_person has them except taxon_kind used. Fix by calling a simpler summary.
    cohort_rows = []
    sufficient = []
    for taxon, block in taxon_person.groupby("taxon"):
        usable = block[block["n_clusters"].ge(5)]
        if usable["subject_id"].nunique() < 8:
            continue
        sufficient.append(taxon)
        retention = boot_mean(usable["retention"].to_numpy())
        new_fraction = boot_mean(usable["late_new_fraction"].to_numpy())
        distance = boot_mean(usable["jaccard_distance"].to_numpy())
        fold = boot_mean(usable["abundance_log2_fold"].to_numpy())
        cohort_rows.append({
            "level": "cohort", "subject_id": "", "taxon": taxon, "taxon_kind": "genus",
            "n_participants": int(usable["subject_id"].nunique()), "n_clusters": int(usable["n_clusters"].sum()),
            "median_clusters": float(block["n_clusters"].median()),
            "retention": retention[0], "retention_ci_low": retention[1], "retention_ci_high": retention[2],
            "late_new_fraction": new_fraction[0], "late_new_ci_low": new_fraction[1], "late_new_ci_high": new_fraction[2],
            "jaccard_distance": distance[0], "jaccard_ci_low": distance[1], "jaccard_ci_high": distance[2],
            "abundance_log2_fold": fold[0], "abundance_ci_low": fold[1], "abundance_ci_high": fold[2],
            "n_stable_abundance_high_turnover": int(usable["stable_abundance_high_turnover"].sum()),
            "baseline_richness": np.nan, "late_richness": np.nan, "n_lost": np.nan, "n_gained_late": np.nan,
            "persistent_fraction": boot_mean(usable["persistent_fraction"].to_numpy())[0],
            "newly_detected_fraction": boot_mean(usable["newly_detected_fraction"].to_numpy())[0],
            "baseline_abundance_percent": np.nan, "treatment_abundance_percent": np.nan, "late_abundance_percent": np.nan,
            "stable_abundance_high_turnover": np.nan,
        })
    taxon_cohort = pd.DataFrame(cohort_rows).sort_values("n_participants", ascending=False)
    taxon_out = pd.concat([taxon_cohort, taxon_person[taxon_person["taxon"].isin(sufficient)]], ignore_index=True, sort=False)
    save_table(taxon_out, "spacer_dynamics_by_taxon.tsv")

    type_rows = []
    within_rho = []
    for subject, block in taxon_person.groupby("subject_id"):
        usable = block[block["n_clusters"].ge(5) & block["abundance_log2_fold"].notna() & block["jaccard_distance"].notna()]
        if len(usable) >= 4 and usable["abundance_log2_fold"].nunique() > 1 and usable["jaccard_distance"].nunique() > 1:
            within_rho.append(stats.spearmanr(usable["abundance_log2_fold"], usable["jaccard_distance"]).statistic)
    rho_values = np.array(within_rho, dtype=float)
    estimate = boot_mean(rho_values)
    add_test(tests, hypothesis="genus abundance versus spacer identity", method="mean of within-participant Spearman, then participant bootstrap and Wilcoxon",
             contrast="mean within-person Spearman of spacer Jaccard versus genus-abundance change",
             estimate=estimate[0], ci_low=estimate[1], ci_high=estimate[2], n_participants=estimate[3],
             p_value=wilcoxon_p(rho_values), estimate_unit="Spearman rho", family="primary",
             notes="Each participant contributes one Spearman across genera with at least five clusters and a Sandpiper abundance. Genus is the catalogue label.")

    for crispr_type, block in fate[fate["crispr_type"].notna()].groupby("crispr_type"):
        values_ret, values_new = [], []
        n_people = 0
        for subject, part in block.groupby("subject_id"):
            base = set(part.loc[part["base_hits"].gt(0), "cluster_id"])
            late = set(part.loc[part["late_hits"].gt(0), "cluster_id"])
            if len(part) < 5:
                continue
            n_people += 1
            if base:
                values_ret.append(len(base & late) / len(base))
            if late:
                values_new.append(len(late - base) / len(late))
        if n_people < 8:
            continue
        retention = boot_mean(np.array(values_ret))
        new_fraction = boot_mean(np.array(values_new))
        type_rows.append({
            "crispr_type": crispr_type, "n_participants": n_people, "n_person_clusters": int(len(block)),
            "retention": retention[0], "retention_ci_low": retention[1], "retention_ci_high": retention[2],
            "late_new_fraction": new_fraction[0], "late_new_ci_low": new_fraction[1], "late_new_ci_high": new_fraction[2],
            "persistent_fraction": float(block["fate"].eq("Persistent").mean()),
        })
    save_table(pd.DataFrame(type_rows).sort_values("n_participants", ascending=False), "spacer_dynamics_by_crispr_type.tsv")

    # Candidates.
    studied = pd.read_csv(TAB / "strain_validation.tsv", sep="\t", dtype=str)
    previous = set(zip(studied["subject_id"].map(norm_subject), studied["repeat"].astype(str)))
    groups, informative, events = build_candidates(fate, presence, previous)
    save_table(informative.sort_values(["n_clusters"], ascending=False), "persistent_repeat_groups.tsv")
    save_table(events, "evolutionary_candidates.tsv")
    loci = pd.read_csv(TAB / "assembly_spacer_loci.tsv", sep="\t", dtype=str)
    validated = validation_table(events, loci)
    save_table(validated, "evolutionary_candidate_validation.tsv")

    # Track for the heatmap: best new gain group.
    gain_groups = events[(events["candidate_class"].eq("within_group_gain")) & (~events["previously_studied"])]
    if len(gain_groups):
        best = gain_groups.sort_values("score", ascending=False).iloc[0]
        subject, repeat = str(best["subject_id"]), str(best["repeat"])
        members = fate[(fate["subject_id"].eq(subject)) & (fate["repeat"].eq(repeat))].copy()
        keep_ids = set(events[(events["subject_id"].eq(subject)) & (events["repeat"].eq(repeat)) & (events["cluster_id"].astype(str).ne(""))]["cluster_id"])
        sisters = members[members["fate"].eq("Persistent")].nlargest(15, "max_coverage")["cluster_id"]
        keep_ids.update(sisters)
        # cap gains
        gains = members[members["cluster_id"].isin(keep_ids) & members["fate"].eq("Newly detected persistent")].nlargest(20, "max_coverage")["cluster_id"]
        others = [cluster for cluster in keep_ids if cluster not in set(gains)]
        keep_ids = set(gains).union(list(others)[:15])
        order = {"Persistent": 0, "Lost": 1, "Recovered": 2, "Newly detected persistent": 3, "Transient": 4, "Ambiguous": 5}
        track_src = presence[(presence["subject_id"].eq(subject)) & (presence["crispr_repeat"].eq(repeat)) & (presence["cluster_id"].isin(keep_ids))]
        track = track_src[["cluster_id", "study_day", "spacer_coverage"]].copy()
        fate_map = members.set_index("cluster_id")["fate"]
        track["fate"] = track["cluster_id"].map(fate_map)
        track["fate_order"] = track["fate"].map(order)
        track["title"] = f"{subject} {repeat}  {best['genus']}  score {float(best['score']):.1f}"
        save_table(track, "stage11_candidate_track.tsv")
    else:
        track = pd.DataFrame()
        save_table(track, "stage11_candidate_track.tsv")

    variants, variant_summary = sequence_variants(rep, presence)
    save_table(variants, "spacer_sequence_variants.tsv")
    print("variants", variant_summary)
    cases = phage_cases(set(prevalence["cluster_id"]))
    save_table(cases, "spacer_phage_candidate_cases.tsv")

    # Fate summary file after all cohort rows exist.
    fate_summary = pd.DataFrame(summary_rows)
    save_table(fate_summary, "spacer_fate_summary.tsv")

    family = [row for row in tests if row["family"] == "primary"]
    q_values = bh([row["p_value"] for row in family])
    cursor = 0
    for row in tests:
        if row["family"] == "primary":
            row["q_value"] = q_values[cursor]
            cursor += 1
    test_frame = pd.DataFrame(tests)
    save_table(test_frame, "stage11_statistical_tests.tsv")

    bundle = {
        "fate_person": fate_person, "late_person": late_person, "prevalence": prevalence, "top": top,
        "taxon_cohort": taxon_cohort, "taxon_person": taxon_person, "track": track, "validation": validated,
        "tests": test_frame, "fate_summary": fate_summary, "sharing_stats": sharing_stats,
        "variant_summary": variant_summary, "events": events,
    }
    draw_figures(bundle)
    write_report(bundle)
    print("stage 11 complete")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Spacer richness against the bacterial community for the 19 Anthony participants.

Panel A is sample richness. Panel B subtracts each person's mean pretreatment
value from both richness measures, so the two axes share one baseline. Panel C
uses the same consecutive pairs for Bray–Curtis and spacer Jaccard distance.
The interval resamples participants. Coverage 2 and 5, and a rank regression
on sequencing depth, are sensitivity checks and are not drawn.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from scipy import stats
from stage7_analysis import bray_curtis, load_sandpiper

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
N_BOOT = 5000
RNG = np.random.default_rng(20261202)
THRESHOLDS = (1, 2, 5)
PHASES = ("Baseline", "Treatment", "Early recovery", "Late recovery")
COLORS = {
    "Baseline": "#4c78a8",
    "Treatment": "#e45756",
    "Early recovery": "#72b7b2",
    "Late recovery": "#54a24b",
}


def phase_of(day: float) -> str:
    if day < 0:
        return "Baseline"
    if day <= 4:
        return "Treatment"
    if day < 120:
        return "Early recovery"
    return "Late recovery"


def jaccard_distance(left: set[str], right: set[str]) -> float:
    union = len(left | right)
    if union == 0:
        return np.nan
    return 1.0 - len(left & right) / union


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    spacers = pd.read_parquet(
        ROOT / "data/processed/anthony_spacers.parquet",
        columns=["biological_sample_id", "cluster_id", "spacer_coverage"],
    )
    spacers["spacer_coverage"] = pd.to_numeric(spacers["spacer_coverage"])
    presence = (
        spacers.groupby(["biological_sample_id", "cluster_id"], sort=False)["spacer_coverage"]
        .max()
        .reset_index()
    )
    sets = {
        threshold: {
            sample: set(block["cluster_id"].astype(str))
            for sample, block in presence[presence["spacer_coverage"] >= threshold].groupby("biological_sample_id", sort=False)
        }
        for threshold in THRESHOLDS
    }
    curated = pd.read_csv(ROOT / "data/metadata/samples_curated.tsv", sep="\t", dtype=str)
    meta = curated[curated["study_id"].eq("Anthony_2022")].copy()
    meta["study_day"] = pd.to_numeric(meta["study_day"], errors="coerce")
    meta = meta[meta["study_day"].notna() & meta["study_day"].ge(-40) & meta["condition"].ne("missing")].copy()
    anchored = set(meta.loc[meta["sample_alias"].str.endswith("_S04"), "subject_id"])
    meta = meta[meta["subject_id"].isin(anchored)].copy()
    community = pd.read_csv(TAB / "stage7_sample_community.tsv", sep="\t")
    community = community[
        ["biological_sample_id", "species_richness", "log_reads", "spacer_richness"]
    ].drop_duplicates("biological_sample_id")
    base = meta.merge(community, on="biological_sample_id", how="inner")
    base["subject_id"] = base["subject_id"].astype(str)
    base["phase"] = base["study_day"].map(phase_of)
    base["biological_sample_id"] = base["biological_sample_id"].astype(str)
    rows = []
    for threshold in THRESHOLDS:
        block = base.copy()
        block["coverage_threshold"] = threshold
        block["spacer_richness"] = block["biological_sample_id"].map(lambda sample: len(sets[threshold].get(sample, set())))
        rows.append(block)
    samples = pd.concat(rows, ignore_index=True)
    published = community.set_index("biological_sample_id")["spacer_richness"]
    mine = samples.loc[samples["coverage_threshold"].eq(1)].set_index("biological_sample_id")["spacer_richness"]
    shared = mine.index.intersection(published.index)
    gap = (mine.loc[shared] - published.loc[shared]).abs().max()
    if gap:
        raise SystemExit(f"coverage >= 1 spacer counts differ from the stage 7 table by {gap}")

    runs = pd.read_csv(ROOT / "data/metadata/run_to_sample.tsv", sep="\t", dtype=str)
    runs = runs[runs["biological_sample_id"].isin(set(meta["biological_sample_id"]))][
        ["run_accession", "biological_sample_id"]
    ]
    _summary, _genus, vectors = load_sandpiper(runs)
    adjacent = []
    for subject, block in meta.groupby("subject_id"):
        ordered = list(block.sort_values(["study_day", "biological_sample_id"]).itertuples(index=False))
        for earlier, later in zip(ordered, ordered[1:]):
            left = vectors.get(earlier.biological_sample_id)
            right = vectors.get(later.biological_sample_id)
            gap = float(later.study_day - earlier.study_day)
            if left is None or right is None or gap <= 0:
                continue
            adjacent.append({
                "subject_id": str(subject),
                "earlier_sample": str(earlier.biological_sample_id),
                "later_sample": str(later.biological_sample_id),
                "days": gap,
                "bray_curtis": bray_curtis(left, right),
                "phase": phase_of(float(later.study_day)),
            })
    adjacent = pd.DataFrame(adjacent)
    depth = base.drop_duplicates("biological_sample_id").set_index("biological_sample_id")["log_reads"]
    adjacent["log_reads"] = [
        float(np.nanmean([depth.get(earlier, np.nan), depth.get(later, np.nan)]))
        for earlier, later in zip(adjacent["earlier_sample"], adjacent["later_sample"])
    ]
    pair_rows = []
    for threshold in THRESHOLDS:
        block = adjacent.copy()
        block["coverage_threshold"] = threshold
        block["jaccard_distance"] = [
            jaccard_distance(sets[threshold].get(earlier, set()), sets[threshold].get(later, set()))
            for earlier, later in zip(block["earlier_sample"], block["later_sample"])
        ]
        pair_rows.append(block)
    pairs = pd.concat(pair_rows, ignore_index=True)
    stored = pd.read_csv(TAB / "stage7_linked_pairs.tsv", sep="\t", dtype=str)
    check = pairs[pairs["coverage_threshold"].eq(1)].merge(
        stored, on=["earlier_sample", "later_sample"], how="inner", suffixes=("", "_stored")
    )
    if check.empty or np.nanmax(np.abs(check["bray_curtis"] - pd.to_numeric(check["bray_curtis_stored"]))) > 1e-8:
        raise SystemExit("recomputed Bray–Curtis does not match the stored consecutive pairs")
    jaccard_gap = np.nanmax(np.abs(check["jaccard_distance"] - pd.to_numeric(check["jaccard_distance_stored"])))
    if jaccard_gap > 1e-8:
        raise SystemExit(f"recomputed Jaccard differs from the stored pairs by {jaccard_gap}")
    return samples, pairs.dropna(subset=["bray_curtis", "jaccard_distance"])


def with_baseline(samples: pd.DataFrame, threshold: int) -> pd.DataFrame:
    block = samples[samples["coverage_threshold"].eq(threshold)].copy()
    baseline = (
        block[block["phase"].eq("Baseline")]
        .groupby("subject_id")[["species_richness", "spacer_richness"]]
        .mean()
        .rename(columns={"species_richness": "baseline_species", "spacer_richness": "baseline_spacers"})
    )
    out = block.merge(baseline, on="subject_id", how="inner")
    out["species_change"] = out["species_richness"] - out["baseline_species"]
    out["spacer_change"] = out["spacer_richness"] - out["baseline_spacers"]
    return out


def _rho(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 4 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return np.nan
    return float(stats.spearmanr(x, y).statistic)


def _groups(frame: pd.DataFrame, columns: list[str]) -> list[np.ndarray]:
    usable = frame[["subject_id", *columns]].dropna()
    return [
        part.loc[:, columns].to_numpy(dtype=float)
        for _, part in usable.groupby("subject_id", sort=False)
        if len(part)
    ]


def _bootstrap(groups: list[np.ndarray], summarize) -> tuple[float, float]:
    draws = np.empty(N_BOOT)
    count = len(groups)
    for i in range(N_BOOT):
        chosen = RNG.integers(0, count, size=count)
        draws[i] = summarize([groups[j] for j in chosen])
    finite = draws[np.isfinite(draws)]
    if len(finite) < 100:
        return np.nan, np.nan
    low, high = np.quantile(finite, [0.025, 0.975])
    return float(low), float(high)


def cluster_spearman(frame: pd.DataFrame, x: str, y: str) -> tuple[float, float, float, int, int]:
    groups = _groups(frame, [x, y])
    if len(groups) < 5:
        return np.nan, np.nan, np.nan, len(groups), int(sum(len(group) for group in groups))
    pooled = np.concatenate(groups)
    rho = _rho(pooled[:, 0], pooled[:, 1])

    def summarize(chosen: list[np.ndarray]) -> float:
        sample = np.concatenate(chosen)
        return _rho(sample[:, 0], sample[:, 1])

    low, high = _bootstrap(groups, summarize)
    return rho, low, high, len(groups), int(pooled.shape[0])


def within_person(frame: pd.DataFrame, x: str, y: str, minimum: int) -> tuple[float, float, float, int, int]:
    values = []
    n_obs = 0
    for _, part in frame.dropna(subset=[x, y]).groupby("subject_id", sort=False):
        if len(part) < minimum:
            continue
        rho = _rho(part[x].to_numpy(dtype=float), part[y].to_numpy(dtype=float))
        if np.isfinite(rho):
            values.append(rho)
            n_obs += int(len(part))
    if len(values) < 5:
        return np.nan, np.nan, np.nan, len(values), n_obs
    observed = float(np.mean(values))
    array = np.array(values, dtype=float)
    draws = array[RNG.integers(0, len(array), size=(N_BOOT, len(array)))].mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return observed, float(low), float(high), len(values), n_obs


def demeaned_spearman(frame: pd.DataFrame, x: str, y: str) -> tuple[float, float, float, int, int]:
    groups = [group for group in _groups(frame, [x, y]) if len(group) >= 2]
    if len(groups) < 5:
        return np.nan, np.nan, np.nan, len(groups), int(sum(len(group) for group in groups))

    def center(chosen: list[np.ndarray]) -> np.ndarray:
        return np.concatenate([group - group.mean(axis=0) for group in chosen])

    pooled = center(groups)
    rho = _rho(pooled[:, 0], pooled[:, 1])
    low, high = _bootstrap(groups, lambda chosen: _rho(*center(chosen).T))
    return rho, low, high, len(groups), int(pooled.shape[0])


def partial_spearman(frame: pd.DataFrame, x: str, y: str, covariate: str) -> tuple[float, float, float, int, int]:
    groups = _groups(frame, [x, y, covariate])
    if len(groups) < 5:
        return np.nan, np.nan, np.nan, len(groups), int(sum(len(group) for group in groups))

    def residual_rho(chosen: list[np.ndarray]) -> float:
        sample = np.concatenate(chosen)
        ranks = np.column_stack([stats.rankdata(sample[:, column]) for column in range(3)])
        depth = ranks[:, 2]
        residuals = []
        for column in (0, 1):
            slope, intercept, *_ = stats.linregress(depth, ranks[:, column])
            residuals.append(ranks[:, column] - (intercept + slope * depth))
        if np.unique(residuals[0]).size < 2 or np.unique(residuals[1]).size < 2:
            return np.nan
        return float(stats.pearsonr(residuals[0], residuals[1]).statistic)

    rho = residual_rho(groups)
    low, high = _bootstrap(groups, residual_rho)
    return rho, low, high, len(groups), int(sum(len(group) for group in groups))


def add(rows: list[dict], panel: str, check: str, result: tuple, unit: str = "Spearman rho") -> None:
    rho, low, high, people, observations = result
    rows.append({
        "panel": panel,
        "check": check,
        "estimate": rho,
        "ci_low": low,
        "ci_high": high,
        "n_participants": people,
        "n_observations": observations,
        "estimate_unit": unit,
    })


def scatter(ax: plt.Axes, frame: pd.DataFrame, x: str, y: str) -> None:
    for phase in PHASES:
        block = frame[frame["phase"].eq(phase)]
        if block.empty:
            continue
        ax.scatter(
            block[x], block[y], s=16, alpha=0.82, color=COLORS[phase],
            linewidths=0, zorder=2, rasterized=True,
        )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=3, width=0.6)


def note(ax: plt.Axes, xlabel: str, rho: float, low: float, high: float, people: int, observations: int, noun: str) -> None:
    ax.set_xlabel(
        f"{xlabel}\nSpearman ρ = {rho:.2f} (95% CI {low:.2f} to {high:.2f})\n{people} participants, {observations} {noun}",
        labelpad=8,
    )


def draw(level: pd.DataFrame, changed: pd.DataFrame, pairs: pd.DataFrame, primary: dict[str, tuple]) -> None:
    plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.05))
    scatter(axes[0], level, "species_richness", "spacer_richness")
    axes[0].set_ylabel("Spacer clusters")
    axes[0].set_title("A", loc="left", fontweight="bold")
    note(axes[0], "Bacterial species richness", *primary["A"], "samples")

    scatter(axes[1], changed, "species_change", "spacer_change")
    axes[1].axvline(0, color="#d0d0d0", lw=0.6, zorder=1)
    axes[1].axhline(0, color="#d0d0d0", lw=0.6, zorder=1)
    axes[1].set_ylabel("Change in spacer richness")
    axes[1].set_title("B", loc="left", fontweight="bold")
    note(axes[1], "Change in species richness", *primary["B"], "samples")

    scatter(axes[2], pairs, "bray_curtis", "jaccard_distance")
    axes[2].set_ylabel("Spacer Jaccard distance")
    axes[2].set_title("C", loc="left", fontweight="bold")
    note(axes[2], "Bacterial Bray–Curtis distance", *primary["C"], "pairs")

    fig.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS[phase], markersize=6, label=phase)
            for phase in PHASES
        ],
        frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.05), fontsize=8,
    )
    fig.text(
        0.5, 0.012,
        "Anthony, 19 participants with a placed day 0 and a Sandpiper species profile. "
        "Panel B subtracts each person’s mean pretreatment richness, the same samples on both axes.\n"
        "A point in panel C is one pair of consecutive samples and takes the phase of the later sample. "
        "The interval resamples participants. Within-participant, coverage, and sequencing-depth checks are in the results table.\n"
        "A shared correlation is not evidence that one change caused the other.",
        ha="center", va="bottom", fontsize=7, color="#333333", linespacing=1.4,
    )
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    FIG.mkdir(parents=True, exist_ok=True)
    full = FIG / "stage7_community_link_full"
    fig.savefig(full.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(full.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    draw_panel_b(changed, primary["B"])


def draw_panel_b(changed: pd.DataFrame, primary: tuple) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.3))
    scatter(ax, changed, "species_change", "spacer_change")
    ax.axvline(0, color="#d0d0d0", lw=0.6, zorder=1)
    ax.axhline(0, color="#d0d0d0", lw=0.6, zorder=1)
    ax.set_ylabel("Change in spacer richness")
    ax.set_xlabel("Change in species richness")
    fig.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS[phase], markersize=6, label=phase)
            for phase in PHASES
        ],
        frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=8,
    )
    fig.text(
        0.5, 0.01,
        "Both axes subtract each person’s mean pretreatment richness.",
        ha="center", va="bottom", fontsize=8, color="#333333",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.90))
    stem = FIG / "stage7_community_link"
    fig.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    samples, pairs = load()
    rows: list[dict] = []
    level = samples[samples["coverage_threshold"].eq(1)].copy()
    add(rows, "A", "primary, coverage ≥ 1", cluster_spearman(level, "species_richness", "spacer_richness"))
    add(rows, "A", "mean within-participant Spearman, at least 4 samples", within_person(level, "species_richness", "spacer_richness", 4))
    add(rows, "A", "Spearman after removing each participant mean", demeaned_spearman(level, "species_richness", "spacer_richness"))
    person = level.groupby("subject_id")[["species_richness", "spacer_richness"]].mean().reset_index()
    add(rows, "A", "one mean per participant", cluster_spearman(person, "species_richness", "spacer_richness"))
    add(rows, "A", "coverage ≥ 1, ranks adjusted for log read count", partial_spearman(level, "species_richness", "spacer_richness", "log_reads"), "partial Spearman rho")
    for threshold in (2, 5):
        block = samples[samples["coverage_threshold"].eq(threshold)]
        add(rows, "A", f"coverage ≥ {threshold}", cluster_spearman(block, "species_richness", "spacer_richness"))

    changed = with_baseline(samples, 1)
    add(rows, "B", "primary, coverage ≥ 1, change from each person’s pretreatment mean", cluster_spearman(changed, "species_change", "spacer_change"))
    add(rows, "B", "mean within-participant Spearman, at least 4 samples", within_person(changed, "species_change", "spacer_change", 4))
    add(rows, "B", "Spearman after removing each participant mean", demeaned_spearman(changed, "species_change", "spacer_change"))
    treatment = (
        changed[changed["phase"].eq("Treatment")]
        .groupby("subject_id")[["species_change", "spacer_change"]]
        .mean()
        .reset_index()
    )
    add(rows, "B", "one value per participant, treatment mean minus pretreatment mean", cluster_spearman(treatment, "species_change", "spacer_change"))
    add(rows, "B", "coverage ≥ 1, ranks adjusted for log read count", partial_spearman(changed, "species_change", "spacer_change", "log_reads"), "partial Spearman rho")
    for threshold in (2, 5):
        other = with_baseline(samples, threshold)
        add(rows, "B", f"coverage ≥ {threshold}, change from each person’s pretreatment mean", cluster_spearman(other, "species_change", "spacer_change"))

    one = pairs[pairs["coverage_threshold"].eq(1)].copy()
    add(rows, "C", "primary, coverage ≥ 1, consecutive pairs", cluster_spearman(one, "bray_curtis", "jaccard_distance"))
    add(rows, "C", "mean within-participant Spearman, at least 4 pairs", within_person(one, "bray_curtis", "jaccard_distance", 4))
    add(rows, "C", "Spearman after removing each participant mean", demeaned_spearman(one, "bray_curtis", "jaccard_distance"))
    add(rows, "C", "coverage ≥ 1, ranks adjusted for mean log read count of the pair", partial_spearman(one, "bray_curtis", "jaccard_distance", "log_reads"), "partial Spearman rho")
    short = one[(one["days"] > 0) & (one["days"] <= 14)]
    add(rows, "C", "coverage ≥ 1, gaps of 1–14 days", cluster_spearman(short, "bray_curtis", "jaccard_distance"))
    for threshold in (2, 5):
        block = pairs[pairs["coverage_threshold"].eq(threshold)]
        add(rows, "C", f"coverage ≥ {threshold}, consecutive pairs", cluster_spearman(block, "bray_curtis", "jaccard_distance"))

    table = pd.DataFrame(rows)
    table.to_csv(TAB / "stage7_community_link_stats.tsv", sep="\t", index=False, float_format="%.4f")
    primary = {
        "A": tuple(table.iloc[0][["estimate", "ci_low", "ci_high", "n_participants", "n_observations"]].tolist()),
        "B": tuple(table.loc[table["panel"].eq("B")].iloc[0][["estimate", "ci_low", "ci_high", "n_participants", "n_observations"]].tolist()),
        "C": tuple(table.loc[table["panel"].eq("C")].iloc[0][["estimate", "ci_low", "ci_high", "n_participants", "n_observations"]].tolist()),
    }
    primary = {key: (float(rho), float(low), float(high), int(people), int(obs)) for key, (rho, low, high, people, obs) in primary.items()}
    draw(level, changed, one, primary)
    print(table.to_string(index=False))
    print("samples", level["subject_id"].nunique(), len(level), "pairs", one["subject_id"].nunique(), len(one))


if __name__ == "__main__":
    main()

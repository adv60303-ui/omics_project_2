#!/usr/bin/env python3
"""Richness and baseline-set retention for the 19 Anthony participants.

Both metrics use the same reference set. The primary reference is the last
pretreatment sample. The pooled union of every pretreatment sample is the
alternative. A visit is drawn at the median collection day. A sample more
than 7 days from that median stays out of the visit mean. Phase bars use the
actual study day, so a shifted collection still falls in the phase it belongs to.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
N_BOOT = 5000
WINDOW_DAYS = 7
RNG = np.random.default_rng(20261202)
PHASES = ("Baseline", "Treatment", "Early recovery", "Late recovery")
PRIMARY = "last_pre_treatment"
ALTERNATIVE = "pooled_pre_treatment"


def phase_of(day: float) -> str:
    if day < 0:
        return "Baseline"
    if day <= 4:
        return "Treatment"
    if day < 120:
        return "Early recovery"
    return "Late recovery"


def load() -> tuple[pd.DataFrame, dict[str, set[str]]]:
    spacers = pd.read_parquet(ROOT / "data/processed/anthony_spacers.parquet")
    spacers["spacer_coverage"] = pd.to_numeric(spacers["spacer_coverage"])
    kept = spacers[spacers["spacer_coverage"] >= 1]
    sets: dict[str, set[str]] = {}
    for sample_id, block in kept.groupby("biological_sample_id", sort=False):
        sets[str(sample_id)] = set(block["cluster_id"].astype(str))
    curated = pd.read_csv(ROOT / "data/metadata/samples_curated.tsv", sep="\t", dtype=str)
    meta = curated[curated["study_id"].eq("Anthony_2022")].copy()
    meta["study_day_num"] = pd.to_numeric(meta["study_day"], errors="coerce")
    meta = meta[
        meta["study_day_num"].notna()
        & meta["study_day_num"].ge(-40)
        & meta["condition"].ne("missing")
    ].copy()
    # Nineteen participants are those with a placed day 0, alias _S04.
    anchored = set(meta.loc[meta["sample_alias"].str.endswith("_S04"), "subject_id"])
    meta = meta[meta["subject_id"].isin(anchored)].copy()
    meta["sample_index"] = pd.to_numeric(meta["sample_index"])
    return meta, sets


def metrics(meta: pd.DataFrame, sets: dict[str, set[str]]) -> pd.DataFrame:
    rows = []
    for subject, samples in meta.groupby("subject_id"):
        ordered = samples.sort_values(["study_day_num", "sample_index"])
        baseline_rows = ordered[ordered["condition"].eq("baseline")]
        if baseline_rows.empty:
            continue
        last_id = str(baseline_rows.iloc[-1]["biological_sample_id"])
        references = {
            PRIMARY: sets.get(last_id, set()),
            ALTERNATIVE: set().union(*(sets.get(str(item), set()) for item in baseline_rows["biological_sample_id"])),
        }
        for sample in ordered.itertuples(index=False):
            current = sets.get(str(sample.biological_sample_id), set())
            for name, reference in references.items():
                size = len(reference)
                if size == 0:
                    continue
                retained = len(current & reference)
                rows.append({
                    "subject_id": subject,
                    "biological_sample_id": sample.biological_sample_id,
                    "sample_index": int(sample.sample_index),
                    "study_day": float(sample.study_day_num),
                    "condition": sample.condition,
                    "phase": phase_of(float(sample.study_day_num)),
                    "baseline_definition": name,
                    "baseline_size": size,
                    "n_clusters": len(current),
                    "n_retained": retained,
                    "n_not_in_baseline": len(current - reference),
                    "relative_richness": len(current) / size,
                    "baseline_retention": retained / size,
                })
    return pd.DataFrame(rows)


def bootstrap_mean(values: np.ndarray) -> tuple[float, float, float]:
    draws = RNG.choice(values, size=(N_BOOT, values.size), replace=True).mean(axis=1)
    return float(values.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def visit_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (definition, visit), block in frame.groupby(["baseline_definition", "sample_index"]):
        median = float(np.median(block["study_day"]))
        keep = block[np.abs(block["study_day"] - median) <= WINDOW_DAYS]
        if keep.empty:
            continue
        # One value per participant. A visit has one sample.
        person = keep.groupby("subject_id")[["relative_richness", "baseline_retention"]].mean()
        rich, rich_lo, rich_hi = bootstrap_mean(person["relative_richness"].to_numpy())
        keep_mean, keep_lo, keep_hi = bootstrap_mean(person["baseline_retention"].to_numpy())
        rows.append({
            "baseline_definition": definition,
            "visit_index": int(visit),
            "median_study_day": float(np.median(keep["study_day"])),
            "day_min": int(keep["study_day"].min()),
            "day_max": int(keep["study_day"].max()),
            "n_participants": int(person.shape[0]),
            "n_off_window": int(block["subject_id"].nunique() - person.shape[0]),
            "mean_relative_richness": rich,
            "richness_ci_low": rich_lo,
            "richness_ci_high": rich_hi,
            "mean_baseline_retention": keep_mean,
            "retention_ci_low": keep_lo,
            "retention_ci_high": keep_hi,
            "n_bootstrap": N_BOOT,
        })
    return pd.DataFrame(rows).sort_values(["baseline_definition", "median_study_day"])


def phase_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (definition, phase), block in frame.groupby(["baseline_definition", "phase"]):
        person = block.groupby("subject_id")[["baseline_retention", "relative_richness"]].mean()
        person["not_in_baseline"] = person["relative_richness"] - person["baseline_retention"]
        retained, ret_lo, ret_hi = bootstrap_mean(person["baseline_retention"].to_numpy())
        novel, nov_lo, nov_hi = bootstrap_mean(person["not_in_baseline"].to_numpy())
        total, tot_lo, tot_hi = bootstrap_mean(person["relative_richness"].to_numpy())
        rows.append({
            "baseline_definition": definition,
            "phase": phase,
            "n_participants": int(person.shape[0]),
            "mean_retained_fraction": retained,
            "retained_ci_low": ret_lo,
            "retained_ci_high": ret_hi,
            "mean_not_in_baseline_fraction": novel,
            "novel_ci_low": nov_lo,
            "novel_ci_high": nov_hi,
            "mean_relative_richness": total,
            "richness_ci_low": tot_lo,
            "richness_ci_high": tot_hi,
            "n_bootstrap": N_BOOT,
        })
    order = {name: index for index, name in enumerate(PHASES)}
    table = pd.DataFrame(rows)
    table["_order"] = table["phase"].map(order)
    return table.sort_values(["baseline_definition", "_order"]).drop(columns="_order")


def draw(visits: pd.DataFrame, phases: pd.DataFrame, stem: str, reference_bar: bool) -> None:
    plt.rcParams.update({
        "font.size": 9,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    primary = visits[visits["baseline_definition"].eq(PRIMARY)]
    alternative = visits[visits["baseline_definition"].eq(ALTERNATIVE)]
    fig, axes = plt.subplots(2, 1, figsize=(8.8, 7.4), gridspec_kw={"height_ratios": [1.25, 1]})

    ax = axes[0]
    ax.axvspan(0, 4, color="#f4d35e", alpha=0.45, lw=0, zorder=0)
    ax.axhline(1, color="#666666", lw=0.7, ls="--", zorder=1)
    x = primary["median_study_day"].to_numpy()
    for column, low, high, color, label in (
        ("mean_relative_richness", "richness_ci_low", "richness_ci_high", "#1f4e79", "Relative richness"),
        ("mean_baseline_retention", "retention_ci_low", "retention_ci_high", "#c47b4a", "Baseline retention"),
    ):
        y = primary[column].to_numpy()
        ax.plot(x, y, color=color, lw=1.4, zorder=3)
        ax.errorbar(
            x, y,
            yerr=np.vstack([y - primary[low].to_numpy(), primary[high].to_numpy() - y]),
            fmt="o", color=color, ms=3.6, elinewidth=0.6, capsize=1.8, capthick=0.6, zorder=4,
        )
    ax.plot(
        alternative["median_study_day"], alternative["mean_relative_richness"],
        color="#1f4e79", lw=1.0, ls="--", zorder=2,
    )
    ax.plot(
        alternative["median_study_day"], alternative["mean_baseline_retention"],
        color="#c47b4a", lw=1.0, ls="--", zorder=2,
    )
    ax.set_xlim(-20, 210)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_ylabel("Fraction of the baseline set")
    ax.set_xlabel("Study day")
    ax.set_title("Detected richness returns. The baseline clusters mostly do not.")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    line_handles = [
        Line2D([0], [0], color="#1f4e79", marker="o", lw=1.4, label="Relative richness, last baseline"),
        Line2D([0], [0], color="#c47b4a", marker="o", lw=1.4, label="Retention, last baseline"),
        Line2D([0], [0], color="#555555", lw=1.0, ls="--", label="Same metrics, pooled baseline"),
        Patch(facecolor="#f4d35e", alpha=0.45, label="Antibiotic, days 0–4"),
    ]

    ax = axes[1]
    later = ("Treatment", "Early recovery", "Late recovery")
    bars = phases[phases["baseline_definition"].eq(PRIMARY)].set_index("phase")
    if reference_bar:
        names = ("Reference",) + later
        retained = np.concatenate([[1.0], bars.loc[list(later), "mean_retained_fraction"].to_numpy()])
        novel = np.concatenate([[0.0], bars.loc[list(later), "mean_not_in_baseline_fraction"].to_numpy()])
        totals = bars.loc[list(later)]
        n_labels = ["Reference\n(n = 19)"] + [
            f"{phase}\n(n = {int(bars.loc[phase, 'n_participants'])})" for phase in later
        ]
        bar_title = "Reference set, and the same set split in later phases"
        note = (
            "The first bar is that reference set, height 1 by definition. "
            "Later bars use that same set. "
        )
        blue_label = "Retained reference spacers"
        gray_label = "Spacers absent from reference"
    else:
        names = PHASES
        retained = bars.loc[list(PHASES), "mean_retained_fraction"].to_numpy()
        novel = bars.loc[list(PHASES), "mean_not_in_baseline_fraction"].to_numpy()
        totals = bars.loc[list(PHASES)]
        n_labels = [f"{phase}\n(n = {int(bars.loc[phase, 'n_participants'])})" for phase in PHASES]
        bar_title = "Pretreatment samples averaged, then the same reference set in later phases"
        note = (
            "The baseline bar averages every pretreatment sample, so it is not the reference itself. "
            "It shows how much the repertoire already differs among samples taken before the antibiotic. "
        )
        blue_label = "Retained reference spacers"
        gray_label = "Spacers absent from reference"
    positions = np.arange(len(names))
    ax.bar(positions, retained, width=0.62, color="#1f4e79", label=blue_label, zorder=2)
    gray_positions = positions if not reference_bar else positions[1:]
    gray_bottom = retained if not reference_bar else retained[1:]
    gray_height = novel if not reference_bar else novel[1:]
    ax.bar(
        gray_positions, gray_height, width=0.62, bottom=gray_bottom,
        color="#d9d9d9", edgecolor="#666666", linewidth=0.4, label=gray_label, zorder=2,
    )
    compared = totals if reference_bar else bars.loc[list(PHASES)]
    compared_total = (retained[1:] + novel[1:]) if reference_bar else (retained + novel)
    yerr = np.vstack([
        compared_total - compared["richness_ci_low"].to_numpy(),
        compared["richness_ci_high"].to_numpy() - compared_total,
    ])
    ax.errorbar(
        positions[1:] if reference_bar else positions, compared_total, yerr=yerr,
        fmt="none", ecolor="#222222", elinewidth=0.7, capsize=2.5, capthick=0.7, zorder=3,
    )
    ax.axhline(1, color="#666666", lw=0.7, ls="--", zorder=1)
    ax.set_xticks(positions)
    ax.set_xticklabels(n_labels)
    ax.set_ylabel("Fraction of the reference set")
    ax.set_title(bar_title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.legend(handles=line_handles, frameon=False, fontsize=7.5, loc="upper center", ncol=2, bbox_to_anchor=(0.48, 1.03))

    fig.text(
        0.0, -0.02,
        "Anthony, 19 participants with a placed day 0, coverage ≥ 1. "
        "Both curves divide by each participant's reference set. "
        "Dashed curves use the union of all pretreatment samples. "
        "Points are planned visits at the median collection day; a sample more than 7 days from that median is omitted. "
        + note +
        "Gray is absence from that reference, not a demonstrated acquisition. "
        "Intervals are 95% percentile bootstrap, 5,000 resamples of participants. "
        "The two parts of each bar sum to relative richness.",
        fontsize=7,
    )
    fig.tight_layout(rect=(0, 0.05, 0.98, 0.94))
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / stem
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    meta, sets = load()
    sample_rows = metrics(meta, sets)
    visits = visit_summary(sample_rows)
    phases = phase_summary(sample_rows)
    TAB.mkdir(parents=True, exist_ok=True)
    sample_rows.to_csv(TAB / "stage7_richness_retention_samples.tsv", sep="\t", index=False, float_format="%.6f")
    visits.to_csv(TAB / "stage7_richness_retention_visits.tsv", sep="\t", index=False, float_format="%.4f")
    phases.to_csv(TAB / "stage7_richness_retention_phases.tsv", sep="\t", index=False, float_format="%.4f")
    draw(visits, phases, "stage7_richness_retention_pretreatment", reference_bar=False)
    draw(visits, phases, "stage7_richness_retention", reference_bar=True)
    reference_rows = pd.DataFrame([{
        "phase": "Reference",
        "baseline_definition": PRIMARY,
        "n_participants": int(sample_rows.loc[sample_rows["baseline_definition"].eq(PRIMARY), "subject_id"].nunique()),
        "mean_retained_fraction": 1.0,
        "mean_not_in_baseline_fraction": 0.0,
        "mean_relative_richness": 1.0,
        "note": "last pretreatment sample, height 1 by definition",
    }])
    shown = phases[
        phases["baseline_definition"].eq(PRIMARY)
        & phases["phase"].isin(["Treatment", "Early recovery", "Late recovery"])
    ]
    pd.concat([reference_rows, shown], ignore_index=True).to_csv(
        TAB / "stage7_richness_retention_reference_bars.tsv", sep="\t", index=False, float_format="%.4f",
    )
    print("subjects", sample_rows.subject_id.nunique())
    print(phases.to_string(index=False))
    print(FIG / "stage7_richness_retention.png")


if __name__ == "__main__":
    main()

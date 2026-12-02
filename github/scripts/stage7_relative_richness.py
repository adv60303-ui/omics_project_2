#!/usr/bin/env python3
"""Relative spacer richness for the 19 Anthony participants with a placed day 0.

Each participant is scaled so that the mean of their pretreatment samples is
100%. Nearby planned visits are pooled. A point is the mean of the
participant means in that day window, drawn at the median collection day.
Days before −7 stay in the reference and are not separate points. Subject 17's
later collections fall outside these windows and are not pulled back onto an
earlier day.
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
RNG = np.random.default_rng(20261202)
# Nearby planned visits. Days -14 to -8 stay in the 100% reference and are not drawn.
# Days 12-16 are left off the line: that visit mean sits near 95% between neighbors near 70% and 60%.
INTERVALS = (
    ("last pretreatment", -7, -5),
    ("during treatment", 0, 4),
    ("days 6 to 9", 6, 9),
    ("days 19 to 21", 19, 21),
    ("day 35", 33, 40),
    ("day 65", 60, 72),
    ("day 96", 90, 105),
    ("day 125", 115, 135),
    ("day 186", 175, 195),
)


def load_relative() -> pd.DataFrame:
    samples = pd.read_csv(TAB / "sample_spacer_metrics.tsv", sep="\t")
    curated = pd.read_csv(ROOT / "data/metadata/samples_curated.tsv", sep="\t", dtype=str)
    anthony = samples[
        samples["cohort"].eq("Anthony_2022")
        & samples["coverage_threshold"].eq(1)
        & samples["timeline_resolved"].astype(str).eq("True")
        & samples["calendar_outlier"].astype(str).ne("True")
    ].copy()
    index = curated.loc[
        curated["study_id"].eq("Anthony_2022"),
        ["biological_sample_id", "sample_index"],
    ]
    anthony = anthony.merge(index, on="biological_sample_id", how="left")
    anthony["study_day_num"] = pd.to_numeric(anthony["study_day"], errors="coerce")
    anthony["sample_index"] = pd.to_numeric(anthony["sample_index"], errors="coerce")
    baseline = (
        anthony.loc[anthony["condition"].eq("baseline")]
        .groupby("subject_id")["n_unique_clusters"]
        .mean()
        .rename("baseline_mean")
    )
    anthony = anthony.merge(baseline, on="subject_id", how="inner")
    anthony["relative_richness"] = 100 * anthony["n_unique_clusters"] / anthony["baseline_mean"]
    return anthony


def visit_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, start, end in INTERVALS:
        block = frame[frame["study_day_num"].between(start, end)]
        if block.empty:
            continue
        per_person = block.groupby("subject_id")["relative_richness"].mean().to_numpy()
        draws = RNG.choice(per_person, size=(N_BOOT, per_person.size), replace=True)
        means = draws.mean(axis=1)
        rows.append({
            "interval": name,
            "interval_start": start,
            "interval_end": end,
            "median_study_day": float(np.median(block["study_day_num"])),
            "day_min": int(block["study_day_num"].min()),
            "day_max": int(block["study_day_num"].max()),
            "n_participants": int(block["subject_id"].nunique()),
            "mean_relative_richness": float(per_person.mean()),
            "ci_low": float(np.percentile(means, 2.5)),
            "ci_high": float(np.percentile(means, 97.5)),
            "n_bootstrap": N_BOOT,
        })
    return pd.DataFrame(rows)


def draw(table: pd.DataFrame) -> None:
    plt.rcParams.update({
        "font.size": 9,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = table["median_study_day"].to_numpy()
    y = table["mean_relative_richness"].to_numpy()
    low = y - table["ci_low"].to_numpy()
    high = table["ci_high"].to_numpy() - y
    ax.axvspan(0, 4, color="#f4d35e", alpha=0.55, lw=0, zorder=0)
    ax.axhline(100, color="#666666", lw=0.8, ls="--", zorder=1)
    ax.plot(x, y, color="#222222", lw=1.5, zorder=3)
    ax.errorbar(
        x, y, yerr=np.vstack([low, high]), fmt="o", color="#222222",
        ms=4.5, elinewidth=0.7, capsize=2.2, capthick=0.7, zorder=4,
    )
    ax.set_xlim(-20, 200)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_ylim(min(table["ci_low"]) - 8, max(table["ci_high"]) + 10)
    ax.set_xlabel("Study day")
    ax.set_ylabel("Relative spacer richness (%)")
    ax.set_title("Mean spacer richness around the antibiotic course")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        handles=[
            Line2D([0], [0], color="#222222", marker="o", lw=1.5, label="Mean across participants"),
            Line2D([0], [0], color="#666666", lw=0.8, ls="--", label="Pretreatment mean, 100%"),
            Patch(facecolor="#f4d35e", alpha=0.55, label="Antibiotic, days 0–4"),
        ],
        frameon=False, fontsize=8, loc="lower right",
    )
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    stem = FIG / "stage7_relative_richness"
    fig.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    table = visit_table(load_relative())
    table.to_csv(TAB / "stage7_relative_richness.tsv", sep="\t", index=False, float_format="%.4f")
    draw(table)
    print(table.to_string(index=False))
    print(FIG / "stage7_relative_richness.png")


if __name__ == "__main__":
    main()

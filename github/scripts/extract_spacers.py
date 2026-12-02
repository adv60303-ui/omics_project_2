#!/usr/bin/env python3
"""Extract SpacerDB records for one cohort through remote range requests.

The full DuckDB file stays on https://spacers.jgi.doe.gov/s3-gateway/.
Queries filter by library or identifier lists. Each stage is cached and skipped
if its Parquet file already exists.
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_URL = "https://spacers.jgi.doe.gov/s3-gateway/global_crispr_db_full_2026-05-20.duckdb"
LOG = ROOT / "logs" / "stage5_extraction.json"


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(ROOT / "data/cache/duckdb/probe.duckdb"))
    con.execute("SET memory_limit='4GB'")
    con.execute(f"SET temp_directory='{(ROOT / 'data/cache/duckdb/tmp').as_posix()}'")
    con.execute(f"SET extension_directory='{(ROOT / 'data/cache/duckdb/extensions').as_posix()}'")
    con.execute("SET http_timeout=120")
    con.execute("LOAD httpfs")
    con.execute(f"ATTACH IF NOT EXISTS '{DB_URL}' AS spacer (READ_ONLY)")
    return con


def log_step(steps: list[dict], name: str, started: float, **extra) -> None:
    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1)
    item = {"step": name, "seconds": round(time.time() - started, 2), "max_rss_mb": rss_mb, **extra}
    steps.append(item)
    print(f"{name} {item['seconds']}s {extra}", flush=True)
    LOG.write_text(json.dumps(steps, indent=2))


def fetch_spacers(con, runs: list[str], dest: Path, steps: list[dict]) -> pd.DataFrame:
    """Query spacer_tbl in batches of 12 libraries.

    A single predicate with hundreds of accessions stalled without returning
    rows. Batches of this size returned the Willmann pilot in seconds, and
    each batch is cached so a stopped run can resume.
    """
    if dest.exists():
        frame = pd.read_parquet(dest)
        print(f"cache {dest.name} {len(frame)}", flush=True)
        return frame
    batch_dir = dest.parent / f"{dest.stem}_batches"
    batch_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    frames = []
    batch_size = 12
    for offset in range(0, len(runs), batch_size):
        chunk = runs[offset:offset + batch_size]
        part = batch_dir / f"batch_{offset:04d}.parquet"
        if part.exists():
            frames.append(pd.read_parquet(part))
            print(f"cache {part.name}", flush=True)
            continue
        values = ",".join("('" + run.replace("'", "") + "')" for run in chunk)
        frame = con.execute(
            f"""
            SELECT library AS run_accession, spacer_id, spacer_sequence, spacer_length,
                   spacer_coverage, warning, crispr_repeat, hq
            FROM spacer.spacer_tbl
            WHERE library IN (SELECT * FROM (VALUES {values}) t(run))
            """
        ).fetchdf()
        frame.to_parquet(part, index=False)
        frames.append(frame)
        print(f"  spacer_tbl {offset + len(chunk)}/{len(runs)} rows {len(frame)}", flush=True)
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    result.to_parquet(dest, index=False)
    log_step(steps, "spacer_tbl", started, rows=int(len(result)), runs=len(runs), batch_size=batch_size)
    return result


def fetch_sample_index(con, runs: list[str], dest: Path, steps: list[dict]) -> pd.DataFrame:
    if dest.exists():
        frame = pd.read_parquet(dest)
        print(f"cache {dest.name} {len(frame)}", flush=True)
        return frame
    started = time.time()
    frames = []
    batch_size = 12
    for offset in range(0, len(runs), batch_size):
        chunk = runs[offset:offset + batch_size]
        values = ",".join("('" + run.replace("'", "") + "')" for run in chunk)
        frame = con.execute(
            f"""
            SELECT sra_run AS run_accession, library, biosample, bioproject
            FROM spacer.sample_tbl
            WHERE sra_run IN (SELECT * FROM (VALUES {values}) t(run))
            """
        ).fetchdf()
        frames.append(frame)
        print(f"  sample_tbl {offset + len(chunk)}/{len(runs)} rows {len(frame)}", flush=True)
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    result.to_parquet(dest, index=False)
    log_step(steps, "sample_tbl", started, rows=int(len(result)), runs=len(runs))
    return result


def batched_query(con, sql_prefix: str, ids: list[str], batch_size: int, label: str, steps: list[dict]) -> pd.DataFrame:
    frames = []
    started = time.time()
    for offset in range(0, len(ids), batch_size):
        chunk = ids[offset:offset + batch_size]
        placeholders = ",".join(["?"] * len(chunk))
        piece = con.execute(sql_prefix + f" IN ({placeholders})", chunk).fetchdf()
        frames.append(piece)
        print(f"  {label} {offset + len(chunk)}/{len(ids)} rows {len(piece)}", flush=True)
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    log_step(steps, label, started, rows=int(len(result)), n_ids=len(ids), batch_size=batch_size)
    return result


def extract(cohort: str, runs: list[str]) -> None:
    out = ROOT / "data/processed"
    out.mkdir(parents=True, exist_ok=True)
    steps_path = ROOT / "logs" / f"stage5_{cohort}_steps.json"
    steps = json.loads(steps_path.read_text()) if steps_path.exists() else []
    con = connect()
    sample_path = ROOT / "data/cache/duckdb" / f"{cohort}_sample_tbl.parquet"
    sample_index = fetch_sample_index(con, runs, sample_path, steps)
    resolved = set(sample_index["run_accession"]) if len(sample_index) else set()
    overlap = pd.read_csv(ROOT / "results/sample_overlap.tsv", sep="\t", dtype=str)
    listed = set(overlap.loc[overlap["overlap_status"] == "Processed by the original study", "run_accession"])
    spacers_path = ROOT / "data/cache/duckdb" / f"{cohort}_spacers_raw.parquet"
    spacers = fetch_spacers(con, runs, spacers_path, steps)
    found = set(spacers["run_accession"]) if len(spacers) else set()
    status = pd.DataFrame({"run_accession": runs})
    status["listed_in_roux"] = status["run_accession"].map(lambda run: "yes" if run in listed else "no")
    status["resolved_in_sample_tbl"] = status["run_accession"].map(lambda run: "yes" if run in resolved else "no")
    status["spacer_query"] = "succeeded"
    status["n_spacers"] = status["run_accession"].map(spacers["run_accession"].value_counts()).fillna(0).astype(int) if len(spacers) else 0
    hq_counts = spacers.loc[spacers["hq"] == 1, "run_accession"].value_counts() if len(spacers) else pd.Series(dtype=int)
    status["n_hq_spacers"] = status["run_accession"].map(hq_counts).fillna(0).astype(int)
    status["spacer_state"] = status.apply(
        lambda row: "high_quality_spacers" if row.n_hq_spacers else ("spacers_without_high_quality" if row.n_spacers else "no_spacer_rows_returned"),
        axis=1,
    )
    unresolved = ~status["run_accession"].isin(found) & ~status["run_accession"].isin(resolved)
    status.loc[unresolved, "spacer_state"] = "unresolved_identifier"
    status.loc[unresolved, "spacer_query"] = "identifier_not_in_sample_tbl"

    cluster_path = ROOT / "data/cache/duckdb" / f"{cohort}_clusters.parquet"
    if cluster_path.exists():
        clusters = pd.read_parquet(cluster_path)
    else:
        clusters = batched_query(
            con,
            "SELECT cluster_id, spacer_id FROM spacer.spacer_clusters WHERE spacer_id",
            sorted(set(spacers["spacer_id"])),
            2000,
            f"{cohort}_clusters",
            steps,
        )
        clusters.to_parquet(cluster_path, index=False)
    repeat_path = ROOT / "data/cache/duckdb" / f"{cohort}_repeats.parquet"
    if repeat_path.exists():
        repeats = pd.read_parquet(repeat_path)
    else:
        repeats = batched_query(
            con,
            "SELECT repeat_cluster, type, lca_full, lca_genus, lca_class FROM spacer.repeat_tbl WHERE repeat_cluster",
            sorted(set(spacers["crispr_repeat"].dropna())),
            500,
            f"{cohort}_repeats",
            steps,
        )
        repeats.to_parquet(repeat_path, index=False)

    merged = spacers.merge(clusters, on="spacer_id", how="left").merge(
        repeats, left_on="crispr_repeat", right_on="repeat_cluster", how="left"
    )
    meta = pd.read_csv(ROOT / "data/metadata/samples_curated.tsv", sep="\t", dtype=str)
    runs_map = pd.read_csv(ROOT / "data/metadata/run_to_sample.tsv", sep="\t", dtype=str)
    meta = runs_map.merge(meta, on=["study_id", "biological_sample_id", "subject_id"], how="left")
    merged = merged.merge(
        meta[["run_accession", "study_id", "biological_sample_id", "subject_id", "study_day"]],
        on="run_accession",
        how="left",
    )
    merged["quality_flag"] = merged["hq"].map(lambda value: "high_quality" if value == 1 else "not_high_quality")
    result = merged.rename(columns={
        "cluster_id": "cluster_id",
        "type": "crispr_type",
        "lca_full": "host_taxonomy",
        "study_day": "sampling_day",
    })[
        ["study_id", "run_accession", "biological_sample_id", "subject_id", "sampling_day",
         "spacer_id", "cluster_id", "spacer_sequence", "spacer_length", "spacer_coverage",
         "crispr_repeat", "crispr_type", "host_taxonomy", "quality_flag", "warning"]
    ]
    result_path = out / f"{cohort}_spacers.parquet"
    result.to_parquet(result_path, index=False)
    status.to_csv(ROOT / "results" / f"{cohort}_run_resolution.tsv", sep="\t", index=False)

    if "--spacers-only" in sys.argv:
        steps_path.write_text(json.dumps(steps, indent=2))
        print(f"wrote {result_path} rows {len(result)}; hit tables skipped", flush=True)
        return
    cluster_ids = sorted(set(result["cluster_id"].dropna()))
    for kind, table, info_table, info_key, info_cols in [
        ("virus", "imgvr_hits", "imgvr_info", "uvig", "uvig, votu, taxonomy_full, class, quality, length"),
        ("plasmid", "imgpr_hits", "imgpr_info", "plasmid_id", "plasmid_id, full_plasmid_id, host_taxonomy, length, ecosystem"),
    ]:
        hit_path = out / f"{cohort}_{kind}_hits.parquet"
        if hit_path.exists():
            print(f"cache {hit_path.name}", flush=True)
            continue
        hits = batched_query(
            con,
            f"SELECT cluster_id, target_id, n_mismatches, protospacer, hit_start, hit_end, hit_strand FROM spacer.{table} WHERE cluster_id",
            cluster_ids,
            400,
            f"{cohort}_{kind}_hits",
            steps,
        )
        if len(hits):
            targets = sorted(set(hits["target_id"].dropna()))
            info = batched_query(
                con,
                f"SELECT {info_cols} FROM spacer.{info_table} WHERE {info_key}",
                targets,
                400,
                f"{cohort}_{kind}_info",
                steps,
            )
            hits = hits.merge(info, left_on="target_id", right_on=info_key, how="left")
        hits.to_parquet(hit_path, index=False)
    steps_path.write_text(json.dumps(steps, indent=2))
    print(f"wrote {result_path} rows {len(result)}", flush=True)


def cohort_runs(study_id: str) -> list[str]:
    runs = pd.read_csv(ROOT / "data/metadata/run_to_sample.tsv", sep="\t", dtype=str)
    return sorted(runs.loc[runs["study_id"] == study_id, "run_accession"])


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "willmann"
    study = {"willmann": "Willmann_2015", "anthony": "Anthony_2022"}[name]
    extract(name, cohort_runs(study))

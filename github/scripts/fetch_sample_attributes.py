#!/usr/bin/env python3
"""Download ENA sample XML for shotgun runs and cache BioSample attributes.

Amplicon and RNA-seq samples are not fetched. Their exclusion is recorded
from the ENA run table alone.
"""

from __future__ import annotations

import csv
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from xml.etree import ElementTree as ET

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())
ENA_DIR = ROOT / CONFIG["paths"]["ena_dir"]
OUT_DIR = ROOT / CONFIG["paths"]["ncbi_dir"] / "samples"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG = ROOT / "logs" / "sample_attributes.log"
SKIP_STRATEGY = {"AMPLICON", "RNA-SEQ", "MIRNA-SEQ", "NCRNA-SEQ"}


def local(tag: str) -> str:
    return tag.split("}")[-1]


def fetch(accession: str) -> tuple[str, dict[str, str], str]:
    dest = OUT_DIR / f"{accession}.json"
    if dest.exists() and dest.stat().st_size > 2:
        payload = json.loads(dest.read_text())
        return accession, payload.get("attributes", {}), payload.get("status", "cached")
    url = f"https://www.ebi.ac.uk/ena/browser/api/xml/{accession}"
    last = "not_requested"
    for attempt in range(1, 4):
        proc = subprocess.run(
            ["curl", "-fsSL", "--max-time", "40", url],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and proc.stdout.strip().startswith("<"):
            attrs: dict[str, str] = {}
            root = ET.fromstring(proc.stdout)
            for node in root.iter():
                if local(node.tag) != "SAMPLE_ATTRIBUTE":
                    continue
                tag = value = ""
                for child in list(node):
                    name = local(child.tag)
                    text = (child.text or "").strip()
                    if name == "TAG":
                        tag = text
                    elif name == "VALUE":
                        value = text
                if tag:
                    attrs[tag] = value
            dest.write_text(json.dumps({"accession": accession, "status": "ok", "attributes": attrs}))
            return accession, attrs, "ok"
        last = f"curl_rc={proc.returncode}"
        time.sleep(0.4 * attempt)
    dest.write_text(json.dumps({"accession": accession, "status": last, "attributes": {}}))
    return accession, {}, last


def samples_needed() -> dict[str, set[str]]:
    needed: dict[str, set[str]] = {}
    for study in CONFIG["studies"]:
        path = ENA_DIR / f"{study['bioproject']}.runs.tsv"
        if not path.exists():
            continue
        keep: set[str] = set()
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                strategy = (row.get("library_strategy") or "").upper()
                if strategy in SKIP_STRATEGY:
                    continue
                sample = row.get("sample_accession") or ""
                if sample:
                    keep.add(sample)
        needed[study["bioproject"]] = keep
    return needed


def main() -> None:
    needed = samples_needed()
    accessions = sorted({acc for group in needed.values() for acc in group})
    print(f"samples_to_fetch {len(accessions)}", flush=True)
    failures = []
    done = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch, acc) for acc in accessions]
        for future in as_completed(futures):
            acc, _attrs, status = future.result()
            done += 1
            if status not in {"ok", "cached"}:
                failures.append(f"{acc}\t{status}")
            if done % 200 == 0 or done == len(accessions):
                print(f"progress {done}/{len(accessions)} failures {len(failures)}", flush=True)
    LOG.write_text("\n".join(failures) + ("\n" if failures else ""))
    manifest = {bp: sorted(samples) for bp, samples in needed.items()}
    (OUT_DIR / "_manifest.json").write_text(json.dumps(manifest))
    print(f"failures {len(failures)} log {LOG}", flush=True)


if __name__ == "__main__":
    main()

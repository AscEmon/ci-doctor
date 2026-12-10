#!/usr/bin/env python3
"""Build the Zenodo data package for Paper 1.

Copies ONLY the redacted logs of labeled jobs plus label/eval files.
Never copies cidoc.db, cache/, labels.jsonl.bak, or unlabeled logs.

Usage (from repo root):  python3 scripts/build_data_package.py
"""
import csv, hashlib, json, re, shutil, sys
from pathlib import Path

ROOT = Path.cwd()
DATA = ROOT / "data"
OUT = ROOT / "dist" / "ci-doctor-paper1-data-v1.0"
EXPECTED = 232

LABEL_FILES = [
    "labels.jsonl", "labels_frozen_2026-11-29.jsonl", "labels_adjudicated.jsonl",
    "labels_najmun.jsonl", "sample_najmun.json",
    "labels_llm-oai-qwen2-5-14b.jsonl", "labels_llm-oai-qwen2-5-7b.jsonl",
]
ID_KEYS = ("job_id", "id", "job")


def job_id(rec):
    for k in ID_KEYS:
        if rec.get(k) is not None:
            return str(rec[k])
    return None


def main():
    if OUT.exists():
        sys.exit(f"{OUT} already exists; move it away first.")
    rows = [json.loads(l) for l in (DATA / "labels.jsonl").read_text().splitlines() if l.strip()]
    recs = {job_id(r): r for r in rows}
    recs.pop(None, None)
    skipped = [j for j, r in recs.items() if r.get("category") == "skip"]
    recs = {j: r for j, r in recs.items() if r.get("category") != "skip"}
    print(f"labeled jobs: {len(recs)} (excluded {len(skipped)} 'skip' rows)")

    # Index log files by any long digit run in the file name (job IDs).
    index = {}
    for p in (DATA / "logs").rglob("*"):
        if p.is_file():
            for d in re.findall(r"\d{8,}", p.name):
                index.setdefault(d, []).append(p)

    missing = [j for j in recs if j not in index]
    if missing:
        print(f"ERROR: no log file for {len(missing)} jobs, e.g. {missing[:5]}")
        sys.exit(1)

    (OUT / "logs").mkdir(parents=True)
    manifest = []
    for j, r in sorted(recs.items()):
        for src in index[j]:
            rel = src.relative_to(DATA / "logs")
            dst = OUT / "logs" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            manifest.append({
                "job_id": j,
                "repo": rel.parts[0].replace("__", "/", 1),
                "run_id": r.get("run_id", ""),
                "split": r.get("split") or "dev",
                "log_file": f"logs/{rel.as_posix()}",
                "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
            })

    (OUT / "labels").mkdir()
    for name in LABEL_FILES:
        if (DATA / name).exists():
            shutil.copy2(DATA / name, OUT / "labels" / name)
        else:
            print(f"warning: {name} not found, skipped")
    shutil.copytree(ROOT / "docs" / "frozen", OUT / "labels" / "frozen")
    shutil.copytree(DATA / "eval_runs", OUT / "eval_runs")

    with open(OUT / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)

    jobs = {m["job_id"] for m in manifest}
    print(f"jobs copied: {len(jobs)}  log files: {len(manifest)}")
    print(f"package: {OUT}")
    if len(jobs) != EXPECTED:
        print(f"WARNING: expected {EXPECTED} jobs. Check before uploading.")


if __name__ == "__main__":
    main()

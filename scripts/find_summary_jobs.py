"""List test2 jobs that look like summary/aggregator jobs (they fail because another job failed).

Read-only: it opens data/labels.jsonl and data/cidoc.db and changes nothing.
Usage: uv run python find_summary_jobs.py
"""

import json
import re
import sqlite3
from pathlib import Path

DATA = Path("data")

# Root-cause wording that points at another job, not this one.
CAUSE = re.compile(
    r"another job|other jobs?|dependent jobs?|needed jobs?|upstream jobs?|summary|aggregat"
    r"|required (?:job|check)|\bneeds\b|because .* job .* failed",
    re.IGNORECASE,
)
# Job names typical of summary jobs (wider than the miner's filter on purpose).
NAME = re.compile(
    r"result|success|green|gate|summary|status|check[-_ ]?all|all[-_ ]?checks"
    r"|conclusion|ci[-_ ]?done",
    re.IGNORECASE,
)


def latest_test2_labels():
    labels = {}
    with open(DATA / "labels.jsonl") as f:
        for line in f:
            row = json.loads(line)
            if row.get("split") == "test2":
                labels[row["job_id"]] = row  # later lines win (edits append)
    return {j: r for j, r in labels.items() if r.get("category") != "skip"}


labels = latest_test2_labels()
con = sqlite3.connect(DATA / "cidoc.db")
names = {}
for job_id, job_name, steps in con.execute("SELECT job_id, job_name, failed_steps FROM failures"):
    names[job_id] = (job_name or "", steps or "[]")

hits = []
for job_id, row in labels.items():
    job_name, steps = names.get(job_id, ("", "[]"))
    reasons = []
    if CAUSE.search(row.get("root_cause") or ""):
        reasons.append("root cause")
    if NAME.search(job_name):
        reasons.append("job name")
    if reasons:
        hits.append(
            (job_id, row["category"], job_name, ", ".join(reasons), row.get("root_cause", ""))
        )

print(f"{len(labels)} test2 labels checked; {len(hits)} look like summary jobs:\n")
for job_id, cat, name, why, cause in hits:
    print(f"{job_id}  {cat:20} job='{name}'  [{why}]")
    print(f"    {cause[:150]}")
print("\nCheck each one by eye: a match is a hint, not proof.")

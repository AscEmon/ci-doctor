"""For each job where two runs differ in correctness, say whether run B called a tool."""

import json
import sys


def load(path):
    with open(path) as f:
        data = json.load(f)
    out = {}
    for it in data["items"]:
        res = it.get("result") or {}
        diag = res.get("diagnosis") or {}
        traj = res.get("trajectory") or {}
        out[it["job_id"]] = {
            "gold": it["gold"],
            "pred": diag.get("category"),
            "tools": len(traj.get("tool_calls", [])),
        }
    return out


a, b = load(sys.argv[1]), load(sys.argv[2])
rows = {"fixed": [0, 0], "broke": [0, 0]}  # [with tools, without tools]
for job, x in a.items():
    y = b.get(job)
    if y is None:
        continue
    ra, rb = x["pred"] == x["gold"], y["pred"] == y["gold"]
    if ra == rb:
        continue
    kind = "fixed" if rb else "broke"
    rows[kind][0 if y["tools"] else 1] += 1
    print(
        f"{job}  {kind:5}  gold={x['gold']:22} A={x['pred']!s:22}"
        f" B={y['pred']!s:22} B tools={y['tools']}"
    )
for kind, (w, wo) in rows.items():
    print(f"{kind}: {w} with tool calls, {wo} without")

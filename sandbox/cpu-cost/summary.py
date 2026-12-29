"""Check repetitions and recalculate the deployment table. No third-party modules."""
import csv
import json
from pathlib import Path
from statistics import median
import sys

VARIANTS = ("full", "fisher", "fisher32", "gru")


def compute(source):
    data = json.loads(source.read_text(encoding="utf-8"))
    runs = data["runs"]
    targets = {(b, v) for b in range(1, 5) for v in VARIANTS}
    if len(runs) != 16 or {(r["block"], r["variant"]) for r in runs} != targets:
        raise ValueError("Missing or duplicated runs")
    positions = set()
    for i, row in enumerate(runs):
        b = row["block"]
        positions.add((row["variant"], i % 4))
        if (b != 1+i//4 or row["probe_arm"] != int(b in (2, 4))
                or len(row["warm"]) != 1000 or len(row["model"]) != 250
                or min(row["warm"] + row["model"]) <= 0 or row["boot"] <= 0
                or not 0 < row["rss"] <= row["peak"]
                or not 0 <= row["mismatch"] <= 1001
                or (row["variant"] != "fisher32" and row["mismatch"])):
            raise ValueError("Bad measurements or reference drift")
    if len(positions) != 16:
        raise ValueError("Variant order not balanced")
    for v in VARIANTS:
        a = [r for r in runs if r["variant"] == v]
        sizes = data["sizes"][v]
        boot = [r["boot"]/1e6 for r in a]
        p50 = [median(r["warm"])/1e6 for r in a]
        p95 = [sorted(r["warm"])[949]/1e6 for r in a]
        core = [median(r["model"])/1e6 for r in a]
        yield dict(variant=v, file_bytes=sizes["bytes"], array_bytes=sizes["raw"],
                   first_ms=round(median(boot), 2), min_first_ms=round(min(boot), 2),
                   max_first_ms=round(max(boot), 2), median_ms=round(median(p50), 4),
                   p95_ms=round(median(p95), 4), model_ms=round(median(core), 4),
                   working_MiB=round(median(r["rss"] for r in a)/2**20, 2),
                   peak_MiB=round(max(r["peak"] for r in a)/2**20, 2),
                   mismatch=sum(r["mismatch"] for r in a))


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("times.json")
    rows = list(compute(path))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

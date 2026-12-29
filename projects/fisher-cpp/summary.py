"""Audit input counts and print the six-block results. Standard library only."""
import csv
from pathlib import Path
import json
import sys
from statistics import median
from itertools import product, permutations

HERE = Path(__file__).resolve().parent
NAMES = ("cpp", "fisher32", "gru")


def check_parity(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    sizes = {"am": 5499, "hd": 5090}
    remaining = set(product(sizes, ("original", "cafe15", "traffic15", "cafe5", "traffic5")))
    for row in rows:
        remaining.remove((row["corpus"], row["condition"]))
        if (int(row["clips"]) != sizes[row["corpus"]] or
                any(int(row[k]) for k in ("route_mismatch", "digit_mismatch", "either_mismatch"))):
            raise ValueError("Unexpected mismatch or input count")
    if remaining:
        raise ValueError("Missing conditions")
    print("Route and digit agreement:", sum(int(r["clips"]) for r in rows))
    return {(r["corpus"], r["condition"]): int(r["clips"]) for r in rows}


def reference_accuracy(counts, sizes):
    """Join the seed-17 aggregate errors only after checking decision agreement."""
    with counts.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["seed"] == "17" and r["model"] == "regional"]
    seen = set()
    print("Previous regional Fisher, seed 17 (correct / total):")
    for corpus in ("am", "hd"):
        correct = total = 0
        for condition in ("original", "cafe15", "traffic15", "cafe5", "traffic5"):
            subset = [r for r in rows if (r["corpus"], r["test"]) == (corpus, condition)]
            n = sum(int(r["n"]) for r in subset)
            if n != sizes[corpus, condition]:
                raise ValueError("Unexpected reference count")
            for r in subset:
                key = (corpus, condition, r["speaker"])
                if key in seen or not 0 <= int(r["adaptive"]) <= int(r["n"]):
                    raise ValueError("Invalid speaker error count")
                seen.add(key)
            hits = n - sum(int(r["adaptive"]) for r in subset)
            print(f"{corpus} {condition:10} {hits:5} / {n:5}   {100*hits/n:.2f}%")
            correct += hits
            total += n
        print(f"{corpus} all        {correct:5} / {total:5}   {100*correct/total:.2f}%")


def timings(file):
    runs = json.loads(file.read_text(encoding="utf-8"))["runs"]
    if len(runs) != 18:
        raise ValueError("Expected six rounds")
    orders = set()
    for block in range(6):
        group = runs[block*3:block*3+3]
        orders.add(tuple(r["variant"] for r in group))
        for r in group:
            if (r["block"] != block+1 or r["probe_arm"] != block%2 or r["mismatch"]
                    or not 0 < r["rss"] <= r["peak"] or r["boot"] <= 0
                    or len(r["warm"]) != 1000 or min(r["warm"]) <= 0):
                raise ValueError("Bad timing record or prediction mismatch")
    if orders != set(permutations(NAMES)):
        raise ValueError("Run order imbalance")
    print("Variant      first ms   warm ms    P95 ms   peak MiB  median RSS MiB")
    values = {}
    for name in NAMES:
        group = [r for r in runs if r["variant"] == name]
        boot = median(r["boot"] for r in group)/1e6
        p50 = median(median(r["warm"]) for r in group)/1e6
        p95 = median(sorted(r["warm"])[949] for r in group)/1e6
        peak = max(r["peak"] for r in group)/2**20
        rss = median(r["rss"] for r in group)/2**20
        values[name] = (boot, p50, peak)
        print(f"{name:<12} {boot:8.2f} {p50:9.4f} {p95:9.4f} {peak:10.2f} {rss:15.2f}")
        print("  Per-round medians, ms:", [round(median(r["warm"])/1e6,4) for r in group])
    for v in NAMES[1:]:
        print(v, "divided by cpp, first, warm, peak:", [round(a/b,2) for a,b in zip(values[v], values["cpp"])])


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    sizes = check_parity(folder / "parity.csv")
    reference_accuracy(HERE.parents[1] / "sandbox/adaptive-noise/counts.csv", sizes)
    timings(folder / "times.json")

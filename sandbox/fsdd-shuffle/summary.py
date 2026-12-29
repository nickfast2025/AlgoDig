"""Summarize held-out errors, giving each speaker one vote per condition."""
from pathlib import Path
import csv
from statistics import mean


def summarize(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["fold"]) for r in rows] == list(range(1, 7))
    assert all(int(r["n"]) == 500 for r in rows)
    print(path.name)
    for name in ("whole", "contiguous", "shared", "independent"):
        columns = [name] if name in rows[0] else [f"{name}_{i}" for i in (17,29,43,71,101)]
        counts = [[int(row[c]) for c in columns] for row in rows]
        assert all(0 <= n <= 500 for fold in counts for n in fold)
        totals = [sum(c) for c in zip(*counts)]
        accuracy = 100 * (1 - mean(totals) / 3000)
        folds = [round(mean(v), 1) for v in counts]
        print(f"{name:12} {accuracy:.4f}%  errors {totals}  mean by speaker {folds}")
    print()


if __name__ == "__main__":
    for order in ("digest", "path"):
        summarize(Path(__file__).with_name(order + ".csv"))

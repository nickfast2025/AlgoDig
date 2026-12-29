"""Recalculate every paired contrast in the report. Standard library only."""
import csv
from itertools import product
from pathlib import Path
import sys

MODELS = ("whole", "regional", "bigru")
TESTS = ("original", "white15", "pink15", "white5")
ARMS = ("single", "duplicate", "augmented")
SEEDS = (17, 29, 43)
FOLDS = range(1, 7)


def check(path):
    with path.open(encoding="utf-8") as f:
        data = [{k: v if k in ("test", "model") else int(v) for k, v in row.items()}
                for row in csv.DictReader(f)]
    expected = set(product(FOLDS, SEEDS, MODELS, TESTS))
    keys = {(r["fold"], r["seed"], r["model"], r["test"]) for r in data}
    if keys != expected or len(data) != len(expected):
        raise ValueError("Incomplete or repeated result rows")
    for r in data:
        if (r["n"] != 500 or any(not 0 <= r[a] <= 500 for a in ARMS)
                or not 0 <= r["fixed"] <= r["duplicate"]
                or not 0 <= r["broken"] <= 500-r["duplicate"]
                or r["duplicate"]-r["augmented"] != r["fixed"]-r["broken"]):
            raise ValueError(f"Inconsistent counts: {r}")
    for m in MODELS[:2]:
        for f in FOLDS:
            errors = {(r["single"], r["duplicate"]) for r in data
                      if (r["fold"], r["model"], r["test"]) == (f, m, "original")}
            if len(errors) != 1:
                raise ValueError("Unstable deterministic baseline")
    return data


def summarize(data):
    print("Accuracies in %, augmented minus duplicate in pp. "
          "Positive fold counts = fewer errors across three seeds.")
    print("model      test      single    dup    aug    gain   "
          "seed gains (17,29,43)     fold net counts (1-6)      fixed/broken")
    for m, t in product(MODELS, TESTS):
        group = [r for r in data if r["model"] == m and r["test"] == t]
        n = sum(r["n"] for r in group)
        def total(k):
            return sum(r[k] for r in group)
        def net(key, value):
            return sum(r["fixed"] - r["broken"] for r in group if r[key] == value)
        scores = [100*(n-total(a))/n for a in ARMS]
        by_seed = [net("seed", s) / 30 for s in SEEDS]
        by_fold = [net("fold", f) for f in FOLDS]
        gain = (total("fixed") - total("broken")) * 100 / n
        print(f"{m:<10} {t:<9} " + " ".join(f"{x:6.2f}" for x in scores) +
              f" {gain:+7.2f}  " + " ".join(f"{x:+6.2f}" for x in by_seed) +
              "   " + " ".join(f"{x:4d}" for x in by_fold) +
              f"   {total('fixed')}/{total('broken')}")
        if t == "original" and m in MODELS[:2]:
            count = total("single") // len(SEEDS)
            ref = {"whole": 342, "regional": 304}[m]
            print(f"  Clean errors {count}, previous shuffle experiment {ref}.")


def disagreement(path, data):
    with path.open(encoding="utf-8") as f:
        pairs = [{k: v if k == "test" else int(v) for k, v in row.items()}
                 for row in csv.DictReader(f)]
    expected = set(product(FOLDS, SEEDS, TESTS))
    reference = {(r["fold"], r["seed"], r["test"], r["model"]): r for r in data}
    for row in pairs:
        key = (row["fold"], row["seed"], row["test"])
        expected.remove(key)
        f = reference[key + ("regional",)]
        g = reference[key + ("bigru",)]
        a, b, c, d = [row[k] for k in ("fisher_only", "gru_only", "both_correct", "both_wrong")]
        if not (min(a, b, c, d) >= 0 and a+b+c+d == row["n"] == 500
                and b+d == f["augmented"] and a+d == g["augmented"]):
            raise ValueError("Inconsistent paired counts")
    if expected:
        raise ValueError("Missing paired counts")
    print("Post-hoc comparison after augmentation, summed over repeated runs:")
    for t in TESTS:
        rows = [r for r in pairs if r["test"] == t]
        print(t, {k: sum(r[k] for r in rows)
                  for k in ("fisher_only", "gru_only", "both_correct", "both_wrong")})


if __name__ == "__main__":
    default = Path(__file__).with_name("counts.csv")
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else default
    data = check(path)
    summarize(data)
    disagreement(path.with_suffix(".paired.csv"), data)

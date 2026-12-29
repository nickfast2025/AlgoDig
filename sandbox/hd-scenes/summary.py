"""Audit Heidelberg scene counts and report paired accuracy differences."""
import csv
from itertools import product
from pathlib import Path
from statistics import mean
import sys


SPEAKERS = range(1, 13)
SEEDS = (17, 29, 43)
MODELS = ("whole", "regional", "bigru")
TESTS = ("original", "cafe15", "traffic15", "cafe5", "traffic5")
ARMS = ("single", "duplicate", "augmented")
FIELDS = ("speaker", "seed", "model", "test", "n", *ARMS, "fixed", "broken")
CLIPS = 5090


def check(path):
    pending = set(product(MODELS, TESTS, SEEDS, SPEAKERS))
    rows = {}
    sizes = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Expected header {','.join(FIELDS)}")
        for line, raw in enumerate(reader, 2):
            if None in raw or None in raw.values():
                raise ValueError(f"Malformed CSV at line {line}")
            row = {k: v if k in ("model", "test") else int(v) for k, v in raw.items()}
            speaker, n = row["speaker"], row["n"]
            key = (row["model"], row["test"], row["seed"], speaker)
            if key not in pending:
                raise ValueError(f"Unexpected or repeated group on line {line}: {key}")
            pending.remove(key)
            if n <= 0 or sizes.setdefault(speaker, n) != n:
                raise ValueError(f"Inconsistent recording count for speaker {speaker}")
            if (any(not 0 <= row[arm] <= n for arm in ARMS)
                    or not 0 <= row["fixed"] <= row["duplicate"]
                    or not 0 <= row["broken"] <= n - row["duplicate"]
                    or row["duplicate"] - row["augmented"] != row["fixed"] - row["broken"]):
                raise ValueError(f"Inconsistent paired errors on line {line}: {key}")
            rows[key] = row
    if pending:
        raise ValueError(f"Missing {len(pending)} groups, including {min(pending)}")
    if sum(sizes.values()) != CLIPS:
        raise ValueError(f"Expected {CLIPS} recordings per seed, model and condition")
    return rows


def summarize(rows):
    print("Accuracy (%) weighted by recording. Changes in percentage points, "
          "augmented minus duplicate unless marked vs single.")
    print("Each seed reuses 5,090 clips. Speaker counts compare total errors across seeds. "
          "Macro gives each speaker equal weight.")
    print("model     test        single    dup    aug     gain   seed17  seed29  seed43"
          "   fewer/tie/more    macro   vs single")
    for model, test in product(MODELS, TESTS):
        group = [rows[model, test, seed, sp] for seed, sp in product(SEEDS, SPEAKERS)]
        n = sum(r["n"] for r in group)
        errors = {arm: sum(r[arm] for r in group) for arm in ARMS}
        scores = [100 * (n - errors[arm]) / n for arm in ARMS]
        net = {(r["seed"], r["speaker"]): r["fixed"] - r["broken"] for r in group}
        by_seed = [100 * sum(net[k, sp] for sp in SPEAKERS) / CLIPS for k in SEEDS]
        by_sp = {sp: sum(net[k, sp] for k in SEEDS) for sp in SPEAKERS}
        macro = mean(100 * v / (len(SEEDS) * rows[model, test, SEEDS[0], sp]["n"])
                     for sp, v in by_sp.items())
        fewer = sum(v > 0 for v in by_sp.values())
        more = sum(v < 0 for v in by_sp.values())
        counts = f"{fewer}/{len(SPEAKERS)-fewer-more}/{more}"
        gain = 100 * sum(by_sp.values()) / n
        vs_single = 100 * (errors["single"] - errors["augmented"]) / n
        print(f"{model:<9} {test:<10} " + " ".join(f"{s:6.2f}" for s in scores)
              + f" {gain:+8.2f} " + " ".join(f"{v:+7.2f}" for v in by_seed)
              + f" {counts:>15} {macro:+8.2f} {vs_single:+11.2f}")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("counts.csv")
    summarize(check(target))

"""Audit the paired counts and evaluate the fixed routing policy. Standard library only."""
import csv
from itertools import product
from pathlib import Path
from statistics import mean
import sys


SPEAKERS = {"hd": range(1, 13), "am": range(50, 61)}
CLIPS = {"hd": 5090, "am": 5499}
SEEDS = (17, 29, 43)
MODELS = ("whole", "regional", "bigru")
TESTS = ("original", "cafe15", "traffic15", "cafe5", "traffic5")
ARMS = ("duplicate", "augmented", "adaptive")
FIELDS = ("corpus", "speaker", "seed", "model", "test", "n", *ARMS,
          "switched", "fixed", "broken")


def check(path):
    expected = {(c, m, t, k, sp) for c, speakers in SPEAKERS.items()
                for m, t, k, sp in product(MODELS, TESTS, SEEDS, speakers)}
    rows, sizes, routes = {}, {}, {}
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Expected header {','.join(FIELDS)}")
        for line, record in enumerate(reader, 2):
            if None in record or None in record.values():
                raise ValueError(f"Malformed CSV on line {line}")
            row = {k: v if k in ("corpus", "model", "test") else int(v)
                   for k, v in record.items()}
            c, m, t, k, sp = key = tuple(row[q] for q in ("corpus", "model", "test", "seed", "speaker"))
            if key not in expected:
                raise ValueError(f"Unexpected or repeated group on line {line}: {key}")
            expected.remove(key)
            n, s, fixed, broken = (row[q] for q in ("n", "switched", "fixed", "broken"))
            if (n <= 0 or sizes.setdefault((c, sp), n) != n
                    or (c == "am" and n != (499 if sp == 58 else 500))):
                raise ValueError(f"Bad recording count on line {line}")
            # The same waveform must have the same decision for all models.
            route = c, t, None if t == "original" else k, sp
            if routes.setdefault(route, s) != s:
                raise ValueError(f"Switch count differs for identical inputs on line {line}")
            dup, aug, adaptive = (row[q] for q in ARMS)
            # Bound the number of switched clips on which both fixed arms erred.
            low = max(0, dup - fixed - (n-s), aug - broken - (n-s))
            high = min(s-fixed-broken, dup-fixed, aug-broken)
            if (any(not 0 <= v <= n for v in (dup, aug, adaptive, s, fixed, broken))
                    or dup-adaptive != fixed-broken or low > high):
                raise ValueError(f"Impossible paired counts on line {line}")
            rows[key] = row
    if expected:
        raise ValueError(f"Missing {len(expected)} groups, including {min(expected)}")
    for c, speakers in SPEAKERS.items():
        if sum(sizes[c, sp] for sp in speakers) != CLIPS[c]:
            raise ValueError(f"Unexpected total for {c}")
    return rows


def accuracy(rows):
    n = sum(r["n"] for r in rows)
    return [100 * (n - sum(r[a] for r in rows)) / n for a in ARMS]


def random_control(rows):
    """One routing probability per seed over all five equally sized conditions."""
    values = []
    for k in SEEDS:
        group = [r for r in rows if r["seed"] == k]
        dup, aug, _ = accuracy(group)
        p = sum(r["switched"] for r in group) / sum(r["n"] for r in group)
        values.append((1-p)*dup + p*aug)
    return mean(values)


def summarize(rows):
    print("Accuracy and switches in %. Changes in percentage points, adaptive minus fixed.")
    print("Seed changes and fewer/tie/more speakers compare with duplication.")
    print("Repeated trials share the original clips. The mean weights each condition equally.")
    for corpus, model in product(SPEAKERS, MODELS):
        speakers = SPEAKERS[corpus]
        print(f"\n{corpus} {model} ({CLIPS[corpus]} clips, {len(speakers)} speakers)")
        print("test          dup     aug    adapt    vsDup    vsAug   switch"
              "   seed17  seed29  seed43    fewer/tie/more")
        all_rows, errors = [], {}
        for t in TESTS:
            group = [rows[corpus, model, t, k, sp] for k, sp in product(SEEDS, speakers)]
            all_rows.extend(group)
            n = sum(r["n"] for r in group)
            d, a, g = errors[t] = [sum(r[arm] for r in group) for arm in ARMS]
            switched = 100 * sum(r["switched"] for r in group) / n
            net = {(r["seed"], r["speaker"]): r["fixed"]-r["broken"] for r in group}
            by_seed = [100 * sum(net[k, sp] for sp in speakers) / CLIPS[corpus] for k in SEEDS]
            by_sp = [sum(net[k, sp] for k in SEEDS) for sp in speakers]
            counts = f"{sum(v>0 for v in by_sp)}/{by_sp.count(0)}/{sum(v<0 for v in by_sp)}"
            print(f"{t:<10} " + " ".join(f"{v:7.2f}" for v in accuracy(group))
                  + f" {100*(d-g)/n:+8.2f} {100*(a-g)/n:+8.2f} {switched:8.2f} "
                  + " ".join(f"{v:+7.2f}" for v in by_seed) + f" {counts:>16}")
        dup, aug, adaptive = accuracy(all_rows)
        rand = random_control(all_rows)
        print(f"Mean       {dup:7.2f} {aug:7.2f} {adaptive:7.2f}    random {rand:.2f}"
              f"    adaptive minus random {adaptive-rand:+.2f} pp")
        clean = errors["original"]
        # Use counts for the decision even when rounded percentages look tied.
        passed = {"original": 1000*(clean[2]-clean[0]) <= 3*len(SEEDS)*CLIPS[corpus]}
        for t in ("cafe5", "traffic5"):
            d, a, g = errors[t]
            retained = (f"{100*(d-g)/(d-a):.2f}%" if d > a
                        else "undefined (no positive augmentation gain)")
            print(f"{t} retained gain {retained}")
            passed[t] = d > a and d > g and 5*(d-g) >= 4*(d-a)
        totals = [sum(col) for col in zip(*errors.values())]
        passed["mean"] = totals[2] < min(totals[:2])
        if (corpus, model) == ("am", "regional"):
            status = "PASS" if all(passed.values()) else "FAIL"
            print("Primary screen", status, " ".join(
                f"{name}={'PASS' if ok else 'FAIL'}" for name, ok in passed.items()))


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("counts.csv")
    summarize(check(path))

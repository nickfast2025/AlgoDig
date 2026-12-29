"""Check saved predictions, then score with the original archive. No fitting."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from prepare import MODELS, SEEDS, TESTS, ordered
from run import inputs, sha


def rows(archive, cache, paired):
    root = cache / "predictions"
    seal = json.loads((root / "seal.json").read_text(encoding="utf-8"))
    if inputs(cache) != seal["inputs"] or any(
        sha(root / f"pred_{i}.npy") != seal["predictions"][f"pred_{i}.npy"] for i in range(6)
    ):
        raise ValueError("Code, inputs or predictions changed after training")
    groups, labels = np.array([(group, digit) for _, group, digit, _ in ordered(archive)]).T
    np.testing.assert_array_equal(groups, np.load(cache / "groups.npy", allow_pickle=False))
    for fold in range(6):
        np.testing.assert_array_equal(labels[groups != fold],
                                      np.load(cache / f"train_{fold}.npy", allow_pickle=False))
        y = labels[groups == fold]
        pred = np.load(root / f"pred_{fold}.npy", allow_pickle=False)
        if pred.shape != (3, 3, 3, 4, 500) or pred.min() < 0 or pred.max() > 9:
            raise ValueError("Unexpected class predictions")
        for i, seed in enumerate(SEEDS):
            for k, test in enumerate(TESTS):
                fisher, gru = pred[i, 2, 1:, k]
                paired.append(dict(fold=fold+1, seed=seed, test=test, n=len(y),
                                   fisher_only=((fisher == y) & (gru != y)).sum(),
                                   gru_only=((fisher != y) & (gru == y)).sum(),
                                   both_correct=((fisher == y) & (gru == y)).sum(),
                                   both_wrong=((fisher != y) & (gru != y)).sum()))
            for j, model in enumerate(MODELS):
                for k, test in enumerate(TESTS):
                    single, dup, aug = pred[i, :, j, k] != y
                    yield dict(fold=fold+1, seed=seed, model=model, test=test, n=len(y),
                               single=single.sum(), duplicate=dup.sum(), augmented=aug.sum(),
                               fixed=(dup & ~aug).sum(), broken=(~dup & aug).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    paired = []
    data = list(rows(args.zip, args.cache, paired))
    for path, records in [(args.csv, data), (args.csv.with_suffix(".paired.csv"), paired)]:
        with path.open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        print(f"Wrote {len(records)} rows to {path.name}")

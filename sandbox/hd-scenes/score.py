"""Unseal predictions and pair by recording before making public count tables."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from dataset import hd_records, sha
from fit import manifest
from summary import ARMS, CLIPS, FIELDS, MODELS, SEEDS, TESTS, check, summarize


def rows(archive, cache):
    path = cache / "predictions"
    saved = json.loads((path / "seal.json").read_text(encoding="utf-8"))
    if saved["inputs"] != manifest(cache):
        raise ValueError("Code or features changed")
    if {p.name: sha(p) for p in path.glob("*.npy")} != saved["predictions"]:
        raise ValueError("Predictions changed")
    truth = sorted((key, person, digit) for key, person, digit, _ in hd_records(archive))
    ids, who, y = map(np.array, zip(*truth))
    np.testing.assert_array_equal(ids, np.load(cache / "ids.npy", allow_pickle=False))
    people = np.unique(who)
    if len(ids) != CLIPS or len(people) != 12:
        raise ValueError("Wrong HD population")
    for seed in SEEDS:
        pred = np.stack([np.load(path / f"{arm}_{seed}.npy", allow_pickle=False)
                         for arm in ARMS])
        if pred.shape != (len(ARMS), len(MODELS), len(TESTS), CLIPS):
            raise ValueError("Wrong axes")
        for fi, spk in enumerate(people, 1):
            sel = who == spk
            for j, model in enumerate(MODELS):
                for k, test in enumerate(TESTS):
                    native, dup, aug = pred[:, j, k, sel] != y[sel]
                    yield (fi, seed, model, test, int(sel.sum()), native.sum(),
                           dup.sum(), aug.sum(), (dup & ~aug).sum(), (~dup & aug).sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    opts = p.parse_args()
    data = list(rows(opts.archive, opts.cache))
    with opts.output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(data)
    summarize(check(opts.output))

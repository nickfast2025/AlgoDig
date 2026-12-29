"""Refit both Fisher models from prepared MSWC cepstra and compare archived predictions."""
import argparse
import csv
from pathlib import Path
import numpy as np
from fisher_words import FisherWords


def compare(prepared, reference):
    total = 0
    for path in sorted(Path(reference).glob("*.csv")):
        split = Path(prepared) / path.stem
        if not (split / "train/cep.npy").is_file():
            continue
        load = lambda f: np.load(split / f, allow_pickle=False)
        model = FisherWords().fit(load("train/cep.npy"), load("train/labels.npy"))
        results = model.predict(load("test/cep.npy"))
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if not np.array_equal(load("test/ids.npy"), [r["id"] for r in rows]):
            raise ValueError(f"ID mismatch for {path.stem}")
        diff = [int(np.sum(y != [int(r[k]) for r in rows]))
                for y, k in zip(results, ("fisher_global", "fisher_time"))]
        print(path.stem, len(rows), "different predictions (whole, regional):", *diff, flush=True)
        if any(diff):
            raise ValueError("Prediction mismatch. Check the environment and input version.")
        total += len(rows)
    if not total:
        raise ValueError("No matching tasks")
    print(f"{total} predictions matched for each model.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prepared")
    p.add_argument("reference")
    args = p.parse_args()
    compare(args.prepared, args.reference)

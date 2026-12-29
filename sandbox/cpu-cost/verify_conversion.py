"""Check the projection precision change over both complete seed-17 feature sets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "projects/fisher-words"))
from fisher_words import FisherWords, features

CONDITIONS = ("original", "cafe15_17", "traffic15_17", "cafe5_17", "traffic5_17")
KEYS = ("classes", "center", "scale", "mix", "mu", "var", "time_w")


def inspect_pair(models, full, arm):
    f = f"{arm}.npz"
    baseline = FisherWords.load(full / f)
    model = FisherWords()
    with np.load(models / "fisher" / f, allow_pickle=False) as a, \
         np.load(models / "fisher32" / f, allow_pickle=False) as b:
        if set(a.files) != set(KEYS) or set(b.files) != set(KEYS):
            raise ValueError("Unexpected arrays")
        for k in KEYS:
            native = getattr(baseline, k)
            expected = native.astype("f") if k == "time_w" else native
            np.testing.assert_array_equal(a[k], native, strict=True)
            np.testing.assert_array_equal(b[k], expected, strict=True)
            setattr(model, k, a[k])
        w32 = b["time_w"]
    return model, w32


def verify(models, full, cache, corpus):
    routes = np.load(cache / "original.npy", mmap_mode="r", allow_pickle=False)
    expected = {"hd": 5090, "am": 5499}[corpus]
    if len(routes) != expected:
        raise ValueError("Wrong corpus")
    changed = [0, 0]
    for index, arm in enumerate(("duplicate", "augmented")):
        model, w32 = inspect_pair(models, full, arm)
        ref = np.load(cache / "predictions" / f"{arm}_17.npy", allow_pickle=False)[1]
        if ref.shape != (5, expected):
            raise ValueError("Unexpected shape")
        with threadpool_limits(1):
            for key, known in zip(CONDITIONS, ref):
                cep = np.load(cache / f"{key}.npy", allow_pickle=False, mmap_mode="r")
                for j in range(0, expected, 64):
                    sl = slice(j, j+64)
                    _, h = model._encode(features(cep[sl]))
                    original = model.classes[(h @ model.time_w).argmax(1)]
                    smaller = model.classes[(h @ w32).argmax(1)]
                    np.testing.assert_array_equal(original, known[sl])
                    changed[index] += int((smaller != original).sum())
    return dict(corpus=corpus, checks_per_model=5*expected, duplicate_changed=changed[0],
                augmented_changed=changed[1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("models", "full", "hd", "am"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    with ProcessPoolExecutor(2) as pool:
        tasks = [pool.submit(verify, args.models, args.full, getattr(args, c), c)
                 for c in ("hd", "am")]
        for task in tasks:
            print(task.result(), flush=True)

"""Fit the fixed arms without opening the Heidelberg label archive."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits

from dataset import HERE, sha
from summary import ARMS, CLIPS, MODELS, SEEDS, TESTS
from fisher_words import FisherWords, _fingerprints, features


def manifest(cache):
    files = [HERE / f for f in ("PLAN.md", "fit.py", "dataset.py", "background.py", "summary.py")]
    files += [HERE.parent / "fsdd-noise" / f for f in ("prepare.py", "bigru.py")]
    files += [HERE.parents[1] / "projects/fisher-words" / f for f in ("fsdd_split.py", "fisher_words.py")]
    return {f.name: sha(f) for f in files + sorted(cache.glob("*.npy"))}


def fit(cache, arm, seed):
    from bigru import predict_gru
    start = monotonic()
    def load(name):
        return np.load(cache / (name + ".npy"), allow_pickle=False)
    source = load("train")
    y = load("train_y")
    if source.shape != (3000, 4, 28, 10) or not np.array_equal(np.bincount(y), [300]*10):
        raise ValueError("Invalid training source")
    x = source[:, 0].copy()
    if arm != "single":
        more = source[:, 0 if arm == "duplicate" else 1+SEEDS.index(seed)]
        x = np.concatenate([x, more])
        y = np.tile(y, 2)
    test = np.concatenate([load("original")] + [load(f"{key}_{seed}") for key in TESTS[1:]])
    if test.shape != (len(TESTS)*CLIPS, 28, 10):
        raise ValueError("Invalid evaluation grid")
    with threadpool_limits(1):
        fisher = FisherWords().fit(x, y)
        pred = np.empty((len(MODELS), len(test)), dtype=np.int8)
        for left in range(0, len(test), 500):
            sl = slice(left, left+500)
            if np.isin(_fingerprints(features(test[sl])), fisher.seen).any():
                raise ValueError("Train/test feature match")
            pred[:2, sl] = np.stack(fisher.predict(test[sl]))
        print("Fisher", arm, seed, round(monotonic()-start, 1), flush=True)
        pred[2] = predict_gru(x, y, test, seed)
    pred = pred.reshape(len(MODELS), len(TESTS), CLIPS)
    if pred.min() < 0 or pred.max() > 9:
        raise ValueError("Invalid prediction")
    np.save(cache / "predictions" / f"{arm}_{seed}.npy", pred)
    print("Saved", arm, seed, round(monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--jobs", type=int, default=2, choices=range(1, 7))
    opts = parser.parse_args()
    out = opts.cache / "predictions"
    out.mkdir(exist_ok=False)
    state = manifest(opts.cache)
    with ProcessPoolExecutor(opts.jobs) as pool:
        futures = [pool.submit(fit, opts.cache, arm, seed)
                   for arm, seed in product(reversed(ARMS), SEEDS)]
        for future in as_completed(futures):
            future.result()
    if manifest(opts.cache) != state:
        raise RuntimeError("Source or data changed during training")
    files = {p.name: sha(p) for p in sorted(out.glob("*.npy"))}
    (out / "seal.json").write_text(json.dumps(dict(inputs=state, predictions=files),
                                              indent=2), encoding="utf-8")
    print("Predictions sealed.")

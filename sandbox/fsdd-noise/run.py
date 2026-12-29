"""Fit the fixed grid. Save class predictions without reading test answers."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from prepare import ARMS, HERE, MODELS, SEEDS, TESTS
from fisher_words import FisherWords, _fingerprints, features


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(cache):
    code = [HERE / name for name in ("PLAN.md", "prepare.py", "run.py", "bigru.py")]
    code += [HERE.parents[1] / "projects/fisher-words" / name
             for name in ("fisher_words.py", "fsdd_split.py")]
    return {p.name: sha(p) for p in code + sorted(cache.glob("*.npy"))}


def fit_fold(cache, out, fold):
    from bigru import predict_gru
    start = time.monotonic()
    def read(key):
        return np.load(cache / f"{key}.npy", allow_pickle=False)
    train = read("groups") != fold
    y = read(f"train_{fold}")
    if train.sum() != len(y) or len(y) != 2500 or (~train).sum() != 500:
        raise ValueError("Unexpected fold sizes")
    x = read("original")
    clean = x[train]
    fitted = {}
    preds = np.empty((len(SEEDS), len(ARMS), len(MODELS), len(TESTS), 500), dtype=np.int8)
    with threadpool_limits(1):
        for i, seed in enumerate(SEEDS):
            noisy = read(f"train_{seed}")[train]
            test = np.concatenate([x[~train]] + [read(f"{k}_{seed}")[~train] for k in TESTS[1:]])
            fingerprint = _fingerprints(features(test))
            for j, arm in enumerate(ARMS):
                a, b = clean, y
                if arm != "single":
                    a = np.concatenate([clean, clean if arm == "duplicate" else noisy])
                    b = np.tile(y, 2)
                if arm not in fitted:
                    fitted[arm] = FisherWords().fit(a, b)
                model = fitted[arm]
                if np.isin(fingerprint, model.seen).any():
                    raise ValueError("Train and test features overlap")
                whole, regional = model.predict(test)
                if arm == "augmented":
                    del fitted[arm]
                neural = predict_gru(a, b, test, seed)
                preds[i, j] = np.stack([whole, regional, neural]).reshape(len(MODELS), len(TESTS), 500)
            print(f"Fold {fold+1}/6 seed {seed} complete ({time.monotonic()-start:.1f}s)", flush=True)
    if preds.min() < 0 or preds.max() > 9:
        raise ValueError("Invalid class prediction")
    np.save(out / f"pred_{fold}.npy", preds)
    return fold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--jobs", type=int, default=3, choices=range(1, 7))
    args = parser.parse_args()
    cache = args.cache
    out = cache / "predictions"
    out.mkdir(exist_ok=False)
    locked = inputs(cache)
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(fit_fold, cache, out, f) for f in range(6)]
        for future in as_completed(futures):
            print("Saved fold", future.result()+1, flush=True)
    if inputs(cache) != locked:
        raise RuntimeError("Inputs changed during training")
    seal = dict(inputs=locked, predictions={p.name: sha(p) for p in sorted(out.glob("pred_*.npy"))})
    (out / "seal.json").write_text(json.dumps(seal, indent=2), encoding="utf-8")
    print("All six folds sealed. Run score.py next.")


if __name__ == "__main__":
    main()

"""Refit the two fixed arms and save routed predictions before scoring either test."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from inputs import HERE, SEEDS, TESTS, N, read, sha, gate_matrix
from fisher_words import FisherWords, features, _fingerprints

ARMS = ("duplicate", "augmented")


def snapshot(hd, out):
    prior = hd / "predictions" / "seal.json"
    frozen = json.loads(prior.read_text(encoding="utf-8"))
    for filename, value in frozen["inputs"].items():
        if filename.endswith(".npy") and sha(hd / filename) != value:
            raise ValueError(f"HD input changed: {filename}")
    for filename, value in frozen["predictions"].items():
        if sha(hd / "predictions" / filename) != value:
            raise ValueError("Unexpected HD prediction file")
    scripts = [HERE / k for k in ("PLAN.md", "gate.py", "inputs.py", "audio_source.py", "replay.py")]
    scripts += [HERE.parent / "hd-scenes" / k for k in ("background.py", "dataset.py")]
    scripts += [HERE.parent / "fsdd-noise" / k for k in ("prepare.py", "bigru.py")]
    scripts += [HERE.parents[1] / "projects/fisher-words/fisher_words.py"]
    return {p.name: sha(p) for p in scripts + [prior] + sorted(out.glob("*.npy"))}


def run(hd, out, arm, seed):
    from bigru import predict_gru
    source = read(hd, "train")
    col = 0 if arm == "duplicate" else 1 + SEEDS.index(seed)
    train = np.concatenate((source[:, 0], source[:, col]))
    labels = np.tile(read(hd, "train_y"), 2)
    # Include a fixed replay sample solely to check that the original fits reproduce.
    test = np.concatenate([read(hd, "original")[:100], read(out, "original")] +
                          [read(out, f"{k}_{seed}") for k in TESTS[1:]])
    pred = np.empty((3, len(test)), dtype=np.int8)
    with threadpool_limits(1):
        fisher = FisherWords().fit(train, labels)
        for i in range(0, len(test), 500):
            sl = slice(i, i+500)
            if np.isin(_fingerprints(features(test[sl])), fisher.seen).any():
                raise ValueError("Test feature matches training")
            pred[:2, sl] = np.stack(fisher.predict(test[sl]))
        print("Fisher finished", arm, seed, flush=True)
        pred[2] = predict_gru(train, labels, test, seed)
    ref = read(hd / "predictions", f"{arm}_{seed}")
    np.testing.assert_array_equal(pred[:, :100], ref[:, 0, :100])
    result = pred[:, 100:].reshape(3, len(TESTS), N["am"])
    np.save(out / "predictions" / f"{arm}_{seed}.npy", result)
    print("BiGRU and prediction check finished", arm, seed, flush=True)


def route(hd, out):
    dest = out / "predictions"
    for name, seed in product(N, SEEDS):
        base = hd / "predictions" if name == "hd" else dest
        d, a = [read(base, f"{k}_{seed}") for k in ARMS]
        if d.shape != a.shape or d.shape != (3, len(TESTS), N[name]):
            raise ValueError("Bad prediction grid")
        use = gate_matrix(out, name, seed)
        selected = np.where(use[None, :, :], a, d)
        np.save(dest / f"{name}_selected_{seed}.npy", selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hd", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=2, choices=range(1, 7))
    opt = parser.parse_args()
    state = snapshot(opt.hd, opt.out)
    dest = opt.out / "predictions"
    dest.mkdir(exist_ok=False)
    with ProcessPoolExecutor(opt.jobs) as pool:
        jobs = [pool.submit(run, opt.hd, opt.out, a, s) for a, s in product(ARMS, SEEDS)]
        for job in as_completed(jobs):
            job.result()
    route(opt.hd, opt.out)
    if snapshot(opt.hd, opt.out) != state:
        raise ValueError("Data or code changed during the run")
    seal = dict(state=state, predictions={p.name: sha(p) for p in sorted(dest.glob("*.npy"))})
    (dest / "seal.json").write_text(json.dumps(seal, indent=2), encoding="utf-8")
    print("Decisions sealed. Ready for scoring.")

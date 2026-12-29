"""Compare contiguous, shared-shuffle and per-clip regions on FSDD. CPU only."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "projects/fisher-words"))
from fisher_words import FisherWords, features, read_wav, _ridge, REGIONS
from fsdd_split import read_recordings
sys.path.insert(0, str(ROOT / "digs/001-fisher/replication"))
from temporal_pool import contributions

SEEDS = (17, 29, 43, 71, 101)


def load(path, order):
    clips, _ = read_recordings(Path(path))
    names = sorted(clips)
    audio = [clips[name] for name in names]
    hashes = [hashlib.sha256(a).digest() for a in audio]
    if len(set(hashes)) != 3000:
        raise ValueError("Duplicate WAVs")
    labels, speakers, _ = zip(*(Path(n).stem.split("_") for n in names))
    # Separate randomness from the digit and speaker ordering of filenames.
    by_digest = np.argsort(np.array([h.hex() for h in hashes]))
    ids = by_digest if order == "digest" else np.arange(len(hashes))
    ranks = np.argsort(by_digest)[ids]
    x = np.stack([read_wav(io.BytesIO(audio[i])) for i in ids])
    return x, np.array(labels, int)[ids], np.array(speakers)[ids], ranks


def encode(h, orders):
    # h: all frame contributions after deltas. Never permute the whole block.
    out = np.empty((len(h), 3936), dtype=np.float32)
    for start in range(0, len(h), 64):
        part = slice(start, start+64)
        batch = h[part]
        mixed = batch[np.arange(len(batch))[:, None], orders[part]]
        for j, (lo, hi) in enumerate(REGIONS):
            v = (batch if j == 0 else mixed)[:, lo:hi].mean(axis=1)
            v = np.sign(v) * np.sqrt(np.abs(v))
            v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
            out[part, j*984:(j+1)*984] = v * np.sqrt(.6 if not j else .4/3)
    return out


def fold(x, y, speakers, held, ranks):
    train = speakers != held
    test = ~train
    assert test.sum() == 500 and train.sum() == 2500
    assert np.all(np.bincount(y[test]) == 50)
    model = FisherWords().fit(x[train], y[train])
    model.evaluate(x[test], y[test])  # raises on identical train and test features
    expected_w, expected_r = model.predict(x[test])
    p = (features(x) - model.center) / model.scale
    h = np.empty((len(x), 28, 984), dtype=np.float64)
    for i, row in enumerate(p):
        h[i] = contributions(row, model.mix, model.mu, model.var)
    base = encode(h, np.broadcast_to(np.arange(28), (len(x), 28)))
    np.testing.assert_allclose(base, model._encode(features(x))[1], atol=2e-6)
    target = np.eye(10)[y[train]] - .1

    def predict(matrix):
        return (matrix[test] @ _ridge(matrix[train], target)).argmax(1)

    np.testing.assert_array_equal(predict(base), expected_r)
    scores = {"whole": expected_w, "contiguous": expected_r}
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(28)
        rng = np.random.default_rng(seed)
        per_clip = np.stack([rng.permutation(28) for _ in x])[ranks]
        for key, perm in (("shared", np.broadcast_to(order, per_clip.shape)),
                          ("independent", per_clip)):
            matrix = encode(h, perm)
            np.testing.assert_array_equal(matrix[:, :984], base[:, :984])
            scores[f"{key}_{seed}"] = predict(matrix)
    return {k: int(np.count_nonzero(v != y[test])) for k, v in scores.items()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive")
    cli.add_argument("--order", choices=["digest", "path"], default="digest",
                     help="Repeat in filename order to match the WAV folder CLI")
    args = cli.parse_args()
    if not __debug__:
        cli.error("Run with checks enabled (no -O)")
    x, y, speakers, ranks = load(args.archive, args.order)
    assert len(np.unique(speakers)) == 6
    with threadpool_limits(1):
        for i, held in enumerate(np.unique(speakers), start=1):
            row = fold(x, y, speakers, held, ranks)
            if i == 1:
                writer = csv.DictWriter(sys.stdout, ["fold", "n", *row], lineterminator="\n")
                writer.writeheader()
            writer.writerow(dict(fold=i, n=500, **row))
            sys.stdout.flush()


if __name__ == "__main__":
    main()

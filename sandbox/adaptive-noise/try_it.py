"""Fit an experimental pair on FSDD and recognize an isolated English digit locally."""
import argparse
import io
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits

from gate import use_augmented
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fsdd-noise"))
from prepare import SEEDS, ordered, mix
from fisher_words import FisherWords, cepstra


def to_mono(y, rate):
    if not 1000 <= rate <= 384000 or len(y) < rate / 40:
        raise ValueError("Expected at least 25 ms of audio")
    kind = y.dtype.kind
    if kind == "u":
        x = (y.astype(float) - 128.) / 128.
    elif kind == "i":
        x = y.astype(float) / (2 ** (y.dtype.itemsize * 8 - 1))
    else:
        x = y.astype(float)
    if x.ndim == 2:
        x = x.mean(axis=1)
    return resample_poly(x, 8000, rate) if rate != 8000 else x


def fit_pair(archive, out, seed):
    if out.exists():
        raise FileExistsError("Use a new model directory")
    clean, noisy, labels = [], [], []
    for key, _, digit, data in ordered(archive):
        rate, v = wavfile.read(io.BytesIO(data))
        x = to_mono(v, rate)
        clean.append(cepstra(x, 8000))
        noisy.append(cepstra(mix(x, key, seed, "train", "white15"), 8000))
        labels.append(digit)
    out.mkdir(parents=True, exist_ok=False)
    for key, extra in (("duplicate", clean), ("augmented", noisy)):
        model = FisherWords().fit(np.stack(clean + extra), np.tile(labels, 2))
        model.save(out / (key + ".npz"))
        print("Saved", key, flush=True)


def recognize(samples, loader):
    """Use the observed signal to choose a model, then run only that model."""
    name = "augmented" if use_augmented(samples) else "duplicate"
    model = loader(name)
    _, regional = model.predict(cepstra(samples, 8000)[None])
    return name, int(regional[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    train = sub.add_parser("fit")
    train.add_argument("fsdd_zip", type=Path)
    train.add_argument("models", type=Path)
    train.add_argument("--seed", type=int, choices=SEEDS, default=17)
    infer = sub.add_parser("predict")
    infer.add_argument("models", type=Path)
    infer.add_argument("wav", type=Path)
    args = p.parse_args()
    with threadpool_limits(1):
        if args.action == "fit":
            fit_pair(args.fsdd_zip, args.models, args.seed)
        else:
            rate, samples = wavfile.read(args.wav)
            which, result = recognize(to_mono(samples, rate),
                                      lambda name: FisherWords.load(args.models / (name + ".npz")))
            print(f"model={which}  digit={result}")

"""Cache unlabeled features and single-clip routing decisions, with no test scoring."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hd-scenes"))
from background import NOISE, segment
from dataset import SEEDS, fingerprint, sha
from fisher_words import cepstra
sys.path.insert(0, str(HERE))
from gate import use_augmented
from audio_source import iter_audio

TESTS = ("original", "cafe15", "traffic15", "cafe5", "traffic5")
N = {"hd": 5090, "am": 5499}


def read(base, name):
    return np.load(base / (name + ".npy"), allow_pickle=False, mmap_mode="r")


def samples(base):
    signal, offsets = read(base, "samples"), read(base, "offsets")
    for key, start, stop in zip(read(base, "ids"), offsets[:-1], offsets[1:]):
        yield key, signal[start:stop]


def stage(am, hd, out):
    out.mkdir(parents=True, exist_ok=False)
    seen = {fingerprint(x) for _, x in samples(hd)}
    ids, clips = [], []
    for key, _, _, x in iter_audio(am):
        code = fingerprint(x)
        if code in seen:
            raise ValueError("Duplicate audio in test corpora")
        seen.add(code)
        ids.append(key)
        clips.append(x)
    if len(ids) != N["am"] or ids != sorted(ids):
        raise ValueError("Unexpected AudioMNIST subset")
    np.save(out / "ids.npy", ids)
    np.save(out / "samples.npy", np.concatenate(clips))
    np.save(out / "offsets.npy", np.cumsum([0] + [len(x) for x in clips]))
    np.save(out / "original.npy", np.stack([cepstra(x, 8000) for x in clips]))
    for name, base in (("am", out), ("hd", hd)):
        np.save(out / f"{name}_clean_gate.npy", [use_augmented(x) for _, x in samples(base)])
    print("Originals prepared, no label files written.", flush=True)


def mix_pair(hd, out, scene, wav, seed):
    if sha(wav) != NOISE[scene]:
        raise ValueError("Use channel 08 from the DEMAND 48 kHz archive")
    raw, rate = sf.read(wav, dtype="float64")
    if rate != 48000 or raw.ndim != 1:
        raise ValueError("Expected a 48 kHz mono file")
    noise = resample_poly(raw, 1, 6)
    with threadpool_limits(1):
        for name, source in (("am", out), ("hd", hd)):
            gates = np.empty((2, N[name]), dtype=bool)
            feats = np.empty((2, N[name], 28, 10), dtype=np.float32)
            for j, (key, x) in enumerate(samples(source)):
                bg = segment(noise, len(x), key, scene, seed)
                rms = x.std()
                for i, db in enumerate((15, 5)):
                    observed = x + bg * (rms * 10**(-db/20))
                    gates[i, j] = use_augmented(observed)
                    feats[i, j] = cepstra(observed, 8000)
            for i, db in enumerate((15, 5)):
                key = f"{scene}{db}_{seed}"
                if name == "hd":
                    np.testing.assert_array_equal(feats[i], read(hd, key))
                else:
                    np.save(out / f"{key}.npy", feats[i])
                np.save(out / f"{name}_{key}_gate.npy", gates[i])
    print("Replayed HD and prepared AudioMNIST", scene, seed, flush=True)


def gate_matrix(out, name, seed):
    a = np.stack([read(out, f"{name}_clean_gate")] +
                 [read(out, f"{name}_{k}_{seed}_gate") for k in TESTS[1:]])
    if a.shape != (len(TESTS), N[name]) or a.dtype != np.bool_:
        raise ValueError("Unexpected decision array")
    return a


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("hd", "am", "cafe", "traffic", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--jobs", type=int, default=3, choices=range(1, 7))
    args = p.parse_args()
    with threadpool_limits(1):
        stage(args.am, args.hd, args.out)
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(mix_pair, args.hd, args.out, sc, getattr(args, sc), seed)
                   for sc, seed in product(NOISE, SEEDS)]
        for f in futures:
            f.result()

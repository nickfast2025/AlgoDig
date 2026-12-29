"""Build per-recording features. No cross-clip transforms or model fits here."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "projects/fisher-words"))
from fisher_words import cepstra, read_wav
from fsdd_split import SPEAKERS, read_recordings

SEEDS = (17, 29, 43)
TESTS = ("original", "white15", "pink15", "white5")
ARMS = ("single", "duplicate", "augmented")
MODELS = ("whole", "regional", "bigru")


def ordered(path):
    clips, _ = read_recordings(path)
    ids = {k: hashlib.sha256(v).hexdigest() for k, v in clips.items()}
    if len(set(ids.values())) != 3000:
        raise ValueError("Duplicate recording")
    for name in sorted(clips, key=ids.get):
        digit, speaker, _ = name.split("_")
        yield ids[name], SPEAKERS.index(speaker), int(digit), clips[name]


def mix(x, digest, seed, role, kind):
    """Real-valued, full-clip SNR after removing DC. Do not quantize."""
    key = f"{digest}/{seed}/{role}/{kind}".encode("ascii")
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest(), "big"))
    z = rng.standard_normal(len(x))
    if kind == "pink15":
        freq = np.fft.rfftfreq(len(z))
        z = np.fft.irfft(np.fft.rfft(z) / np.sqrt(np.maximum(freq, freq[1])), n=len(z))
    db = {"white15": 15, "pink15": 15, "white5": 5}[kind]
    noise = (z - z.mean()) * (x.std() / z.std()) * 10 ** (-db / 20)
    if abs(20 * np.log10(x.std() / noise.std()) - db) > 1e-8:
        raise ArithmeticError("Noise level mismatch")
    return x + noise


def transform(batch):
    rows = []
    with threadpool_limits(1):
        for digest, _, _, wav in batch:
            rate, pcm = wavfile.read(io.BytesIO(wav))
            if (rate, pcm.ndim, pcm.dtype) != (8000, 1, np.int16):
                raise ValueError("Unexpected FSDD WAV")
            x = pcm.astype(float) / 32768
            row = [read_wav(io.BytesIO(wav))]
            for seed in SEEDS:
                for role, kind in [("train", "white15"), *(("test", k) for k in TESTS[1:])]:
                    row.append(cepstra(mix(x, digest, seed, role, kind), rate))
            rows.append(row)
    return np.asarray(rows)


def build(path, out, jobs):
    out.mkdir(parents=True, exist_ok=False)
    records = list(ordered(path))
    groups = np.array([r[1] for r in records])
    labels = np.array([r[2] for r in records])
    np.save(out / "groups.npy", groups)
    for fold in range(6):
        tr, te = groups != fold, groups == fold
        if not (te.sum() == 500 and np.all(np.bincount(labels[te]) == 50)):
            raise ValueError("Invalid speaker fold")
        np.save(out / f"train_{fold}.npy", labels[tr])
    batches = [records[i:i+32] for i in range(0, len(records), 32)]
    with ProcessPoolExecutor(jobs) as pool:
        data = np.concatenate(list(pool.map(transform, batches)))
    if data.shape != (3000, 13, 28, 10) or not np.isfinite(data).all():
        raise ValueError("Bad feature array")
    np.save(out / "original.npy", data[:, 0])
    for i, seed in enumerate(SEEDS):
        for j, kind in enumerate(("train", *TESTS[1:])):
            np.save(out / f"{kind}_{seed}.npy", data[:, 1+4*i+j])
    print("Verified 3,000 original WAVs. Prepared six folds and 12 variants per WAV.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--jobs", type=int, default=3, choices=range(1, 7))
    args = parser.parse_args()
    build(args.zip, args.cache, args.jobs)

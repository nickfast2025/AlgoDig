"""Add fixed DEMAND segments only to held-out speech, then compute cepstra."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits

from dataset import SEEDS, cepstra, sha

# First audio member in each 48 kHz archive, channel 08.
NOISE = {
    "cafe": "76ba5a3bcd5f7f8048769bc05336bf3a7ecf98793b8e6e0991ef813ad06ca1c1",
    "traffic": "7c8a7348d8e96e80bac2282cd1f6c038521dfdd20eb004aa17517bea57737496",
}


def segment(noise, length, key, scene, seed):
    payload = f"{key}/{scene}/{seed}".encode("ascii")
    start = int.from_bytes(hashlib.sha256(payload).digest(), "big") % (len(noise)-length+1)
    z = noise[start:start+length]
    return (z - z.mean()) / z.std()


def build(cache, wav, scene, seed):
    if sha(wav) != NOISE[scene]:
        raise ValueError(f"Expected DEMAND {scene} channel 08, 48 kHz")
    raw, rate = sf.read(wav, dtype="float64")
    if rate != 48000 or raw.ndim != 1:
        raise ValueError("Unexpected DEMAND format")
    noise = resample_poly(raw, 1, 6)
    ids = np.load(cache / "ids.npy", allow_pickle=False)
    ix = np.load(cache / "offsets.npy", allow_pickle=False)
    samples = np.load(cache / "samples.npy", mmap_mode="r", allow_pickle=False)
    result = np.empty((2, len(ids), 28, 10), dtype=np.float32)
    with threadpool_limits(1):
        for j, key in enumerate(ids):
            x = samples[ix[j]:ix[j+1]]
            z = segment(noise, len(x), key, scene, seed)
            level = x.std()
            for k, db in enumerate((15, 5)):
                delta = z * (level * 10**(-db/20))
                if abs(20*np.log10(level / delta.std()) - db) > 1e-7:
                    raise ArithmeticError("Bad SNR")
                result[k, j] = cepstra(x + delta, 8000)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite input features")
    for k, db in enumerate((15, 5)):
        np.save(cache / f"{scene}{db}_{seed}.npy", result[k])
    print(scene, seed, "ok", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("cafe", type=Path)
    p.add_argument("traffic", type=Path)
    p.add_argument("--jobs", type=int, default=3, choices=range(1, 7))
    args = p.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        tasks = [pool.submit(build, args.cache, getattr(args, scene), scene, seed)
                 for scene, seed in product(NOISE, SEEDS)]
        for job in tasks:
            job.result()

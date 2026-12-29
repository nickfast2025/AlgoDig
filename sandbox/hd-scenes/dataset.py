"""Make isolated FSDD training features and a separate unlabeled HD test set."""
import argparse
import hashlib
import io
import re
import sys
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from scipy.io import wavfile
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fsdd-noise"))
from prepare import SEEDS, ordered, mix
from fisher_words import cepstra
sys.path.insert(0, str(HERE))  # Resolve the local summary before fsdd-noise/summary on worker startup.

HD_SHA = "4980128f02deba417ad3592e37166b8af603e200e298dd6108c20c4ffaa2e610"
PAT = re.compile(r"audio/lang-english_speaker-(\d+)_trial-\d+_digit-([0-9])\.flac")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hd_records(path):
    if sha(path) != HD_SHA:
        raise ValueError("Expected the pinned Heidelberg audio archive")
    with tarfile.open(path, "r|gz") as tf:
        for obj in tf:
            m = PAT.fullmatch(obj.name)
            if m and obj.isfile():
                data = tf.extractfile(obj).read()
                yield hashlib.sha256(data).hexdigest(), m[1], int(m[2]), data


def fingerprint(x):
    # Same 8 kHz rate, DC removal and peak scaling for both corpora.
    y = x - x.mean()
    if not np.isfinite(y).all() or np.ptp(y) == 0:
        raise ValueError("Invalid waveform")
    pcm = np.rint(y * 30000 / np.abs(y).max()).astype("<i2")
    return hashlib.sha256(pcm.tobytes()).digest()


def build(fsdd, hd, out):
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    source, labels = [], []
    for key, _, label, data in ordered(fsdd):
        rate, pcm = wavfile.read(io.BytesIO(data))
        if rate != 8000 or pcm.dtype != np.int16 or pcm.ndim != 1:
            raise ValueError("Unexpected FSDD format")
        x = pcm.astype(float) / 32768
        seen.add(fingerprint(x))
        source.append([cepstra(x, rate)] +
                      [cepstra(mix(x, key, s, "train", "white15"), rate) for s in SEEDS])
        labels.append(label)
    if len(seen) != 3000:
        raise ValueError("FSDD duplicate")
    np.save(out / "train.npy", np.asarray(source))
    np.save(out / "train_y.npy", labels)
    print("FSDD training audio ready.", flush=True)
    target = {}
    for key, _, _, data in hd_records(hd):
        x, rate = sf.read(io.BytesIO(data), dtype="float64")
        if rate != 48000 or x.ndim != 1:
            raise ValueError("Unexpected Heidelberg format")
        q = resample_poly(x, 1, 6)
        pcm = fingerprint(q)
        if pcm in seen or key in target:
            raise ValueError("Repeated waveform")
        seen.add(pcm)
        target[key] = q
    ids = sorted(target)
    if len(ids) != 5090:
        raise ValueError("Unexpected English HD count")
    np.save(out / "ids.npy", ids)
    np.save(out / "offsets.npy", np.cumsum([0] + [len(target[k]) for k in ids]))
    np.save(out / "samples.npy", np.concatenate([target[k] for k in ids]))
    np.save(out / "original.npy", np.stack([cepstra(target[k], 8000) for k in ids]))
    print("5,090 unlabeled English test clips. No repeated normalized PCM.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fsdd", type=Path)
    p.add_argument("hd", type=Path)
    p.add_argument("out", type=Path)
    opts = p.parse_args()
    with threadpool_limits(1):
        build(opts.fsdd, opts.hd, opts.out)

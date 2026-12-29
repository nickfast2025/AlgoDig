"""Build local WAV fixtures and two inference-only Fisher pairs from prior artifacts."""
import argparse
import json
from itertools import islice
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adaptive-noise"))
from inputs import NOISE, TESTS, gate_matrix, read, samples, segment, sha
from gate import use_augmented

ARMS = ("duplicate", "augmented")
KEYS = ("classes", "center", "scale", "mix", "mu", "var", "time_w")


def export_fisher(full, models):
    for version in ("fisher", "fisher32"):
        folder = models / version
        folder.mkdir(parents=True, exist_ok=False)
        for arm in ARMS:
            with np.load(full / (arm + ".npz"), allow_pickle=False) as src:
                params = {k: src[k] for k in KEYS}
            if version == "fisher32":
                params["time_w"] = params["time_w"].astype("f")
            with (folder / (arm + ".npz")).open("xb") as stream:
                np.savez_compressed(stream, **params)


def build(hd, adaptive, cafe, traffic, out):
    out.mkdir(parents=True, exist_ok=False)
    noises = {}
    for scene, file in (("cafe", cafe), ("traffic", traffic)):
        if sha(file) != NOISE[scene]:
            raise ValueError("Unexpected DEMAND recording")
        raw, rate = sf.read(file)
        if rate != 48000:
            raise ValueError("Unexpected sample rate")
        noises[scene] = resample_poly(raw, 1, 6)
    sealed = adaptive / "predictions"
    hashes = json.loads((sealed / "seal.json").read_text(encoding="utf8"))
    refs = []
    for name, src in (("hd", hd), ("am", adaptive)):
        key = f"{name}_selected_17"
        if sha(sealed / (key + ".npy")) != hashes["predictions"][key + ".npy"]:
            raise ValueError("Previous reference predictions changed")
        prior = read(sealed, key)
        route = gate_matrix(adaptive, name, 17)
        for j, (digest, x) in enumerate(islice(samples(src), 100)):
            for k, condition in enumerate(TESTS):
                if condition == "original":
                    y = x
                else:
                    scene = "cafe" if condition.startswith("cafe") else "traffic"
                    db = 15 if condition.endswith("15") else 5
                    z = segment(noises[scene], len(x), digest, scene, 17)
                    y = x + z * (x.std() * 10**(-db/20))
                if use_augmented(y) != route[k, j]:
                    raise ValueError("Route changed in waveform replay")
                wavfile.write(out / f"{len(refs):04d}.wav", 8000, y)
                refs.append([int(route[k, j]), int(prior[1, k, j]), int(prior[2, k, j])])
    if len(refs) != 1000:
        raise ValueError("Unexpected fixture count")
    (out / "expected.json").write_text(json.dumps(refs), encoding="utf8")
    print("Prepared 1,000 files, augmented routes:", sum(t[0] for t in refs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("full", "models", "hd", "adaptive", "cafe", "traffic", "fixtures"):
        p.add_argument(arg, type=Path)
    o = p.parse_args()
    export_fisher(o.full, o.models)
    build(o.hd, o.adaptive, o.cafe, o.traffic, o.fixtures)

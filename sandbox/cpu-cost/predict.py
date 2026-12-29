"""Resident CPU recognition of pre-segmented English digits. One WAV path per line."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adaptive-noise"))
from try_it import FisherWords, cepstra, to_mono, use_augmented
from fisher_words import features


def load(path):
    model = FisherWords()
    with np.load(path, allow_pickle=False) as arrays:
        for key in ("classes", "center", "scale", "mix", "mu", "var", "time_w"):
            setattr(model, key, arrays[key])
    return model


class LocalDigits:
    """Cache each fixed arm on first use. No labels, cloud or microphone required."""
    def __init__(self, folder):
        self.folder = Path(folder)
        self.cache = {}

    def predict(self, path):
        rate, audio = wavfile.read(path)
        x = to_mono(audio, rate)
        arm = "augmented" if use_augmented(x) else "duplicate"
        if arm not in self.cache:
            self.cache[arm] = load(self.folder / f"{arm}.npz")
        model = self.cache[arm]
        p = features(cepstra(x, 8000)[None])
        _, h = model._encode(p)
        digit = int(model.classes[(h @ model.time_w).argmax(1)][0])
        return {"model": arm, "digit": digit}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("files", type=Path, nargs="*", help="omit to accept paths from stdin")
    args = p.parse_args()
    reader = LocalDigits(args.models)
    paths = args.files or (Path(s.strip().strip('"')) for s in sys.stdin if s.strip())
    failures = 0
    with threadpool_limits(1):
        for path in paths:
            try:
                result = reader.predict(path)
            except (OSError, ValueError, EOFError, KeyError) as error:
                result = {"error": str(error)}
                failures += 1
            print(json.dumps(result, ensure_ascii=True), flush=True)
    sys.exit(int(failures > 0))

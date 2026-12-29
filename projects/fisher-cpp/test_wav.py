"""Check file decoding, resampling, Unicode paths and failure behavior against Python."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from itertools import product

import numpy as np
from scipy.io import wavfile
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sandbox/cpu-cost"))
from predict import LocalDigits


def check(exe, native, python, fixtures):
    reference = LocalDigits(python)
    rng = np.random.default_rng(13)
    with tempfile.TemporaryDirectory() as name:
        root = Path(name) / "数字 check"
        root.mkdir()
        cases = []
        formats = ("PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE")
        for i, (rate, channels, subtype) in enumerate(product((8000,16000,22050,44100,48000),
                                                             (1,2), formats)):
            _, x = wavfile.read(fixtures / f"{(i*53)%1000:04d}.wav")
            x = np.interp(np.arange(int(len(x)*rate/8000))*8000/rate, np.arange(len(x)), x)
            x = x / max(1.0, float(np.max(np.abs(x)))) * .8
            if channels == 2:
                x = np.column_stack((x, .6*x + .01*rng.normal(size=len(x))))
            f = root / f"第 {i} 条.wav"
            sf.write(f, x, rate, format="WAV", subtype=subtype)
            cases.append(f)
        batch = [str(exe), "--models", str(native)]
        r = subprocess.run(batch + ["--stdin"], input="".join(str(f)+"\n" for f in cases),
                           text=True, encoding="utf-8", capture_output=True, check=True)
        if [json.loads(line) for line in r.stdout.splitlines()] != [reference.predict(f) for f in cases]:
            raise ValueError("Mismatch in file replay")
        broken = root / "broken.wav"
        for test in (b"", b"not audio", cases[3].read_bytes()[:-7]):
            broken.write_bytes(test)
            reject(batch+[str(broken)])
        for test in (np.ones(8000), np.arange(50.), np.full(200, np.nan), np.arange(80001.)):
            wavfile.write(broken, 8000, test)
            reject(batch+[str(broken)])
        for file in native.glob("*.fw"):
            data = bytearray(file.read_bytes())
            data[-1] ^= 1
            (root / file.name).write_bytes(data)
        reject([str(exe), "--models", str(root), str(cases[0])])
        print(len(cases), "format checks and 8 rejection checks passed")


def reject(args):
    r = subprocess.run(args, capture_output=True, timeout=10)
    if r.returncode != 1 or "error" not in json.loads(r.stdout):
        raise ValueError("Unexpected result for invalid input")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("exe", "native", "python", "fixtures"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    check(args.exe.resolve(), args.native, args.python, args.fixtures)

"""Replay seed 17 against the frozen Python decisions, without writing audio files.

This checks an 8 kHz mono float64 stream. Test WAV decoding separately.
"""
import argparse
import csv
from itertools import islice
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sandbox/adaptive-noise"))
from inputs import N, NOISE, TESTS, gate_matrix, read, samples, segment, sha

SEED = 17
BATCH = 128
FIELDS = ("corpus", "condition", "clips", "route_mismatch", "digit_mismatch", "either_mismatch")


def verify_inputs(hd, adaptive):
    previous = hd / "predictions" / "seal.json"
    sealed = adaptive / "predictions"
    data = json.loads((sealed / "seal.json").read_text(encoding="utf-8"))
    state = data["state"]
    if sha(previous) != state["seal.json"]:
        raise ValueError("Previous HD manifest changed")
    hd_state = json.loads(previous.read_text(encoding="utf-8"))["inputs"]
    for name, base, manifest in (("hd", hd, hd_state), ("am", adaptive, state)):
        for filename in ("ids.npy", "samples.npy", "offsets.npy"):
            if sha(base / filename) != manifest[filename]:
                raise ValueError(f"Changed {name} waveform cache: {filename}")
        pred = f"{name}_selected_{SEED}.npy"
        if sha(sealed / pred) != data["predictions"][pred]:
            raise ValueError(f"Changed reference predictions: {pred}")
        for test in TESTS:
            column = "clean" if test == "original" else f"{test}_{SEED}"
            gate = f"{name}_{column}_gate.npy"
            if sha(adaptive / gate) != state[gate]:
                raise ValueError(f"Changed reference gate: {gate}")


def backgrounds(cafe, traffic):
    result = {}
    for scene, path in (("cafe", cafe), ("traffic", traffic)):
        if sha(path) != NOISE[scene]:
            raise ValueError(f"Unexpected background file for {scene}")
        raw, rate = sf.read(path, dtype="float64")
        if raw.ndim != 1 or rate != 48000:
            raise ValueError("Use the original mono 48 kHz DEMAND channel 08")
        result[scene] = resample_poly(raw, 1, 6)
    return result


def waveforms(src, noise, condition):
    for key, x in samples(src):
        if condition == "original":
            yield x
        else:
            scene = "cafe" if condition.startswith("cafe") else "traffic"
            db = 15 if condition.endswith("15") else 5
            z = segment(noise[scene], len(x), key, scene, SEED)
            yield x + z * (x.std() * 10**(-db/20))


def transcript(proc, clips, n):
    """Write at most BATCH records before reading back BATCH two-byte decisions."""
    answers = np.empty((n, 2), dtype=np.uint8)
    for start in range(0, n, BATCH):
        count = min(BATCH, n-start)
        batch = list(islice(clips, count))
        if len(batch) != count:
            raise ValueError("Too few waveforms")
        payload = bytearray()
        for x in batch:
            if x.ndim != 1 or not 200 <= len(x) <= 80000 or not np.isfinite(x).all():
                raise ValueError("Invalid replay waveform")
            payload.extend(struct.pack("<I", len(x)))
            payload.extend(np.asarray(x, dtype="<f8").tobytes())
        proc.stdin.write(payload)
        proc.stdin.flush()
        chunk = proc.stdout.read(2*count)
        if len(chunk) != 2*count:
            raise RuntimeError("Short native reply")
        answers[start:start+count] = np.frombuffer(chunk, dtype=np.uint8).reshape(count, 2)
    if next(clips, None) is not None or (answers[:, 0] > 1).any() or (answers[:, 1] > 9).any():
        raise ValueError("Unexpected number of records or invalid native output")
    return answers.T


def compare(proc, hd, adaptive, noise):
    rows = []
    for name, base in (("hd", hd), ("am", adaptive)):
        routes = gate_matrix(adaptive, name, SEED)
        prior = read(adaptive / "predictions", f"{name}_selected_{SEED}")
        if prior.shape != (3, len(TESTS), N[name]):
            raise ValueError("Unexpected prediction shape")
        for k, condition in enumerate(TESTS):
            route, digit = transcript(proc, waveforms(base, noise, condition), N[name])
            bad_route = route != routes[k]
            bad_digit = digit != prior[1, k]  # Index 1 is regional Fisher.
            either = bad_route | bad_digit
            row = (name, condition, N[name], int(bad_route.sum()),
                   int(bad_digit.sum()), int(either.sum()))
            if row[-1]:
                first = int(np.flatnonzero(either)[0])
                print(f"{name} {condition}: first mismatch at zero-based row {first}", file=sys.stderr)
            rows.append(row)
            print(name, condition, "clips", N[name], "mismatches", row[-1], flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("exe", "models", "hd", "adaptive", "cafe", "traffic", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new CSV path")
    verify_inputs(args.hd, args.adaptive)
    noise = backgrounds(args.cafe, args.traffic)
    cmd = [str(args.exe.resolve()), "--stream", str(args.models.resolve())]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            rows = compare(proc, args.hd, args.adaptive, noise)
            proc.stdin.write(struct.pack("<I", 0))
            proc.stdin.close()
            if proc.wait(timeout=30) or proc.stdout.read(1):
                raise RuntimeError("Unexpected exit or trailing native output")
        finally:
            if proc.poll() is None:
                proc.kill()
    with args.output.open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(FIELDS)
        w.writerows(rows)
    if any(r[-1] for r in rows):
        raise SystemExit("Native output differs from the previous decisions")
    print("Matched all", sum(r[2] for r in rows), "routing and digit decisions.")


if __name__ == "__main__":
    main()

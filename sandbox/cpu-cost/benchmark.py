"""Sequential fresh-process Windows CPU benchmark. Keeps labels and audio local."""
import argparse
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
from time import perf_counter_ns

import psutil
import numpy as np

HERE = Path(__file__).resolve().parent
VARIANTS = ("full", "fisher", "fisher32", "gru")
ORDER = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def size(folder):
    files = [folder / f"{k}.npz" for k in ("duplicate", "augmented")]
    raw = 0
    for path in files:
        with np.load(path, allow_pickle=False) as arrays:
            raw += sum(arrays[k].nbytes for k in arrays.files)
    return dict(bytes=sum(p.stat().st_size for p in files), raw=raw)


def measure(variant, folder, fixtures, order, first, cpu, ref):
    args = [sys.executable, "-B", str(HERE / "worker.py"), variant, str(folder),
            str(fixtures), f"{first:04d}.wav", str(cpu)]
    env = {**os.environ, **{k:"1" for k in THREADS}, "PYTHONHASHSEED":"0"}
    start = perf_counter_ns()
    with subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stdin=subprocess.PIPE,
                          text=True, encoding="utf-8") as proc:
        line = proc.stdout.readline()
        boot = perf_counter_ns() - start
        if not line:
            raise RuntimeError("Worker exited before first prediction")
        proc.stdin.write(json.dumps(order) + "\n")
        proc.stdin.flush()
        payload = proc.stdout.readline()
        if proc.wait(timeout=60) or not payload:
            raise RuntimeError("Worker failed")
    data = json.loads(payload)
    outcomes = [json.loads(line), *data.pop("results")]
    if len(outcomes) != 1001:
        raise RuntimeError("Incomplete benchmark")
    mismatch = 0
    for (switch, pred), idx in zip(outcomes, [first] + order):
        if switch != ref[idx][0]:
            raise RuntimeError("Routing changed")
        mismatch += int(pred != ref[idx][2 if variant == "gru" else 1])
    if mismatch and variant != "fisher32":
        raise RuntimeError(f"Unexpected prediction mismatch: {variant}, {mismatch}")
    data.update(boot=boot, mismatch=mismatch, probe_arm=ref[first][0])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("full", "models", "fixtures", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("These memory fields and the affinity settings are Windows-specific.")
    cpu = min(psutil.Process().cpu_affinity())
    ref = json.loads((args.fixtures / "expected.json").read_text(encoding="utf-8"))
    if len(ref) != 1000 or args.output.exists():
        parser.error("Expected 1,000 inputs and a new output file")
    folders = {v: (args.full if v == "full" else args.models / v) for v in VARIANTS}
    output = dict(cpu=cpu, sizes={v:size(f) for v,f in folders.items()}, runs=[])
    probes = [next(i for i in range(lo + cond, lo + 500, 5) if ref[i][0] == arm)
              for lo, cond, arm in ((0,0,0), (500,3,1), (500,0,0), (0,4,1))]
    for j, row in enumerate(ORDER):
        order = list(range(len(ref)))
        random.Random(1729+j).shuffle(order)
        for index in row:
            v = VARIANTS[index]
            data = measure(v, folders[v], args.fixtures, order, probes[j], cpu, ref)
            data.update(variant=v, block=j+1)
            output["runs"].append(data)
            print(j+1, v, "boot ms", round(data["boot"]/1e6, 1),
                  "warm us", round(statistics.median(data["warm"])/1000, 1),
                  "peak MiB", round(data["peak"]/2**20, 1), "mismatch", data["mismatch"], flush=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(output, f, separators=(",",":"))
        f.write("\n")


if __name__ == "__main__":
    main()

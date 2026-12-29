"""Fresh-process, paired CPU runs against the unmodified sixth-dig worker."""
import argparse
import json
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "sandbox/cpu-cost"))
from benchmark import measure

ORDER = ("CFG", "CGF", "FGC", "FCG", "GCF", "GFC")
NAMES = {"C": "cpp", "F": "fisher32", "G": "gru"}


def native(exe, models, fixtures, indices, probe, cpu, expected):
    args = [str(exe.resolve()), "--bench", str(models), str(fixtures), str(probe), str(cpu)]
    start = perf_counter_ns()
    with subprocess.Popen(args, stdout=subprocess.PIPE, stdin=subprocess.PIPE,
                          text=True, encoding="utf-8") as proc:
        line = proc.stdout.readline()
        boot = perf_counter_ns()-start
        if not line:
            raise RuntimeError("Missing native result")
        response, _ = proc.communicate(" ".join(map(str, indices))+"\n", timeout=60)
        if proc.returncode:
            raise RuntimeError("Native benchmark failed")
    d = json.loads(response)
    answers = [json.loads(line), *d.pop("results")]
    if len(answers) != 1001 or any(y != expected[i][:2] for y, i in zip(answers, [probe]+indices)):
        raise ValueError("Native decision changed")
    return dict(**d, boot=boot, mismatch=0, probe_arm=expected[probe][0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("exe", "models", "python_models", "fixtures", "output"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    if os.name != "nt" or args.output.exists():
        p.error("Run on Windows with a new output path")
    ref = json.loads((args.fixtures / "expected.json").read_text(encoding="utf-8"))
    if len(ref) != 1000:
        raise ValueError("Use the previous 1,000-input workload")
    cpu = min(psutil.Process().cpu_affinity())
    results = []
    for block, sequence in enumerate(ORDER):
        indices = list(range(1000))
        random.Random(1729+block).shuffle(indices)
        start = 500 if block in (1, 2, 5) else 0
        cond = (0, 3, 0, 4, 0, 4)[block]
        probes = [i for i in range(start+cond, start+500, 5) if ref[i][0] == block%2]
        probe = probes[block//4]
        for letter in sequence:
            v = NAMES[letter]
            if letter == "C":
                data = native(args.exe, args.models, args.fixtures, indices, probe, cpu, ref)
            else:
                data = measure(v, args.python_models/v, args.fixtures, indices, probe, cpu, ref)
            if data["mismatch"] != 0:
                raise ValueError("Python prediction changed")
            common = {k:data[k] for k in ("warm", "boot", "mismatch", "probe_arm", "rss", "peak")}
            results.append(dict(block=block+1, variant=v, **common))
            print(block+1, v, "ms", round(median(data["warm"])/1e6,4),
                  "startup ms", round(data["boot"]/1e6,2), "peak MiB",
                  round(data["peak"]/2**20,2), flush=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(dict(cpu=cpu, runs=results), out, separators=(",",":"))
        out.write("\n")


if __name__ == "__main__":
    main()

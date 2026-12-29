"""One isolated CPU benchmark worker. The first line is the first prediction."""
import sys
import json
from pathlib import Path
from time import perf_counter_ns

import psutil

proc = psutil.Process()
variant, directory, workload, first, cpu = sys.argv[1:]
proc.cpu_affinity([int(cpu)])
if proc.cpu_affinity() != [int(cpu)]:
    raise RuntimeError("Failed to set CPU affinity")
folder = Path(directory)
source = Path(workload)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adaptive-noise"))

from try_it import FisherWords, cepstra, to_mono, use_augmented
from fisher_words import features
from scipy.io import wavfile
import numpy as np
from threadpoolctl import threadpool_limits

if variant == "gru":
    import torch
    from bigru import Digits
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)


def load(arm):
    path = folder / ("augmented.npz" if arm else "duplicate.npz")
    if variant == "full":
        model = FisherWords.load(path)
    elif variant in ("fisher", "fisher32"):
        model = FisherWords()
        with np.load(path, allow_pickle=False) as a:
            for key in ("classes", "center", "scale", "mix", "mu", "var", "time_w"):
                setattr(model, key, a[key])
    else:
        net = Digits().eval()
        with np.load(path, allow_pickle=False) as a:
            center, scale = a["center"], a["scale"]
            net.load_state_dict({k: torch.from_numpy(a[k]) for k in net.state_dict()})
        return center, scale, net
    return model


def classify(model, p):
    if variant == "gru":
        center, scale, net = model
        x = torch.from_numpy(((p - center) / scale).astype(np.float32))
        return int(net(x).argmax(1).item())
    whole, regional = model._encode(p)
    if variant == "full":
        _ = model.classes[(whole @ model.global_w).argmax(1)]
    return int(model.classes[(regional @ model.time_w).argmax(1)][0])


def frontend(file):
    rate, v = wavfile.read(file)
    x = to_mono(v, rate)
    arm = int(use_augmented(x))
    return arm, features(cepstra(x, 8000)[None])


def run():
    route, p = frontend(source / first)
    models = {route: load(route)}
    print(json.dumps([route, classify(models[route], p)]), flush=True)
    models[1-route] = load(1-route)
    order = json.loads(sys.stdin.readline())
    files = [source / f"{i:04d}.wav" for i in order]
    for f in files[:50]:
        arm, p = frontend(f)
        classify(models[arm], p)
    warm_ns, results = [], []
    for f in files:
        start = perf_counter_ns()
        arm, p = frontend(f)
        label = classify(models[arm], p)
        elapsed = perf_counter_ns() - start
        warm_ns.append(elapsed)
        results.append([arm, label])
    memory = proc.memory_info()
    model_ns = []
    for j, f in enumerate(files[:250]):
        arm, p = frontend(f)
        start = perf_counter_ns()
        label = classify(models[arm], p)
        model_ns.append(perf_counter_ns() - start)
        if [arm, label] != results[j]:
            raise RuntimeError("Replayed prediction changed")
    print(json.dumps(dict(results=results, warm=warm_ns, model=model_ns,
                          rss=memory.rss, peak=memory.peak_wset, private=memory.private,
                          threads=proc.num_threads())), flush=True)


with threadpool_limits(1):
    if variant == "gru":
        with torch.inference_mode():
            run()
    else:
        run()

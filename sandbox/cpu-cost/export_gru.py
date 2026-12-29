"""Refit the seed-17 CPU BiGRUs from cached FSDD training features for inference."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "projects/fisher-words"))
sys.path.insert(0, str(HERE.parent / "fsdd-noise"))
from fisher_words import features
from bigru import Digits

ARMS = ("duplicate", "augmented")
TESTS = ("original", "cafe15_17", "traffic15_17", "cafe5_17", "traffic5_17")


def fit(x, labels):
    """Same training settings as fsdd-noise/bigru.py, retaining standardized weights."""
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(17)
    p = features(x)
    center = p.mean(axis=(0, 1))
    scale = p.std(axis=(0, 1)) + 1e-6
    inputs = torch.from_numpy(((p - center) / scale).astype(np.float32))
    target = torch.from_numpy(labels.astype(np.int64))
    model = Digits().cpu()
    opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.01)
    epochs = 22
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00035)
    model.train()
    for _ in range(epochs):
        for batch in torch.randperm(len(inputs)).split(128):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(inputs[batch]), target[batch], label_smoothing=.03)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
        schedule.step()
    weights = {k: t.detach().numpy() for k, t in model.state_dict().items()}
    return dict(center=center, scale=scale, **weights)


def verify(path, cache, arm):
    """Compare each reloaded model with all five stored AudioMNIST prediction sets."""
    model = Digits().cpu().eval()
    with np.load(path, allow_pickle=False) as arrays:
        center, scale = arrays["center"], arrays["scale"]
        model.load_state_dict({k: torch.from_numpy(arrays[k]) for k in model.state_dict()})
    reference = np.load(cache / "predictions" / f"{arm}_17.npy", allow_pickle=False)[2]
    if reference.shape != (len(TESTS), 5499):
        raise ValueError("Unexpected reference grid")
    with torch.inference_mode():
        for condition, expected in zip(TESTS, reference):
            p = features(np.load(cache / f"{condition}.npy", allow_pickle=False))
            x = torch.from_numpy(((p - center) / scale).astype(np.float32))
            pred = torch.cat([model(b).argmax(1) for b in x.split(128)]).numpy()
            np.testing.assert_array_equal(pred, expected, err_msg=f"{arm} {condition}")
    print(arm, reference.size, "predictions matched", flush=True)


def export(cache, out, arm, test_cache):
    torch.set_num_threads(1)
    with threadpool_limits(1):
        source = np.load(cache / "train.npy", allow_pickle=False)
        labels = np.load(cache / "train_y.npy", allow_pickle=False)
        if (source.shape != (3000, 4, 28, 10) or labels.shape != (3000,)
                or not np.array_equal(np.bincount(labels), [300]*10)):
            raise ValueError("Expected the previous FSDD training cache")
        col = 0 if arm == "duplicate" else 1
        x = np.concatenate([source[:, 0], source[:, col]])
        arrays = fit(x, np.tile(labels, 2))
        path = out / f"{arm}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        print(path.name, path.stat().st_size, "bytes", flush=True)
        if test_cache:
            verify(path, test_cache, arm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="hd-scenes cache containing train.npy and train_y.npy")
    parser.add_argument("out", type=Path, help="destination directory for the two GRU files")
    parser.add_argument("--verify", type=Path, help="adaptive-noise cache with AudioMNIST predictions")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / f"{arm}.npz").exists() for arm in ARMS):
        parser.error("choose a new output directory")
    if args.jobs == 1:
        for arm in ARMS:
            export(args.cache, args.out, arm, args.verify)
    else:
        with ProcessPoolExecutor(2) as pool:
            tasks = [pool.submit(export, args.cache, args.out, arm, args.verify) for arm in ARMS]
            for task in tasks:
                task.result()

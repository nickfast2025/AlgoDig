"""Only after prediction: pair with both corpora's original labels."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from inputs import gate_matrix, read, sha
from replay import snapshot
from audio_source import iter_audio
from dataset import hd_records
from summary import FIELDS, SEEDS, MODELS, TESTS, check, summarize


def counts(hd, out, archive, am):
    dest = out / "predictions"
    seal = json.loads((dest / "seal.json").read_text(encoding="utf-8"))
    if snapshot(hd, out) != seal["state"]:
        raise ValueError("Inputs changed")
    if {p.name: sha(p) for p in dest.glob("*.npy")} != seal["predictions"]:
        raise ValueError("Predictions changed")
    for name, src in (("am", iter_audio(am)), ("hd", hd_records(archive))):
        records = sorted((k, sp, d) for k, sp, d, _ in src)
        ids, speakers, y = map(np.asarray, zip(*records))
        np.testing.assert_array_equal(ids, read(hd if name == "hd" else out, "ids"))
        base = hd / "predictions" if name == "hd" else dest
        for seed in SEEDS:
            d = read(base, f"duplicate_{seed}")
            a = read(base, f"augmented_{seed}")
            g = read(dest, f"{name}_selected_{seed}")
            route = gate_matrix(out, name, seed)
            np.testing.assert_array_equal(g, np.where(route[None], a, d))
            for sid, sp in enumerate(np.unique(speakers), 1):
                sel = speakers == sp
                number = sid if name == "hd" else int(sp)
                for j, model in enumerate(MODELS):
                    for k, condition in enumerate(TESTS):
                        before, noisy, after = [v[j, k, sel] != y[sel] for v in (d, a, g)]
                        yield (name, number, seed, model, condition, sel.sum(), before.sum(),
                               noisy.sum(), after.sum(), route[k, sel].sum(),
                               (before & ~after).sum(), (~before & after).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("hd", "out", "archive", "am", "output"):
        parser.add_argument(arg, type=Path)
    opt = parser.parse_args()
    records = list(counts(opt.hd, opt.out, opt.archive, opt.am))
    with opt.output.open("x", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(FIELDS)
        w.writerows(records)
    summarize(check(opt.output))

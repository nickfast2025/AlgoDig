"""Fisher Words: paired whole-word and regional classifiers for isolated WAVs."""
import argparse
import hashlib
import math
import tempfile
from pathlib import Path

import numpy as np
from scipy.fft import dct, rfft
from scipy.io import wavfile
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter, resample_poly
from scipy.special import softmax
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits


def _bank():
    hz = np.linspace(0, 4000, 129)[None, :]
    k = (np.geomspace(760, 4600, 34) - 700)[:, None]
    rising = (hz - k[:-2]) / (k[1:-1] - k[:-2])
    falling = (k[2:] - hz) / (k[2:] - k[1:-1])
    return np.maximum(np.minimum(rising, falling), 0)


BANK = _bank()
WINDOW = np.hamming(200)
REGIONS = ((0, 28), (0, 12), (8, 20), (16, 28))


def cepstra(samples, rate):
    """One clip, normalized float samples (time or time x channels) -> 28 x 10."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if x.ndim != 1 or not 1000 <= rate <= 384000 or len(x) < rate / 40:
        raise ValueError("Expected a non-empty audio clip of at least 25 ms")
    if not np.isfinite(x).all() or np.ptp(x) == 0:
        raise ValueError("Invalid or constant signal")
    step = math.gcd(rate, 8000)
    x = resample_poly(x * 32768., 8000 // step, rate // step)
    x -= x.mean()
    x /= np.abs(x).max() + 1e-9
    framing = np.lib.stride_tricks.sliding_window_view
    energy = (framing(x, 200)[::64] ** 2).mean(axis=1)
    active = np.flatnonzero(energy >= 0.005 * energy.max())
    region = slice(max(0, active[0] - 1), active[-1] + 2)
    y = lfilter([1., -.97], [1.], x)
    frames = framing(y, 200)[::64][region]
    mel = (np.abs(rfft(frames * WINDOW, n=256)) ** 2) @ BANK.T
    c = dct(np.log(mel + mel.max() * 1e-5 + 1e-12), axis=1, norm="ortho")[:, :10].copy()
    c[:, 0] = np.log(energy[region] + 1e-8) * 3
    c = gaussian_filter1d(c, max(.55, len(c) / 28 * .42), axis=0)
    t = np.linspace(0, len(c) - 1, 28)
    i = t.astype(int)
    return (c[i] + (c[np.minimum(i + 1, len(c) - 1)] - c[i]) * (t - i)[:, None]).astype("f")


def read_wav(path):
    rate, y = wavfile.read(path)
    if y.dtype.kind == "u":
        y = (y.astype(float) - 128) / 128
    elif y.dtype.kind == "i":
        y = y.astype(float) / (2 ** (y.dtype.itemsize * 8 - 1))
    return cepstra(y, rate)


def folder(path):
    """Folder per label. Ignore hidden folders and sort paths for reproducible fits."""
    files = sorted(f for d in Path(path).iterdir() if d.is_dir() and not d.name.startswith(".")
                   for f in d.iterdir() if f.is_file() and f.suffix.lower() == ".wav")
    if not files:
        raise ValueError(f"No WAV files in {path}/<label>/*.wav")
    return np.stack([read_wav(f) for f in files]), np.array([f.parent.name for f in files])


def features(cep):
    x = np.array(cep, dtype=np.float32, copy=True)
    if x.ndim != 3 or x.shape[1:] != (28, 10) or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a finite array (clips, 28, 10)")
    x[:, :, 0] -= x[:, :, 0].mean(axis=1, keepdims=True)
    x -= .5 * x.mean(axis=1, keepdims=True)
    x[:, :, 0] *= .55
    x *= np.linspace(.85, 1.55, 10, dtype="f")
    x = gaussian_filter1d(x, .8, axis=1)
    x /= np.maximum(np.sqrt(np.mean(x*x, axis=(1, 2), keepdims=True)), 1e-6)
    x = x.astype(float)
    p = np.pad(x, ((0, 0), (1, 1), (0, 0)), mode="edge")
    return np.concatenate([x, .5 * (p[:, 2:] - p[:, :-2])], axis=2)


def _fingerprints(x):
    return np.array([hashlib.sha256(row.astype("<f4").tobytes()).hexdigest() for row in x])


def _ridge(x, y):
    """Use the smaller of the sample and feature systems."""
    x = x.astype(float)
    dual = len(x) < x.shape[1]
    a = x @ x.T if dual else x.T @ x
    a.flat[::len(a)+1] += .25
    w = solve(a, y if dual else x.T @ y, assume_a="pos", overwrite_a=True)
    return x.T @ w if dual else w


class FisherWords:
    """Input: batches of cepstra. Outputs: labels for both pooling rules."""

    def _encode(self, p):
        w, mu, var = self.mix, self.mu, self.var
        rows = []
        for start in range(0, len(p), 64):
            x = (p[start:start+64] - self.center) / self.scale
            z = (x[:, :, None] - mu) / np.sqrt(var)
            probs = softmax(np.log(w) - .5 * ((z*z).sum(-1) + np.log(var).sum(-1)), axis=-1)
            a = (probs / np.sqrt(w))[..., None]
            zero = ((probs - w) / np.sqrt(w))[..., None]
            h = np.concatenate((zero, a*z, a*(z*z-1) / np.sqrt(2)), axis=-1)
            parts = []
            for lo, hi in REGIONS:
                block = h[:, lo:hi].mean(axis=1).reshape(len(x), -1)
                block = np.sign(block) * np.sqrt(np.abs(block))
                block /= np.maximum(np.linalg.norm(block, axis=1, keepdims=True), 1e-8)
                parts.append(block * np.sqrt(.6 if lo == 0 and hi == 28 else .4/3))
            rows.append(np.concatenate(parts, axis=1).astype("f"))
        full = np.vstack(rows)
        return full[:, :full.shape[1]//4] / np.sqrt(.6), full

    def fit(self, cep, labels):
        p = features(cep)
        labels = np.asarray(labels)
        if labels.shape != (len(p),) or labels.dtype.kind not in 'iuU':
            raise ValueError("Pass one integer or string label per clip")
        self.classes, idx = np.unique(labels, return_inverse=True)
        self.seen = np.unique(_fingerprints(p))
        if len(self.classes) < 2 or len(self.seen) < 6 or np.bincount(idx).min() < 2:
            raise ValueError("Need >=2 classes, >=2 clips per class and >=6 distinct clips")
        self.center = p.mean(axis=(0, 1))
        self.scale = p.std(axis=(0, 1)) + 1e-6
        take = np.random.default_rng(192).random(p.shape[:2]).argsort(axis=1)[:, :4]
        train = p[np.arange(len(p))[:, None], take].reshape(-1, 20)
        g = GaussianMixture(24, covariance_type="diag", reg_covar=.025, random_state=192)
        with threadpool_limits(1):
            g.fit((train - self.center) / self.scale)
            self.mix, self.mu, self.var = g.weights_, g.means_, g.covariances_
            whole, regional = self._encode(p)
            y = np.eye(len(self.classes))[idx] - 1 / len(self.classes)
            self.global_w = _ridge(whole, y)
            self.time_w = _ridge(regional, y)
        return self

    def predict(self, cep):
        whole, regional = self._encode(features(cep))
        return (self.classes[(whole @ self.global_w).argmax(1)],
                self.classes[(regional @ self.time_w).argmax(1)])

    def evaluate(self, cep, labels):
        labels = np.asarray(labels)
        if labels.shape != (len(cep),) or not np.isin(labels, self.classes).all():
            raise ValueError("All test labels must belong to the training vocabulary")
        if np.isin(_fingerprints(features(cep)), self.seen).any():
            raise ValueError("Test set contains training features. Split recordings first.")
        before, after = self.predict(cep)
        w, r = before != labels, after != labels
        return dict(clips=len(labels), whole_errors=int(w.sum()), regional_errors=int(r.sum()),
                    fixed=int((w & ~r).sum()), broken=int((~w & r).sum()))

    def save(self, path):
        with Path(path).open("xb") as f:
            np.savez_compressed(f, **vars(self))

    @classmethod
    def load(cls, path):
        model = cls()
        with np.load(path, allow_pickle=False) as archive:
            for k in ("center", "scale", "mix", "mu", "var", "classes", "seen", "global_w", "time_w"):
                setattr(model, k, archive[k])
        return model


def demo():
    """End-to-end test on two synthetic frequency sweeps, no human recordings."""
    rng = np.random.default_rng(13)
    with tempfile.TemporaryDirectory() as root:
        path = Path(root)
        for group, n in (("train", 12), ("test", 4)):
            for label in ("up", "down"):
                dest = path / group / label
                dest.mkdir(parents=True)
                for i in range(n):
                    freq = np.linspace(390, 2400, int(rng.integers(3200, 4800)))
                    if label == "down":
                        freq = freq[::-1]
                    phase = np.cumsum(freq * rng.uniform(.9, 1.1)) * (2*np.pi/8000)
                    y = .6 * np.sin(phase) + .03 * rng.normal(size=len(freq))
                    wavfile.write(dest / f"{i}.wav", 8000, (y * 32767).astype("<i2"))
        model = FisherWords().fit(*folder(path / "train"))
        model.save(path / "model.npz")
        print("Synthetic sweeps only. This is a pipeline test, not a speech benchmark.")
        print(FisherWords.load(path / "model.npz").evaluate(*folder(path / "test")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("demo", help="run a local synthetic WAV smoke test")
    for name, key in (("fit", "train_dir"), ("predict", "wav"), ("evaluate", "test_dir")):
        p = sub.add_parser(name)
        p.add_argument("model", type=Path)
        p.add_argument(key, type=Path)
    opt = parser.parse_args()
    try:
        if opt.action == "demo":
            demo()
        elif opt.action == "fit":
            model = FisherWords().fit(*folder(opt.train_dir))
            model.save(opt.model)
            print("Saved", opt.model, "classes:", model.classes.tolist())
        elif opt.action == "predict":
            a, b = FisherWords.load(opt.model).predict(read_wav(opt.wav)[None])
            print(f"whole={a[0]}  regional={b[0]}")
        else:
            print(FisherWords.load(opt.model).evaluate(*folder(opt.test_dir)))
    except (OSError, ValueError, KeyError, EOFError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

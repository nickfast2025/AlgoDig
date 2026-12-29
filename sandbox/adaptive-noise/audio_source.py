"""Verified AudioMNIST 50–60 WAVs for the cross-corpus test.

Source: https://github.com/soerenab/AudioMNIST/tree/630d7dab4c040882834de6fa21baf9a60372accd
Accept a checkout, its data directory, a full repository ZIP or a directory
of files_50.zip through files_60.zip. No archive members are extracted.
"""
import argparse
from hashlib import sha256
import io
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

SPEAKERS = range(50, 61)
MANIFEST = "7adfe35e18227eb9e59cbc2673b1fdcaa292a8d3de00e5ad89140c6b60598b81"
MEMBER = re.compile(r"(?:[^/\\]+/)?data/(5[0-9]|60)/([^/\\]+\.wav)")
EXPECTED = {f"{d}_{s}_{i}.wav" for s in SPEAKERS for d in range(10) for i in range(50)}


def _files(path):
    root = path / "data" if (path / "data").is_dir() else path
    if (root / "50").is_dir():
        for s in SPEAKERS:
            for wav in (root / str(s)).glob("*.wav"):
                if wav.stat().st_size > 131072:
                    raise ValueError("Oversized AudioMNIST WAV")
                yield s, wav.name, wav.read_bytes()
        return
    sources = [(None, path)] if path.is_file() else [
        (s, path / f"files_{s}.zip") for s in SPEAKERS]
    for speaker, source in sources:
        with ZipFile(source) as z:
            for item in z.infolist():
                m = MEMBER.fullmatch(item.filename)
                if not m:
                    continue
                if item.file_size > 131072 or speaker not in (None, int(m[1])):
                    raise ValueError("Oversized or misplaced AudioMNIST WAV")
                yield int(m[1]), m[2], z.read(item)


def iter_audio(path: Path):
    """Yield (raw WAV SHA-256 hex, speaker, digit, mono float64 samples at 8 kHz)."""
    clips, hashes = {}, {}
    for speaker, name, raw in _files(Path(path)):
        if name not in EXPECTED or name in clips or int(name.split("_")[1]) != speaker:
            raise ValueError(f"Unexpected, duplicate or misplaced recording: {name}")
        clips[name] = raw
        hashes[name] = sha256(raw).digest()
    if clips.keys() != EXPECTED:
        raise ValueError(f"Expected 5,500 AudioMNIST WAVs, found {len(clips)}")
    check = sha256()
    for name in sorted(hashes):
        check.update(name.encode("ascii") + b"\0" + hashes[name])
    if check.hexdigest() != MANIFEST:
        raise ValueError("AudioMNIST WAV content differs from the pinned snapshot")
    if clips.pop("7_58_30.wav") != clips["7_58_11.wav"] or len(set(hashes.values())) != 5499:
        raise ValueError("Unexpected AudioMNIST duplicate set")
    for name in sorted(clips, key=hashes.get):
        rate, pcm = wavfile.read(io.BytesIO(clips.pop(name)))
        if rate != 48000 or pcm.ndim != 1 or pcm.dtype != np.int16:
            raise ValueError("Unexpected AudioMNIST format")
        digit, speaker, _ = name.split("_")
        x = resample_poly(pcm.astype(np.float64) / 32768, 1, 6)
        yield hashes[name].hex(), int(speaker), int(digit), x


def _pcm(x):
    y = x - x.mean()
    if not np.isfinite(y).all() or np.ptp(y) == 0:
        raise ValueError("Invalid waveform")
    return sha256(np.rint(y * 30000 / np.abs(y).max()).astype("<i2").tobytes()).digest()


def self_test(path, fsdd):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "projects/fisher-words"))
    from fsdd_split import read_recordings
    source, _ = read_recordings(fsdd)
    ids, waveforms = set(), set()
    for raw in source.values():
        rate, pcm = wavfile.read(io.BytesIO(raw))
        if rate != 8000 or pcm.ndim != 1 or pcm.dtype != np.int16:
            raise ValueError("Unexpected FSDD format")
        ids.add(sha256(raw).hexdigest())
        waveforms.add(_pcm(pcm.astype(float) / 32768))
    if len(ids) != 3000 or len(waveforms) != 3000:
        raise ValueError("Duplicate FSDD waveform")
    last = ""
    counts = np.zeros((11, 10), dtype=int)
    for key, speaker, digit, x in iter_audio(path):
        code = _pcm(x)
        if key <= last or key in ids or code in waveforms:
            raise ValueError("Unexpected digest order or repeated waveform")
        ids.add(key)
        waveforms.add(code)
        counts[speaker - 50, digit] += 1
        last = key
    counts[58 - 50, 7] += 1  # account for the one verified exclusion
    if not np.all(counts == 50):
        raise ValueError("Unexpected AudioMNIST class counts")
    print("5,499 AudioMNIST and 3,000 FSDD clips verified. No shared WAV or normalized PCM.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio_mnist", type=Path)
    p.add_argument("fsdd_zip", type=Path)
    args = p.parse_args()
    self_test(args.audio_mnist, args.fsdd_zip)

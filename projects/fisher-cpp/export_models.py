"""Convert the existing digit pair to fixed-size little-endian inference files."""
import argparse
from pathlib import Path
import struct
import zlib

import numpy as np

FIELDS = (
    ("center", (20,), "<f8"), ("scale", (20,), "<f8"), ("mix", (24,), "<f8"),
    ("mu", (24, 20), "<f8"), ("var", (24, 20), "<f8"), ("time_w", (3936, 10), "<f4"),
)


def serialize(path, arm):
    with np.load(path, allow_pickle=False) as src:
        if not np.array_equal(src["classes"], np.arange(10)):
            raise ValueError("Expected English digit labels 0..9")
        parts = []
        for name, shape, dtype in FIELDS:
            arr = np.asarray(src[name], dtype=dtype, order="C")
            if arr.shape != shape or not np.isfinite(arr).all():
                raise ValueError(f"Invalid parameter: {name}")
            if name in ("scale", "mix", "var") and np.any(arr <= 0):
                raise ValueError(f"Nonpositive parameter: {name}")
            parts.append(arr.tobytes())
    payload = b"".join(parts)
    return struct.pack("<8sII", b"ALGDIG01", arm, zlib.crc32(payload)) + payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    blobs = {k: serialize(args.pair / f"{k}.npz", i)
             for i, k in enumerate(("duplicate", "augmented"))}
    args.output.mkdir(parents=True, exist_ok=False)
    for name, buf in blobs.items():
        with (args.output / f"{name}.fw").open("xb") as f:
            f.write(buf)
        print(name, len(buf), "bytes")

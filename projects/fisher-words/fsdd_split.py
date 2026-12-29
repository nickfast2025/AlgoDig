"""Export the 3,000 FSDD WAVs into speaker-disjoint label folders (Python 3.11+).

Source: https://github.com/Jakobovski/free-spoken-digit-dataset
This is a leave-one-speaker-out experiment, not FSDD's standard index split.
The source archive stays untouched. No downloads or third-party packages.
"""
import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path


REVISION = "26eb9aaf76e81b692f806f9140c2d2777410d7a1"
WAV_SHA256 = "a2e8a660492f28d9eed6270b290d26cbc5c81d6077ce87d3c0ad5adf4d4ee696"
SPEAKERS = ("george", "jackson", "lucas", "nicolas", "theo", "yweweler")
NAME = re.compile(r"(?:[^/\\]+/)?recordings/([0-9])_([a-z]+)_([0-9]+)\.wav")


def read_recordings(archive):
    """Verify names and WAV bytes before creating any output.

    Compare a digest of sorted filename + NUL + raw SHA-256 digest records.
    A GitHub ZIP can have a different root directory or compression for the
    same revision, so the digest deliberately omits ZIP metadata.
    """
    expected = {f"{d}_{s}_{i}.wav" for d in range(10) for s in SPEAKERS for i in range(50)}
    clips = {}
    with archive.open("rb") as stream:
        archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        with zipfile.ZipFile(stream) as z:
            for item in z.infolist():
                if not item.filename.lower().endswith(".wav"):
                    continue
                match = NAME.fullmatch(item.filename)
                if not match:
                    raise ValueError("Unexpected WAV path. Use the original FSDD source ZIP.")
                digit, speaker, index = match.groups()
                name = f"{digit}_{speaker}_{index}.wav"
                if name not in expected or name in clips or item.file_size > 128 * 1024:
                    raise ValueError(f"Unexpected, duplicate or oversized clip: {name}")
                clips[name] = z.read(item)
    if clips.keys() != expected:
        raise ValueError(f"Expected 3,000 clips for six speakers. Found {len(clips)}.")
    manifest = hashlib.sha256()
    for name in sorted(clips):
        manifest.update(name.encode("ascii") + b"\0" + hashlib.sha256(clips[name]).digest())
    if manifest.hexdigest() != WAV_SHA256:
        raise ValueError(f"Recording content differs from FSDD revision {REVISION}.")
    return clips, archive_hash


def export(archive, output, hold_out):
    archive, output = Path(archive), Path(output)
    if hold_out not in SPEAKERS:
        raise ValueError("Unknown speaker")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output folder: {output}")
    clips, archive_hash = read_recordings(archive)
    output.mkdir(parents=True, exist_ok=False)
    for side in ("train", "test"):
        for digit in range(10):
            (output / side / str(digit)).mkdir(parents=True)
    counts = {"train": 0, "test": 0}
    for name, audio in clips.items():
        digit, speaker, index = name.split("_")
        side = "test" if speaker == hold_out else "train"
        with (output / side / digit / f"{speaker}_{index}").open("xb") as f:
            f.write(audio)
        counts[side] += 1
    report = {
        "recordings_revision": REVISION,
        "archive_sha256": archive_hash,
        "wav_manifest_sha256": WAV_SHA256,
        "train_speakers": [s for s in SPEAKERS if s != hold_out],
        "test_speaker": hold_out,
        "clips": counts,
    }
    with (output / "split.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="FSDD source ZIP with recordings/")
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--hold-out", choices=SPEAKERS, required=True,
                        help="speaker whose clips go exclusively to test/")
    args = parser.parse_args()
    try:
        result = export(args.archive, args.output, args.hold_out)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

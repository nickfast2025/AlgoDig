# Native Fisher Words · Build and verify

Run from the AlgoDig repository root. The summary uses only the Python standard library. It checks all ten rows of [parity.csv](parity.csv), looks up seed 17 in the [previous per-speaker scores](../../sandbox/adaptive-noise/counts.csv) and recomputes the six-block timing table from [times.json](times.json).

```sh
python projects/fisher-cpp/summary.py
```

## Build an English digit recognizer

The measured Windows x64 binary used Zig 0.14.1 as a C++17 compiler. The executable uses the C++ standard library and Windows system APIs. With Zig on PATH in PowerShell, use a new run directory.

```powershell
New-Item -ItemType Directory -Path runs/native
zig c++ -std=c++17 -O3 -DNDEBUG -target x86_64-windows-gnu -mcpu=baseline -ffp-contract=off -s -municode projects/fisher-cpp/main.cpp -o runs/native/FisherWords.exe -lcomdlg32 -lpsapi
.\runs\native\FisherWords.exe --help
```

Alternatively use CMake with a C++17 compiler. Locate the resulting executable in the generated build tree and pass `--models runs/native/models` before the WAV paths. On other little-endian platforms the source provides a CLI. The file chooser and benchmark worker require Windows. The timings here apply only to the Zig build.

```sh
cmake -S projects/fisher-cpp -B build/fisher-cpp -DCMAKE_BUILD_TYPE=Release
cmake --build build/fisher-cpp --config Release
```

To train just the two Fisher models, use Python 3.11 with the versions in the [training protocol](../../sandbox/fsdd-noise/REPRODUCE.md). No GRU or evaluation corpus is needed. The data are the [Free Spoken Digit Dataset by Jakobovski and contributors](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Training pairs each original with a duplicate or a copy mixed with 15 dB white noise. Use fresh output paths.

```powershell
python -m pip install ./projects/fisher-words
curl.exe -fL https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/26eb9aaf76e81b692f806f9140c2d2777410d7a1 -o fsdd.zip
python sandbox/adaptive-noise/try_it.py fit fsdd.zip runs/digit-pair --seed 17
python projects/fisher-cpp/export_models.py runs/digit-pair runs/native/models
.\runs\native\FisherWords.exe
```

The export writes `duplicate.fw` and `augmented.fw`. Each starts with the eight bytes `ALGDIG01`, a little-endian uint32 model role and a uint32 CRC of the payload. [export_models.py](export_models.py) specifies field order, dimensions and precision. CRC detects accidental damage. Only use trusted models. The final-layer weights are stored as float32. Exporting directly from the full pair produced the same two files byte for byte as exporting from the CPU study's reduced pair here.

## Replay and benchmark

Follow the [sixth study](../../sandbox/cpu-cost/REPRODUCE.md) through fixture preparation, retaining `runs/scenes`, `runs/adaptive`, `runs/cpu` and the original DEMAND channel 08 recordings. See the [adaptive study](../../sandbox/adaptive-noise/REPRODUCE.md) for speech, background and label provenance. Reuse the seed-17 training pair if already built. If the native weights are already exported, skip the first line.

```powershell
python projects/fisher-cpp/export_models.py runs/cpu/models/fisher32 runs/native/models
python projects/fisher-cpp/verify_all.py runs/native/FisherWords.exe runs/native/models runs/scenes runs/adaptive SCAFE/ch08.wav STRAFFIC/ch08.wav runs/native/parity.csv
python projects/fisher-cpp/test_wav.py runs/native/FisherWords.exe runs/native/models runs/cpu/models/fisher32 runs/cpu/fixtures
python projects/fisher-cpp/compare_cpu.py runs/native/FisherWords.exe runs/native/models runs/cpu/models runs/cpu/fixtures runs/native/times.json
python projects/fisher-cpp/summary.py runs/native
```

- **Replay.** The harness verifies checksums of cached speech, backgrounds, prior selections and predictions. It reconstructs each mixture and sends mono 8 kHz float64 samples to the native worker. The worker chooses a model and returns a digit. The comparison uses the previous regional Fisher output and checks both decisions. It does not test equality of internal floating-point scores. The summary reports the old scores only after the decision counts agree.
- **File handling.** The independent file test uses 8, 16, 22.05, 44.1 and 48 kHz, mono and stereo, six PCM or floating-point encodings, and Unicode paths. Invalid input tests cover broken, short, long, non-finite and constant files plus a damaged model pair.
- **Timing.** The first 100 originals per corpus in digest order each supply five versions, yielding 1,000 mono 8 kHz float64 WAVs. The same new shuffle is used by all workers within each block. Six blocks cover every ordering of three implementations once. Each process is pinned to logical processor 0 here. The Python numerical libraries run single-threaded. The first probe alternates between model roles. The parent measures launch through first response, including imports and loading one model. Each worker then loads both models, warms up on 50 files and times each of the 1,000 files through prediction, excluding output. Each implementation is checked against its own earlier predictions.
- **Statistics.** Time fields are integer nanoseconds. P95 is the 950th ordered latency per block. Report medians over blocks for timing statistics. The peak is the highest Windows process peak working set up to the post-loop sample, in bytes divided by 1,048,576. It includes runtime and shared pages. No cache flush, clock lock or energy measurement was used. The file chooser was tested separately.

Keep raw audio, learned weights, clip-level decisions and local toolchains out of Git. The archive here contains source, aggregate match counts and timings. Reference environment and baseline package versions are listed in the [CPU protocol](../../sandbox/cpu-cost/REPRODUCE.md).

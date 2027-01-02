# AlgoDig · Old algorithms, new jobs

[中文](README.md) · [Windows x64 digit recognizer](https://github.com/nickfast2025/AlgoDig/releases/download/v0.2.0/AlgoDig-Fisher-Windows-x64.zip) · [Interactive collection in Chinese](https://github.com/nickfast2025/AlgoDig/releases/download/v0.2.0/AlgoDig-001-Fisher-Words.html) · [Install Fisher Words](projects/fisher-words/) · [Paper](digs/001-fisher/paper.pdf) · [Reproduction](digs/001-fisher/replication/README.md)

What information did a classic algorithm discard? Restore one piece, give a capable baseline the same advantage and report where the idea breaks. Each dig pairs a research question with a tool you can use.

[![Seven Fisher Words finds, two candidate projects, and the Golden Glove. One snap wiped out half the neural nets in the universe. Our hand didn’t need the other half either.](docs/collection.en.svg)](https://github.com/nickfast2025/algodig-robotics)

## 🧤 [The Golden Glove · AlgoDig Robotics](https://github.com/nickfast2025/algodig-robotics)

[Jiayi Weng’s pen-spinning challenge](https://trinkle23897.github.io/beating-neural-nets/) inspired us to try a 2×2 cube. One simulated hand solved a specific five-turn scramble in **6.69 seconds**. AI helped write the code. A classical search algorithm picked the finger motions offline. The same moves failed on all 12 shifted starts.

[Watch the five turns (23 seconds, Chinese captions)](https://github.com/nickfast2025/algodig-robotics/blob/main/five/five-zh.mp4) · [Reproduce the experiment](https://github.com/nickfast2025/algodig-robotics/blob/main/five/README.md#reproduce) · [Our first single turn](https://github.com/nickfast2025/algodig-robotics/blob/main/runs/one-mm-en.mp4)

## Project 001 · Fisher Words

The seven numbered finds in the [illustrated collection](docs/collection.en.svg) belong to this speech project. They trace the original study and six follow-ups through to an offline Windows digit recognizer.

Classify isolated WAVs on CPU, with no neural network or pretrained weights. In a Python 3.11 environment, from the repository root:

```bash
python -m pip install ./projects/fisher-words
fisher-words demo
```

The smoke test uses synthetic sweeps. For real audio, put one spoken word per WAV file in `samples/train/<label>/` and `samples/test/<label>/`. Use at least two classes with at least two clips each and six distinct training clips in total. Separate speakers. The classifier always picks a known word.

```bash
fisher-words fit model.npz samples/train
fisher-words predict model.npz samples/test/on/01.wav
fisher-words evaluate model.npz samples/test
```

The model reports whole-word and regional predictions side by side. Only load trusted files. Exact matches of training features are rejected in evaluation. You still need to check speaker separation and near duplicates.

No recordings yet? Run the [five-command example with real speech](projects/fisher-words/README.md#还没录音先让五个人教电脑听第六个人). The [standard-library converter](projects/fisher-words/fsdd_split.py) organizes FSDD into per-digit folders, keeping one speaker out for testing and leaving the original ZIP untouched.

### Evidence

nickfast2025, [Temporal Pooling for Fisher Vectors and Bidirectional GRUs in 15 Spoken-Word Tasks](digs/001-fisher/paper.pdf), unreviewed research manuscript. We trained separate ten-way classifiers in each language. Adding three overlapping regions reduced Fisher errors from 4,919 to 4,376 over 25,554 test clips. The original Fisher model started below the whole-word BiGRU three-seed mean and crossed above it in 11 tasks. Six crossed for every seed.

| Language-macro accuracy | Whole | Whole + regions |
| --- | ---: | ---: |
| Fisher | 83.11% | 85.65% |
| BiGRU | 84.97% | 85.52% |

The regional gap was +0.13 percentage points (exploratory 95% speaker-ID interval −0.29 to +0.72). Weighting words equally within each language reversed the ranking. The change also increases dimensionality. No general superiority or equivalence is claimed.

Run `python digs/001-fisher/replication/stats/check_scores.py` to audit archived totals using only Python. We also refit both Fisher models from cached cepstra with the new tool. All 25,554 predictions per model matched the research implementation locally. This is a consistency check, not independent replication.

### Fisher Words · seven finds

The first two follow-ups use the same 3,000 FSDD spoken digits from six speakers, holding out one speaker at a time. Later studies train on FSDD and evaluate other corpora mixed with recorded backgrounds. All are separate from the paper's 15 tasks. The default Fisher Words training command is unchanged.

| Collection | Finding | Limitation |
| --- | --- | --- |
| [01 · Temporal pooling](digs/001-fisher/) | Regional Fisher made 543 fewer errors over 25,554 test clips. | The paper covers isolated words and predates the follow-ups. |
| [02 · Shuffle frame positions](sandbox/fsdd-shuffle/) | With the same number of features, contiguous windows outperformed independent per-clip shuffles on average. | Changing the training record order moved the gap from 1.23 to 0.73 percentage points. |
| [03 · Train with white noise](sandbox/fsdd-noise/) | At 15 dB white test noise, replacing duplicate training clips with noisy copies raised regional Fisher accuracy from 78.67% to 86.96%. The equally augmented BiGRU reached 86.97%. | Fisher lost 0.23 points on original audio versus duplication. At 5 dB white noise, the augmented BiGRU led by 3.66 points. |
| [04 · Café and traffic mixtures](sandbox/hd-scenes/) | The 15 dB primary test failed. At 5 dB, white-noise training improved regional Fisher by 5.77 points on café mixtures and 3.35 points on traffic mixtures. | One background recording per site, added to studio speech. [Reproduction](sandbox/hd-scenes/REPRODUCE.md) |
| [05 · Choose one model per clip](sandbox/adaptive-noise/) | On 5,499 AudioMNIST digits, regional Fisher averaged 84.63% across five equally weighted conditions, above both fixed alternatives. | The same criteria failed on the retrospective Heidelberg replay. Both corpora share the same background sources. [Reproduction](sandbox/adaptive-noise/REPRODUCE.md) |
| [06 · CPU deployment](sandbox/cpu-cost/) | On a Core i7-14700HX, resident regional Fisher took 1.07 ms per WAV at the median vs 1.81 ms for BiGRU. The BiGRU weights were smaller. | One Windows laptop, Python and PyTorch CPU, single requests. [Protocol and checks](sandbox/cpu-cost/REPRODUCE.md) |
| [07 · Native C++17 inference](projects/fisher-cpp/) | The Windows x64 executable and two models total 964,640 bytes. With the same weights, median warm latency fell from 1.12 ms in Python to 0.33 ms in C++. | The same digit and model were selected for 10,589 recordings in five conditions each. Both implementations share recognition errors. [Build and verify](projects/fisher-cpp/REPRODUCE.md) |

Check the stored counts without training via `python sandbox/fsdd-shuffle/summary.py` and `python sandbox/fsdd-noise/summary.py`. [Reproduce the noise study from audio](sandbox/fsdd-noise/REPRODUCE.md). Can this training recipe help new speakers in a real café? [Propose a follow-up](https://github.com/nickfast2025/AlgoDig/issues/new?template=follow-up.md).

### Fisher Words follow-up

The dashed café card belongs to Fisher Words. We plan to test speech recorded on site and compare it with the earlier mixtures.

## Candidate projects

[HOG for image recognition](https://github.com/nickfast2025/AlgoDig/issues/2) and [BM25 for text retrieval](sandbox/bm25-order/) are separate proposals. The [sigmoid lookup experiment](sandbox/) is an independent sandbox study.

**BM25 design review** · [Try the red coat example](https://nickfast2025.github.io/AlgoDig/bm25-order/#coat) or [share a counterexample](https://github.com/nickfast2025/AlgoDig/issues/3). The 36 store layouts use a single hand-written query. The proposed SciFact evaluation has not run.

## Join in

[Suggest a dig](https://github.com/nickfast2025/AlgoDig/issues/new/choose) with a reference, one proposed change, a fair comparator and a result that would change your mind. English and Chinese are welcome.

Inspired by Jiayi Weng's [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/). OpenAI Codex assisted with research and development. [MIT for original software](LICENSE) · [Credits and scope](NOTICE.md)

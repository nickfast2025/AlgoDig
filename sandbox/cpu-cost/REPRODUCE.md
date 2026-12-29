# CPU benchmark reproduction

Run `python sandbox/cpu-cost/summary.py` from the repository root for the stored table. It needs only the Python standard library. All times in [times.json](times.json) are integer nanoseconds, memory fields are bytes. The output CSV uses milliseconds and MiB. P95 is the 950th ordered sample of 1,000. The 250 model-only probes per round start after acoustic feature extraction. They include model-specific normalization, tensor conversion where needed and the final class decision.

## Reference setup

Windows 11 build 26300, Intel Core i7-14700HX, CPython 3.11.9, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, PyTorch 2.14.1 CPU, SoundFile 0.13.1, threadpoolctl 3.7.0, psutil 7.2.2. The worker pins itself to the lowest available logical processor (0 here) before loading numerical libraries. It limits numerical intra-op and inter-op parallelism. The Windows process can have auxiliary threads. The host remains a shared desktop. No frequency lock, power instrument or cache flush was used.

The memory sample is the worker's resident working set after the request loop, plus the Windows peak working set up to that point. The process includes interpreter, shared pages and library initialization. The benchmark excludes training, the parent and disk space used by Python dependencies. Both classifiers use the same front end and routing function. The BiGRU uses PyTorch eager CPU evaluation with inference mode. No inference compiler or quantization is applied to the GRU.

## Build and verify

Run the [previous experiment](../adaptive-noise/REPRODUCE.md) first, keeping `runs/scenes`, `runs/adaptive`, FSDD and the DEMAND channel files. The [workload](PLAN.md) uses the original and four mixed variants for the first 100 utterances per corpus in digest order. The previous study documents provenance and data terms. The raw audio, weights and clip-level predictions stay local. Use empty output folders.

```sh
python -m pip install psutil==7.2.2
python sandbox/adaptive-noise/try_it.py fit fsdd.zip runs/digit-pair --seed 17
python sandbox/cpu-cost/export_gru.py runs/scenes runs/cpu/models/gru --verify runs/adaptive --jobs 2
python sandbox/cpu-cost/prepare_bench.py runs/digit-pair runs/cpu/models runs/scenes runs/adaptive SCAFE/ch08.wav STRAFFIC/ch08.wav runs/cpu/fixtures
python sandbox/cpu-cost/verify_conversion.py runs/cpu/models runs/digit-pair runs/scenes runs/adaptive
python sandbox/cpu-cost/benchmark.py runs/digit-pair runs/cpu/models runs/cpu/fixtures runs/cpu/times.json
python sandbox/cpu-cost/summary.py runs/cpu/times.json
```

The benchmark uses Windows-specific memory counters. The two exported GRUs were checked against all 27,495 earlier seed-17 AudioMNIST predictions per arm. The conversion check tests both Fisher arms across both corpora and all conditions. Comparisons are of predicted digits, not floating point scores. Never treat a subset check as evidence of mathematical equivalence.

The four blocks rotate all variants through each position once. The same shuffled order and first-call probe are used for all four implementations within a block. Two probes route to the original and two to the augmented model. [full-recheck.json](full-recheck.json) is a post-hoc diagnostic of the original Fisher block 1 anomaly. It uses the same worker, ordering, CPU and first-call selection and is excluded from the primary four-block summary.

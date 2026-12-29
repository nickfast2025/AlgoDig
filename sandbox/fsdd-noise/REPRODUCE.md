# Reproducing the noise study

Run each command from the AlgoDig repository root. For a check of the published fold counts, the Python standard library is sufficient.

```sh
python sandbox/fsdd-noise/summary.py
```

The table in [counts.csv](counts.csv) has one row per fold, seed, model and test condition. The columns single, duplicate and augmented count classification errors. Fixed counts clips misclassified by the duplicate arm and correctly classified after augmentation. Broken counts the reverse. Each row represents 500 test recordings. In summary.py, fold net counts sum the three paired runs per person. Divide by three for the mean change in number of errors. All three runs reuse the same originals.

The post-hoc [paired table](counts.paired.csv) counts correct and incorrect predictions for regional Fisher and BiGRU under augmented training. The summary cross-checks all 72 rows against their respective error counts.

## Full run from audio

Reference environment on Windows CPU, Python 3.11.9, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, PyTorch 2.14.1+cpu. Use an isolated environment and the CPU build of PyTorch. The commands below use the Windows curl executable. Use curl on Linux or macOS. Limit BLAS and OpenMP to one thread per worker. Here we used six workers. Reduce --jobs if memory is limited.

```sh
python -m pip install numpy==2.4.6 scipy==1.17.1 scikit-learn==1.9.1 threadpoolctl
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
curl.exe -fL https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/26eb9aaf76e81b692f806f9140c2d2777410d7a1 -o fsdd.zip
python sandbox/fsdd-noise/prepare.py fsdd.zip runs/noise --jobs 6
python sandbox/fsdd-noise/run.py runs/noise --jobs 6
python sandbox/fsdd-noise/score.py fsdd.zip runs/noise runs/noise/check.csv
python sandbox/fsdd-noise/summary.py runs/noise/check.csv
```

Choose a fresh directory for each run. The preparation step checks the recording manifest in [fsdd_split.py](../../projects/fisher-words/fsdd_split.py). It caches per-clip features for all potential roles. No fitted transforms are shared between folds. A training worker uses the current fold's labels only, with a speaker mask applied to originals and derivatives before fitting. Each test contains one previously excluded speaker. The worker saves unlabeled predictions, then the runner checksums source, features, training labels and predictions. Scoring reopens the archive after all folds finish. This local separation supports reproducibility. The original filenames contain labels and the data have been used before.

The [plan](PLAN.md) specifies the conditions. Waveform RMS includes pauses. All models receive the same input features with the same within-clip normalization and local differences. Training-set statistics are fit separately for each arm. Fisher and BiGRU have different optimizers and computing costs. Equal rows and matched augmentations do not imply equal compute. Local runs can vary with the platform.

Data source: [Free Spoken Digit Dataset, Jakobovski and contributors](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We group by speaker and add synthetic noise locally. No audio or per-recording predictions accompany the tables.

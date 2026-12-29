# Reproducing adaptive routing

Use the root of AlgoDig as your working directory. The [plan](PLAN.md) fixes the gate and comparisons. To audit all stored counts without training or dependencies, run:

```sh
python sandbox/adaptive-noise/summary.py
```

Each row in [counts.csv](counts.csv) is a corpus, speaker, seed, model and condition. Duplicate, augmented and adaptive count errors. Switched counts inputs routed to the augmented model. Fixed and broken compare the adaptive output to duplication. Speaker IDs are ordinals 1–12 for Heidelberg and dataset IDs 50–60 for AudioMNIST. For each seed, the random control is the weighted average of the two fixed accuracies over all five conditions, weighted by the observed overall routing fraction. No label is used to set that fraction. Retained gain is (duplicate errors − adaptive errors) / (duplicate errors − augmented errors), only for a positive denominator.

## Full run

1. Follow the [HD scenes instructions](../hd-scenes/REPRODUCE.md) through the model fits. Keep the resulting folder at `runs/scenes`. This supplies FSDD training inputs, HD signals, matched background features and fixed-model predictions with their checksums. Keep the original FSDD and HD archives and the two DEMAND channel 08 WAVs. We used the same Python 3.11 and CPU dependency versions as that study.
2. Obtain [AudioMNIST at the pinned revision](https://github.com/soerenab/AudioMNIST/tree/630d7dab4c040882834de6fa21baf9a60372accd). Credit to Becker et al., [AudioMNIST: Exploring Explainable Artificial Intelligence for audio analysis on a simple benchmark](https://www.sciencedirect.com/science/article/pii/S0016003223007536). The loader accepts a checkout or its ZIP. Only the complete directories 50 through 60 are used. It verifies the names and content of 5,500 WAVs, including one exact duplicate, before retaining 5,499. The individual per-speaker ZIPs from the local checkout are also supported.
3. Replace `AudioMNIST` below with the checkout path. Use a fresh output directory. Set OpenMP and BLAS to one thread per worker. Reduce the worker count if memory is limited.

```sh
python sandbox/adaptive-noise/test_gate.py
python sandbox/adaptive-noise/audio_source.py AudioMNIST fsdd.zip
python sandbox/adaptive-noise/inputs.py runs/scenes AudioMNIST SCAFE/ch08.wav STRAFFIC/ch08.wav runs/adaptive --jobs 6
python sandbox/adaptive-noise/replay.py runs/scenes runs/adaptive --jobs 6
python sandbox/adaptive-noise/score.py runs/scenes runs/adaptive hd_audio.tar.gz AudioMNIST runs/adaptive/check.csv
python sandbox/adaptive-noise/summary.py runs/adaptive/check.csv
```

The observed mono waveform is the sole argument to [use_augmented](gate.py). For HD, the program reconstructs the mixed inputs and verifies all their cached cepstra. For AudioMNIST, each refit includes the first 100 HD originals in digest order as an unscored prediction check against the previous run. The fitting step sees training labels only. The scoring step checks file hashes before joining the test labels. The experiment records both fixed predictions to allow paired comparisons. The separate [single-clip program](try_it.py) chooses a single model before prediction.

In a local check, the seed-17 single-clip program reproduced 1,000 of 1,000 stored regional predictions, using the first 100 original recordings in digest order from each corpus under all five conditions. This checks implementation consistency, not accuracy on additional speech. No input waveforms, learned models or per-clip predictions are included in the repository.

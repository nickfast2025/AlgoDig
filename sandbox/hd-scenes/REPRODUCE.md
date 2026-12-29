# Reproduce the café and traffic mixtures

From the repository root, `python sandbox/hd-scenes/summary.py` checks the [540 archived count rows](counts.csv) and prints all results using only Python's standard library. This check does not train a model.

## Inputs

* Training only: [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1), Jakobovski and contributors, CC BY-SA 4.0. All six speakers and 3,000 WAVs. Use the FSDD zip from [the previous study](../fsdd-noise/REPRODUCE.md).
* Evaluation speech: [Heidelberg Digits, Zenke Lab and Heidelberg University](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/), [raw audio](https://zenkelab.org/datasets/shd/hd_audio.tar.gz). All English-language clips from both partitions are external test material here. No HD data are used for fitting. This is a custom cross-corpus task. Earlier studies used the original HD audio, so this is exploratory.
* Evaluation backgrounds: [DEMAND, Thiemann, Ito and Vincent](https://zenodo.org/records/1227121). The [dataset document](https://zenodo.org/records/1227121/files/DEMAND.pdf?download=1) describes the sites and CC BY-SA 3.0 terms. Use channel 08, the first WAV in each of [SCAFE](https://zenodo.org/records/1227121/files/SCAFE_48k.zip?download=1) and [STRAFFIC](https://zenodo.org/records/1227121/files/STRAFFIC_48k.zip?download=1). Both are 48 kHz. Only these two WAVs are needed.

The scripts check the FSDD manifest, HD archive and two channel files against the originals. No audio, mixed waveforms or per-recording predictions are redistributed. Keep working files local.

## Commands

The CPU run used the [same packages as before](../fsdd-noise/REPRODUCE.md) plus SoundFile 0.13.1. Use Python 3.11 and a new output directory. Extract the two DEMAND channel files under the paths shown. Set BLAS and OpenMP to one thread per worker. Reduce the number of workers on machines with limited RAM.

```sh
python -m pip install soundfile==0.13.1
python sandbox/hd-scenes/dataset.py fsdd.zip hd_audio.tar.gz runs/scenes
python sandbox/hd-scenes/background.py runs/scenes SCAFE/ch08.wav STRAFFIC/ch08.wav --jobs 6
python sandbox/hd-scenes/fit.py runs/scenes --jobs 5
python sandbox/hd-scenes/score.py hd_audio.tar.gz runs/scenes runs/scenes/check.csv
python sandbox/hd-scenes/summary.py runs/scenes/check.csv
```

The two speech corpora use different identifiers. The scripts check for matching normalized PCM and identical training features. Speaker identity cannot be linked independently across databases. Speech, background and noise are processed as floating point. SNR uses full-clip RMS after mean removal. For each test clip, scene and seed, the 15 dB and 5 dB mixtures use the same excerpt. The two sites each provide a single recording of about five minutes. Excerpts can overlap. There are 5,090 original test clips and 12 test speaker IDs in total.

The fitting program sees only the training labels and the input feature arrays. It records hashes of code, inputs and the nine prediction files before scoring. The scoring program checks the hashes, reloads HD labels and groups by speaker. Speaker numbers in the CSV are ordinal positions in sorted order. The columns single, duplicate and augmented count errors. Fixed and broken count the two directions of change between duplicate and augmented. Initial runs that failed at Python import produced no predictions. They were fixed before evaluation.

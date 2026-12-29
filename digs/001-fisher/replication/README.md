# Temporal Pooling for Fisher Vectors and Bidirectional GRUs in 15 Spoken-Word Tasks

nickfast2025 • Experiment guide

The paper prints the essential NumPy pooling step on page 2. This directory adds the frame contributions, data preparation, Fisher fitting, recurrent training, scoring, and grouped uncertainty calculations. Paths in the commands assume the extracted directory is your current directory. Use Python 3.11 without the -O option so verification assertions remain active.

## Start without downloading audio

```text
python stats/check_scores.py
python -m pip install -r requirements.txt
python temporal_pool.py
python stats/paired.py
```

The first check needs only the Python standard library. The last two programs use NumPy. The remaining packages are required for retraining. The first script reports 543 net corrections, a gain of 2.5460 percentage points averaged across languages, and 11 mean crossovers against the whole-word GRU. The paired bootstrap in the last script supplies Figure 1. It uses the original grouped prediction totals. See stats/README.md for the units. Run the scripts from an extracted copy so that their input tables are available.

## Reproduce the Chinese experiment from the public recordings

```text
python replay_chinese.py ../new-zh-run
python check_pool.py ../new-zh-run
```

Choose a fresh output folder outside the code directory. The first command obtains the Chinese split and audio archives with curl. For offline use, append --archives PATH to the first command. PATH must contain splits/zh-CN.tar.gz and audio/zh-CN.tar.gz from MLCommons. The script checks the archive hashes, prepares 2,109 training and 530 test clips, trains Fisher models and six recurrent fits, writes predictions and only then reads the answer file for scoring. It does not replace the original all-task protocol. The second command computes both variants using the compact listing and compares their predictions with the batched implementation. It does not read labels.

On the original Windows CPU environment (Python 3.11.9, libsndfile 1.2.2), a fresh local run from the original archives reproduced the Chinese prediction CSV byte for byte. Expected errors are 53 for whole-word Fisher, 34 for regional Fisher, 37/37/38 for the three whole-word GRUs and 36/35/38 for the regional GRUs. The two Fisher comparisons agreed on all 530 predictions each. This is a same-environment check. Numerical differences between hardware, audio decoders or software versions can change predictions. The seed values, corpus hashes and reference counts are included to diagnose differences.

## Retrain all MSWC tasks

```text
python rerun_many.py ../new-mswc-run
```

This downloads all 22 sets of split metadata and audio for eligible languages, requiring multiple gigabytes, CPU time, an internet connection and curl. Existing archives may be placed under ../new-mswc-run/mlcommons/splits and ../new-mswc-run/mlcommons/audio with the original filenames. Use an otherwise fresh directory. The script runs preparation, fits, prediction sealing, scoring and verification in sequence. The 15 eligible tasks run separately. Inspect ../new-mswc-run/many_results/languages.csv and compare it with stats/languages.csv. The grouped bootstrap in stats/paired.py reads the archived summary, not any new run.

| Experiment step | Files |
| --- | --- |
| Inclusion rule, training-only vocabulary, split and input audit | many/plan.md, many/inventory.py, many/sound_input.py |
| Cepstra, derivatives and mixture | features.py, front.py, fisher/recipe.py |
| Fisher and GRU training | many/train_many.py, gru.py, blind/networks.py, pooling/train.py |
| Lock predictions, join labels, speaker tests, Holm correction | verify_many.py |
| Read archived totals, reproduce Figure 1 | stats/check_scores.py, stats/paired.py |
| Source archive hashes, expected vocabulary and output fingerprints | checksums/mswc.json |

The dated plans in Chinese are the original local records. Retain them byte for byte. The associated scripts verify their file digests. The analysis used CPU training, three PyTorch threads, a single inter-op thread and single-threaded BLAS. Use the environment versions in requirements.txt where possible. The suite was tested on Windows. The code relies on the supplied directory layout, not installation as a Python module.

## English boundary checks

Obtain the [Speech Commands v2 distribution](https://www.tensorflow.org/datasets/catalog/speech_commands) and separate official test archive. Their expected digests are in standard/read_base.py.

```text
python rerun_standard.py ../new-en-run ../speech_commands_v0.02.tar.gz ../speech_commands_test_set_v0.02.tar.gz
```

The program prepares the 12-class and 35-word comparisons and runs the original additional CNN diagnostic. Compare the resulting metrics with checksums/english.json. To exclude an old pilot's answer file, this portable copy omits the legacy overlap counters and the matching checks for that pilot in standard/split_data.py and verify_standard.py. The current train/test checks, selected examples, features, models, scoring and inference are unchanged. The English scripts passed compilation and import checks. The English tasks and the 14 other MSWC tasks were not retrained during this packaging check.

## Attribution and scope

[MLCommons MSWC](https://mlcommons.org/datasets/multilingual-spoken-words/), Mazumder et al., 2021, and [Speech Commands](https://arxiv.org/abs/1804.03209), Warden, 2018, are credited in the manuscript. MSWC was regrouped, filtered and subsampled. Speech Commands v2 was preprocessed with a local training recipe. The datasets use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No audio, original speaker identifiers, per-clip answer files, model weights or access credentials are bundled. The language plans and local result tables support inspection of the reported analysis. Original project code is available under the MIT license. See the repository LICENSE and NOTICE.md for scope.

OpenAI Codex contributed to experimental design, implementation, execution, statistical checks and drafting. The study has not been independently replicated.

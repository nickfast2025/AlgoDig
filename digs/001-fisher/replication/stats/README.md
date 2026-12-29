# Temporal pooling statistics

The files summarize custom MSWC ten-way classification tasks. They omit audio, original corpus IDs, paths and recordings. Each model was fitted per language. The supplement is separate from the manuscript source. The project MIT license covers original software only. See NOTICE.md at the repository root.

## Checks

From this directory run 'python check_scores.py' with Python 3.9+ for the main totals, paired sign tests, Holm adjustment, sensitivity summaries and crossover checks. Run 'python paired.py' with Python 3 and NumPy for Figure 1. The latter resamples all test IDs jointly 20,000 times, holding the tasks, training samples and models fixed. The bootstrap is exploratory. Full retraining and the separate English command tests are outside this small supplement.

## Files and units

* plan.md is the original local plan in Chinese. It predates MSWC model fitting. It was not externally registered.
* tasks.csv lists the 22 candidates, eligibility, exclusion reasons and train-selected vocabularies when available. The words preserve the corpus spelling.
* languages.csv stores the original per-task aggregates. Fractions are on a 0 to 1 scale. The main models are fisher_global (whole), fisher_time (regional), delta (whole GRU), pool (regional GRU). The columns ending in correct_17, correct_29 and correct_43 are counts of correct clips by GRU seed. The added contrast is regional minus whole Fisher. The before and after contrasts are whole GRU minus whole Fisher and regional Fisher minus whole GRU, respectively.
* speaker_counts.csv uses local numeric group keys and one row per language and speaker group. There are 1,077 rows for 1,076 groups. n is the number of test clips. Columns whole3 and regional3 are three times the correct predictions for a fixed Fisher fit. gru3 and window_gru3 sum correct predictions over three seeds. Divide each by 3n to obtain a fraction correct. Audio and original speaker identifiers are excluded.
* chinese_words.csv lists per-word errors for the ten Chinese words. This descriptive breakdown was examined after scoring. It cannot identify a causal mechanism.

## Attribution

Mark Mazumder et al., Multilingual Spoken Words Corpus, NeurIPS Datasets and Benchmarks, 2021.
https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/fe131d7f5a6b38b23cc967316c13dae2-Abstract-round2.html
MLCommons word audio and metadata, https://mlcommons.org/datasets/multilingual-spoken-words/ (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). We regrouped by speaker, selected ten words per task, filtered and deduplicated examples, trained the classifiers, and computed these summaries locally. AI assistance is described in the report.

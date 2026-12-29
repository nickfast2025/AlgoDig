[算法考古局](../../README.md)　›　[项目 001 · Fisher Words](../../README.md#fisher-words)　›　第 02 铲

# 第二铲 · What does a frame shuffle actually remove?

[算法考古局 #1](https://github.com/nickfast2025/AlgoDig/issues/1) · [Fisher Words](../../projects/fisher-words/) · [每折错误数](digest.csv) · [文件名排序复查](path.csv) · [第三铲 · 训练时加白噪声](../fsdd-noise/)

**同一把洗牌规则，和每条录音各洗各的，测的并不是同一个问题。** 在下面的探索实验中，固定洗牌保留了可学习的位置分组。逐条洗牌打破了录音之间的对应。两者仍保留了每帧已有的局部变化信息。只有 6 位说话人，不能用这些结果估算所有语音任务里时间信息的比重。

## Setup

This small CPU experiment uses the [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1) (Jakobovski and contributors, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)). The 3,000 English digit clips are distinct by file digest. Leave one speaker out in turn, training on 2,500 clips and testing on 500 per fold. Each test speaker contributes 50 examples of each digit. This differs from the usual FSDD index split. No audio or individual predictions are distributed.

This is an exploratory extension to [the MSWC study](../../digs/001-fisher/), not another held-out language, a GRU comparison or a replication of a CNN result. We had used FSDD previously. No hyperparameters were tuned on these folds.

1. Compute 28 positions including local differences. Fit normalization and a 24-component diagonal Gaussian mixture using training data only. Cache the Fisher contributions for each position. Check train/test feature separation.
2. Keep the whole-word block untouched. For the three regional models, use the same 3,936 dimensions, three overlapping 12-position windows, weights and ridge penalty. Refit the linear readout in each condition. The identity permutation is checked against the released model.
3. **Contiguous** uses the original positions. **Shared** applies one permutation to every clip in training and testing. **Independent** draws one permutation per clip and keeps it fixed. Both shuffles use seeds 17, 29, 43, 71 and 101. Report mean accuracy across seeds using the same recordings. The five seeds are not five independent test sets.

## Results

| Pooling | Order by WAV digest | Order by filename |
| --- | ---: | ---: |
| Whole word, 984 dimensions | 88.60% | 89.07% |
| Contiguous windows | 89.87% | 89.73% |
| Shared shuffle | 89.31% | 89.33% |
| Independent shuffle | 88.63% | 89.01% |
| Contiguous minus shared | +0.56 pp | +0.41 pp |
| Contiguous minus independent | +1.23 pp | +0.73 pp |

Differences are calculated before rounding. The two right columns reuse all six speakers. The first run used digest order. After noticing the folder-based CLI gave different counts for one speaker, we repeated all six folds in the CLI's filename order. The fixed random stream samples four positions per training item, so reordering training records changes which positions each clip contributes and can alter mixture fitting. The independent shuffle stays tied to the digest rank in both runs. The CLI fold holding out jackson matches filename order (37 whole errors and 35 contiguous errors).

The ranking by mean is stable here, but the margin is sensitive to implementation details. In digest order, contiguous beats the shared shuffle mean for just three of six speakers. An accuracy change is not a percentage of information. Neither shuffle removes time information already in the frame features.

## Reproduce

From the repository root with Python 3.11. Local versions were NumPy 2.4.6, SciPy 1.17.1 and scikit-learn 1.9.1 on Windows CPU. Results may vary by platform. Use `curl.exe` in Windows PowerShell. Do not run with Python assertions disabled.

```bash
python sandbox/fsdd-shuffle/summary.py
python -m pip install ./projects/fisher-words
curl -fL https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/26eb9aaf76e81b692f806f9140c2d2777410d7a1 -o fsdd.zip
python sandbox/fsdd-shuffle/compare.py fsdd.zip --order digest
python sandbox/fsdd-shuffle/compare.py fsdd.zip --order path
```

The first command checks the arithmetic on the two archived CSVs using the standard library. The last two commands recompute the individual error counts from audio. Columns are error counts except for `fold` and `n`. Fold order is alphabetical by FSDD speaker identifier.

## Optional CNN diagnostic

For a feature map shaped `[N,C,F,T]`, flattening both spatial axes and shuffling all `F*T` cells perturbs frequency and time together. [time_only.py](time_only.py) instead moves entire time columns together. It is a standalone PyTorch example, tested on synthetic square and rectangular maps with PyTorch 2.14.1 CPU. Run `python sandbox/fsdd-shuffle/time_only.py` if PyTorch is installed. We did not rerun a CNN. With a fully flattened linear head a single shared permutation of columns is just a relabeling of input coordinates, whereas for overlapping regions it changes group membership.

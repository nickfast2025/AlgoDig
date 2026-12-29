[算法考古局](../../README.md)　›　[项目 001 · Fisher Words](../../README.md#fisher-words)　›　第 01 铲

# 第一铲 · 给 Fisher 向量加三个时间窗，识别单词能少错多少？

**25,554 条测试录音，净少错 543 条。** 15 种语言各做一道十选一的单词识别题，分段 Fisher 在每种语言上都比整词 Fisher 少错。给双向 GRU 也加上同样的时间窗，两者的语言等权平均准确率只差 0.13 个百分点。

[English manuscript · nickfast2025](paper.pdf) · [Reproduction guide](replication/README.md) · [Results CSV](replication/stats/languages.csv) · [Pooling code](replication/temporal_pool.py)

> **Research report, not peer reviewed.** We compared whole-word and regional pooling in 15 separately trained, ten-class spoken-word tasks. Regional pooling reduced Fisher errors from 4,919 to 4,376. The gap to a similarly pooled BiGRU was small and sensitive to weighting. This experiment does not establish superiority or equivalence.

[← 算法考古局](../../README.md) · [拿自己的 WAV 做实验](../../projects/fisher-words/README.md)

## 先看中文的 530 条录音

整词 Fisher 错了 53 条。常规双向 GRU 训练三次，各错 37、37、38 条。把时间信息加回 Fisher 后，它只错了 34 条。再给 GRU 同样的时间窗，三次各错 36、35、38 条。这些是测试集上的观察值，差几条录音不能证明谁普遍更强。

整词 Fisher 将所有帧的贡献取平均。把同一组帧贡献倒过来，平均值不变。我们保留整词统计，再把标准化后的 28 个位置分成三个重叠窗口（第 1–12、9–20、17–28 个位置），分别统计后按顺序拼接。这样可以区分一段声音出现在词头还是词尾。这个改动也增加了向量维度，单靠前后比较无法把增益全归因于时间位置。

## 一条命令核对核心数字

下载并解压仓库，在本页所在的 `digs/001-fisher/` 目录用 Python 3.11 执行以下命令。无需安装依赖或下载录音，保留默认的断言检查。

```bash
python replication/stats/check_scores.py
```

预期输出包括 `Net fewer errors 543` 和 `('delta', 11, 6)`。脚本核对归档的逐语言、分组统计及各次训练计数。要从录音重新训练，请看[中文重跑及全部任务的说明](replication/README.md)。完整训练需要另行下载数据。这里未包含音频、个人联系方式或逐条答案。

| 语言等权平均准确率 | 整词 | 整词加三个窗口 |
| --- | ---: | ---: |
| Fisher | 83.11% | 85.65% |
| 双向 GRU（三次平均） | 84.97% | 85.52% |

- **改造前后**　原本判错的 1,107 条改对，另有 564 条由对变错。净减少 543 条按录音计数。平均准确率提升 2.546 个百分点按语言等权计算，使用未四舍五入的原值。
- **11 次反超如何计算**　11 个任务同时满足「整词 Fisher < 常规双向 GRU 三次均值 < 分段 Fisher」。若要求每次训练都满足，则有 6 个。这里比较的是实测排名，不代表 11 次都有统计显著性。
- **给双方相同的窗口**　分段 Fisher 减分段 GRU 的差值为 +0.13 个百分点。按测试说话人标识重采样 20,000 次，探索性 95% 区间为 −0.29 至 +0.72。按语言内各词等权再平均，排名反转为 84.18% 对 84.51%。安装 NumPy 后可运行 `python replication/stats/paired.py` 复算区间。

## 逐语言结果

每行都用同一批录音比较四种设置。准确率单位为 %。末列的勾表示相对常规 GRU 三次均值发生反超。每种语言分别训练，输入是已切好的单词。结论不覆盖整句听写、未见语言或大型预训练语音模型。

| 语言 | 测试数 | 整词 Fisher | 常规 GRU | 分段 Fisher | 分段 GRU | Fisher 净少错 | 反超 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| cs | 3020 | 88.08 | 89.47 | 89.34 | 89.44 | 38 | — |
| uk | 1034 | 93.13 | 93.23 | 94.58 | 92.94 | 15 | ✓ |
| et | 1673 | 84.88 | 85.26 | 86.01 | 85.65 | 19 | ✓ |
| tr | 1854 | 84.36 | 86.84 | 85.33 | 87.27 | 18 | — |
| mn | 1563 | 84.01 | 85.84 | 86.69 | 86.61 | 42 | ✓ |
| ky | 974 | 76.59 | 80.12 | 82.03 | 83.09 | 53 | ✓ |
| ar | 1101 | 83.02 | 83.62 | 87.10 | 84.62 | 45 | ✓ |
| fy-NL | 1502 | 79.09 | 81.16 | 81.29 | 80.76 | 33 | ✓ |
| sv-SE | 5809 | 68.53 | 70.07 | 69.79 | 69.62 | 73 | — |
| mt | 1152 | 79.08 | 79.02 | 80.64 | 79.57 | 18 | — |
| id | 3315 | 85.70 | 88.47 | 88.75 | 89.54 | 101 | ✓ |
| br | 812 | 80.54 | 83.95 | 84.11 | 83.13 | 29 | ✓ |
| rm-sursilv | 837 | 78.85 | 81.88 | 82.68 | 83.67 | 32 | ✓ |
| ga-IE | 378 | 90.74 | 92.68 | 92.86 | 93.74 | 8 | ✓ |
| zh-CN | 530 | 90.00 | 92.96 | 93.58 | 93.14 | 19 | ✓ |

## 词表变大后，GRU 仍然领先

另一次 [Speech Commands v2 核查](replication/checksums/english.json)中，去重后 35 词测试集有 10,730 条录音。整词 Fisher 为 83.39%，分段后为 85.34%，净少错 209 条。常规双向 GRU 为 91.24%，分段 GRU 为 91.18%。这些英语录音与前期探索有重叠，单独报告，不能累计到 15 个任务中。

## 数据与核查范围

使用 [MLCommons Multilingual Spoken Words Corpus](https://mlcommons.org/datasets/multilingual-spoken-words/)（[Mazumder et al., 2021](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/fe131d7f5a6b38b23cc967316c13dae2-Abstract-round2.html)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。重新按说话人标识分组、去重、筛选和抽样，构建自定义任务。词表由训练侧选出。22 个候选任务中，15 个达到样本与覆盖要求，共 51,312 条训练录音、25,554 条测试录音。训练与测试标识不重合，不同标识仍可能对应同一人。

- [实验计划](replication/many/plan.md)保存在本地，未做第三方预注册。[全部入选及排除记录](replication/stats/tasks.csv)保留了筛选依据。测试标签用于检查类别覆盖，模型评分前锁定预测。
- [分组统计](replication/stats/speaker_counts.csv)和[字段说明](replication/stats/README.md)可用于复核。文中各任务的完整预测文件未随仓库分发。
- 研究灵感见 [Jiayi Weng, Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/)。实验设计、实现、运行、统计核查与写作有 OpenAI Codex 参与。目前未经过独立复现或同行评审。

## Citation

nickfast2025. *Temporal Pooling for Fisher Vectors and Bidirectional GRUs in 15 Spoken-Word Tasks*. Research manuscript. Please identify the exact repository version or commit when citing results.

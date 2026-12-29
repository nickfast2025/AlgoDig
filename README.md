![算法考古局 AlgoDig，一只戴着探险帽的鼹鼠从地层中挖出芯片化石](docs/algodig.png)

# 老算法，出来上班了！

**如果把当年被扔掉的信息捡回来，老算法今天还能打吗？**

我们是 **算法考古局 · AlgoDig**。每次从旧论文里挖出一个算法，找出它丢掉了什么，改一个地方，再请今天的对手来比一场。挖到宝就开源，挖到坑就标出来。

[第一件工具](projects/fisher-words/) · [论文 PDF](digs/001-fisher/paper.pdf) · [第七铲 · C++ 识别器](projects/fisher-cpp/) · [下一铲挖什么](CONTRIBUTING.md) · [English](README.en.md)

## 001　Fisher Words ｜ 一个词，听三遍？

中文测试里有 530 条录音。老算法听错了 **53** 条，双向 GRU 训练三次，分别听错 **37、37、38** 条。给老算法加三个时间窗，错了 **34** 条。

它其实只听了一遍。

想象你把一段声音拆成一叠卡片，每张记一小段声音的特征。整词 Fisher 把卡片上的数字加起来求平均。**这些卡片已经算好以后，再把它们洗乱，平均值也不会变。** 我们保留整词的平均值，同时给开头、中间和结尾各算一份。老算法就有了粗略的位置感。

| 15 种语言，各做一次十选一 | 整词 | 加三个时间窗 |
| --- | ---: | ---: |
| Fisher 向量 + 岭回归 | 83.11% | **85.65%** |
| 双向 GRU，三次训练取平均 | 84.97% | **85.52%** |

25,554 条测试录音里，Fisher 把 **1,107** 条改对，又把 **564** 条改错，净少错 **543** 条。15 个任务全部改善。其中 11 个从落后变成领先常规 GRU 的三次均值，6 个对每次训练都实现了反超。

<details>
<summary><b>等等，如果 GRU 也拿到三个时间窗呢？</b></summary>

把对手换成分段 GRU，反超三次均值的任务从 11 个降到 8 个，三次都反超的从 6 个降到 5 个。分段两方语言等权平均只差 0.13 个百分点，探索性 95% 区间为 −0.29 至 +0.72。若先在每种语言内按词等权，GRU 反而领先。

换到更大的英语 35 词任务，分段 Fisher 虽然少错 209 条，仍然落后常规 GRU。最可靠的收获是改进了 Fisher 自己。多三个时间窗也增加了维度，位置和容量各贡献多少仍待验证。

[逐语言结果与局限](digs/001-fisher/) · [查看原始汇总表](digs/001-fisher/replication/stats/languages.csv)

</details>

### 论文之后，Fisher 又挖出了什么？

**第七铲，程序加两份模型，能塞进 1 MB 吗？** Windows x64 实测共 964,640 字节。用同一对权重，识别单个英语数字的常驻中位耗时从 Python 版的 1.12 毫秒降到 C++ 版的 0.33 毫秒。[看源码、测速与准确率](projects/fisher-cpp/)

| 研究记录 | 想弄清什么 | 我们看到了什么 |
| --- | --- | --- |
| [原论文 · 三个时间窗](digs/001-fisher/) | 老算法记住开头、中间和结尾，识别会更准吗？ | 15 个任务中 Fisher 全部少错，11 个从落后变为领先常规 GRU 的三次均值。 |
| [追踪 01 · 打乱顺序](sandbox/fsdd-shuffle/) | 维度相同，时间窗的位置有没有用？ | 连续分段优于逐条打乱，改变训练记录顺序后，平均差距从 1.23 变成 0.73 个百分点。 |
| [追踪 02 · 白噪声训练](sandbox/fsdd-noise/) | 训练加噪能否帮模型听清嘈杂的录音？ | 三种模拟噪声下都少错。原声比等量对照低 0.23 个百分点，强白噪声下落后同样加噪训练的 GRU 3.66 个百分点。 |
| [追踪 03 · 咖啡馆和路口](sandbox/hd-scenes/) | 换一套语音，混入实录背景声，收益还在吗？ | 15 dB 主测试未通过。5 dB 压力测试中，咖啡馆和路口分别提高 5.77 和 3.35 个百分点。 |
| [追踪 04 · 自动选择模型](sandbox/adaptive-noise/) | 只听当前录音，能兼顾安静和嘈杂场景吗？ | AudioMNIST 五项等权平均 84.63%，超过两种固定方案。海德堡平均 83.22%，固定加噪版 83.23%。 |
| [追踪 05 · CPU 部署](sandbox/cpu-cost/) | 两个模型都要存，会不会太大？ | Fisher 精简后两份文件合计约 622 KB，末层单精度版约 312 KB，双向 GRU 约 174 KB。 |
| [追踪 06 · C++ 识别器](projects/fisher-cpp/) | 移植后会多认错吗？ | 10,589 条英语数字各回放五个版本，模型选择和数字判断均与 Python Fisher 一致。两版也会一起认错。 |

前两次追踪使用同一批 FSDD 录音，6 人轮流留出 1 人测试。后续用 FSDD 训练，在其他英语数字语料上测试，实录背景声在后期混入。原论文的 15 个任务单独统计。`fisher-words fit` 仍按原方法训练。

**下一铲**　换一家咖啡馆，让新说话人在现场读词，收益还在吗？[接着做这组对照](CONTRIBUTING.md#接着做一次追踪)。

### 想用它？拿两个词试试

从仓库根目录运行，推荐 Python 3.11。无需显卡或 PyTorch。

```bash
python -m pip install ./projects/fisher-words
fisher-words demo
```

演示会在本地生成两类合成声音，让你先跑通完整流程。再把自己的 WAV 分成 `开灯`、`关灯` 等文件夹，训练一个小词表识别器。输入是已经切好的一个词，模型只能在已学的词里选答案。

**[用自己的录音训练 →](projects/fisher-words/)**　｜　**[打开 Python 实现 →](projects/fisher-words/fisher_words.py)**

**手上没有录音？** 试试[让五个人教电脑听第六个人](projects/fisher-words/README.md#还没录音先让五个人教电脑听第六个人)。用公开英语数字录音，在 CPU 上完成按说话人分组、训练、预测和评估。可以直接拿来上一次机器学习实验课。

### 想核对数字？

```bash
python digs/001-fisher/replication/stats/check_scores.py
python sandbox/fsdd-shuffle/summary.py
python sandbox/fsdd-noise/summary.py
python sandbox/hd-scenes/summary.py
python sandbox/adaptive-noise/summary.py
python sandbox/cpu-cost/summary.py
python projects/fisher-cpp/summary.py
```

以上命令仅用 Python 标准库，依次从归档数据核对论文和六次追踪的统计。想从原始录音开始，请读[论文重跑指南](digs/001-fisher/replication/README.md)或各追踪记录中的复现说明。下载仓库后也可以离线打开 [docs/index.html](docs/index.html)，切换对手，看看是哪几种语言改变了排名。

**学术基础**　nickfast2025，[Temporal Pooling for Fisher Vectors and Bidirectional GRUs in 15 Spoken-Word Tasks](digs/001-fisher/paper.pdf)。作者研究报告，尚未经过同行评审或独立复现。实验使用 [MLCommons MSWC](https://mlcommons.org/datasets/multilingual-spoken-words/) 构建的 15 个独立任务，各自训练，不能外推到连续听写或大模型。

## 试掘区 ｜ 一次差点宣布的胜利

给 Sigmoid 查表法重新安排 16 段的位置，最大误差小了约 74%。先别急着庆祝，**横坐标的内存算了吗？**

[自己跑 65,536 个输入，看结论怎么翻转 →](sandbox/)

## 下一铲，谁来挖？

| 线索 | 准备怎么验 |
| --- | --- |
| [语音 · 洗牌会怎样？](https://github.com/nickfast2025/AlgoDig/issues/1) | [六人数字实验](sandbox/fsdd-shuffle/)中，两种洗牌给出了不同答案。欢迎换一套录音检验。 |
| 图像 · 衣服挪两格，HOG 还认得吗？ | 比较原版、位置容错版和小型 CNN，给三方相同的平移样本。 |
| 搜索 · 老检索器能不能读懂词组？ | 给 BM25 加相邻词信息，在同一语料上与原版和向量检索比较。 |

欢迎在 [Issues](https://github.com/nickfast2025/AlgoDig/issues/new/choose) 里推荐一个被遗忘的算法，或贴出一次没能复现的结果。[参与指南](CONTRIBUTING.md)

---

起点是翁家翌（Jiayi Weng）的视觉实验 [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/)。我们把问题带到语音里，再把实验做成可用的工具。项目独立发起。OpenAI Codex 参与了实验、实现、核查和写作。吉祥物是鼹鼠「刨根」。

[原创代码采用 MIT](LICENSE) · [论文、数据、插画与致谢](NOTICE.md)

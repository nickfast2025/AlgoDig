![算法考古局 AlgoDig，一只戴着探险帽的鼹鼠从地层中挖出芯片化石](docs/algodig.png)

# 老算法，出来上班了！

**如果把当年被扔掉的信息捡回来，老算法今天还能打吗？**

我们是 **算法考古局 · AlgoDig**。每次从旧论文里挖出一个算法，找出它丢掉了什么，改一个地方，再请今天的对手来比一场。挖到宝就开源，挖到坑就标出来。

**[下载 Windows 数字识别器](https://github.com/nickfast2025/AlgoDig/releases/download/v0.2.0/AlgoDig-Fisher-Windows-x64.zip)**　·　[下载 Fisher Words 图鉴](https://github.com/nickfast2025/AlgoDig/releases/download/v0.2.0/AlgoDig-001-Fisher-Words.html)　·　[版本记录](CHANGELOG.md)　·　[English](README.en.md)

## 算法考古局 · 宝藏图鉴

**1 个正式项目，7 项进展，另有 1 个机器人番外。** 七件藏品都属于 [**项目 001 · Fisher Words**](#fisher-words)。我们从改进单词识别开始，一路把它做成了离线数字识别器。

[![项目 001 Fisher Words 的七项进展与一项待验证的现场录音实验。右侧是 HOG 和 BM25，下方是金手套与机械手拧魔方实验](docs/collection.svg)](https://nickfast2025.github.io/AlgoDig/treasures.html)

**[🧤 金手套 · 一只手，五步拧回二阶魔方](https://github.com/nickfast2025/algodig-robotics/blob/main/README.zh-CN.md)**　[看 23 秒慢放](https://github.com/nickfast2025/algodig-robotics/blob/main/five/five-zh.mp4) · [看第一版的最后一拧](https://github.com/nickfast2025/algodig-robotics/blob/main/runs/one-mm-zh.mp4)

[翁家翌让机械手转笔](https://trinkle23897.github.io/beating-neural-nets/)，我们把笔换成魔方。AI 帮忙写代码，传统算法提前挑手势。仿真里，一只手用 **6.69 秒** 连拧五步，六面同色。换 12 个起点照做，一次也没拧完。[只改了小指，下一拧怎么就转不动了？](https://github.com/nickfast2025/algodig-robotics/blob/main/five/README.md)

左侧虚线是 Fisher Words 的后续实验。右侧虚线是两个独立的候选项目，[HOG 图像识别](https://github.com/nickfast2025/AlgoDig/issues/2)和 [BM25 文本检索](sandbox/bm25-order/)。[Sigmoid 查表](sandbox/)单列为独立试掘。

> **候选项目 · BM25 正在征集反例**　搜“红色女款外套”，为什么卖黑色外套的店排第一？[在线换个写法试试](https://nickfast2025.github.io/AlgoDig/bm25-order/#coat) · [看 36 种组合](sandbox/bm25-order/) · [到 #3 出题](https://github.com/nickfast2025/AlgoDig/issues/3)

<a id="fisher-words"></a>

## 项目 001 · Fisher Words ｜ 孤立词识别

**第 01–07 铲** 包括一篇研究报告和六次追踪。点下表中的藏品名称查看实验。实物标记做过的研究，其中也有未通过主测试的结果。

| Fisher Words 进展 | 这一铲发现了什么 | 还要注意什么 |
| --- | --- | --- |
| [**01 玉璧 · 三个时间窗**](digs/001-fisher/) | 15 个单词分类任务全部少错，25,554 条录音里净少错 **543 条**。 | 11 项从落后变为领先常规双向 GRU 的三次均值。给 GRU 同样的窗口后，剩 8 项。 |
| [**02 竹简 · 打乱顺序**](sandbox/fsdd-shuffle/) | 维度相同，连续分段比每条录音独立洗牌高 **1.23 个百分点**。 | 换一种训练记录顺序，差距缩到 0.73 个百分点。 |
| [**03 铜铃 · 白噪声训练**](sandbox/fsdd-noise/) | 把等量复制的原声副本换成加噪副本，15 dB 白噪声下分段 Fisher 从 78.67% 提至 **86.96%**，同样加噪的 GRU 为 86.97%。 | 5 dB 强白噪声下，GRU 领先 3.66 个百分点。 |
| [**04 瓷杯 · 咖啡馆与路口**](sandbox/hd-scenes/) | **主测试未通过**。与等量复制原声相比，15 dB 时两处分别变动 +0.09、−1.05 个百分点。 | 更吵的 5 dB 混音下分别提高 5.77、3.35 个百分点。背景为后期混入。 |
| [**05 罗盘 · 自动选择模型**](sandbox/adaptive-noise/) | 听一条录音再决定用哪个模型。AudioMNIST 五种条件等权平均 **84.63%**，超过两个固定方案。 | 海德堡数字上 83.22%，略低于固定加噪版的 83.23%。 |
| [**06 金块 · CPU 部署**](sandbox/cpu-cost/) | 原精度精简版 Fisher 常驻识别中位 **1.07 毫秒**，PyTorch 双向 GRU 为 1.81 毫秒。 | 两份模型文件合计，Fisher 末层单精度版约 312 KB，GRU 约 174 KB。 |
| [**07 元宝 · C++ 识别器**](projects/fisher-cpp/) | 同一对权重，常驻中位耗时从 1.12 降到 **0.33 毫秒**。程序和模型共 964,640 字节。 | 仅测一台 Windows 笔记本。10,589 条录音各测五个版本，和归档的 Python 预测一致，含两版共同的错误。 |

第二、三铲使用 6 位说话人的 FSDD 数据，轮流留出 1 人测试。第四至七铲用 FSDD 训练，在其他英语数字语料上测试。第六、七铲是分开计时的两次实验。[第一铲论文 PDF](digs/001-fisher/paper.pdf) 只报告当时的研究，新增实验单独归档。

**现在就试**　完整解压 [Windows x64 压缩包](https://github.com/nickfast2025/AlgoDig/releases/download/v0.2.0/AlgoDig-Fisher-Windows-x64.zip)，保留 `models` 文件夹，双击 `FisherWords.exe` 选择一条只说了一个英语数字的 WAV。无需安装 Python。程序未签名，会把其他声音也分到 0–9 中的一类。[校验值与适用范围](CHANGELOG.md)

### 第一铲的故事 ｜ 一个词，听三遍？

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

### Fisher Words 后续实验 · 待验证

[咖啡馆现场录音](CONTRIBUTING.md#接着做一次追踪)　第四铲把背景声混入了已有录音。下一步请新说话人在安静处和真实咖啡馆分别读词，看看加噪训练在现场能否减少错误。

## 独立试掘 · Sigmoid 查表

给 Sigmoid 查表法重新安排 16 段的位置，最大误差小了约 74%。先别急着庆祝，**横坐标的内存算了吗？**

[自己跑 65,536 个输入，看结论怎么翻转 →](sandbox/)

## 候选项目 · 等人开挖

| 独立候选项目 | 怎样才算发现了新东西？ |
| --- | --- |
| [HOG · 图像识别](https://github.com/nickfast2025/AlgoDig/issues/2) | 衣服挪两格，HOG 还认得吗？给位置容错版、原版与小型 CNN 相同的平移样本。 |
| [BM25 · 文本检索](sandbox/bm25-order/) | 要求词序相同，能分清车票方向，也可能把缺货的店排在前面。[试四道手写例题](https://nickfast2025.github.io/AlgoDig/bm25-order/)，或帮忙审查 [SciFact 评测计划](sandbox/bm25-order/PLAN.md)。正式评测尚未开始。 |

欢迎在 [Issues](https://github.com/nickfast2025/AlgoDig/issues/new/choose) 里推荐一个被遗忘的算法，或贴出一次没能复现的结果。[参与指南](CONTRIBUTING.md)

---

起点是翁家翌（Jiayi Weng）的视觉实验 [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/)。我们把问题带到语音里，再把实验做成可用的工具。项目独立发起。OpenAI Codex 参与了实验、实现、核查和写作。吉祥物是鼹鼠「刨根」。

[原创代码采用 MIT](LICENSE) · [论文、数据、插画与致谢](NOTICE.md)

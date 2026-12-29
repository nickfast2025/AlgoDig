[算法考古局](../../README.md)　›　[项目 001 · Fisher Words](../../README.md#fisher-words)　›　Python 训练工具

# Fisher Words · 把你的录音变成一个识词器

**给它几组已切好的单词，训练一次，得到两个判断。** 一个只看整词，一个还分别看前、中、后三段。拿一条新录音试试，它们会选同一个词吗？

A small CPU toolkit for training two isolated-word classifiers on your own WAV files. It fits a shared Gaussian mixture and two ridge classifiers. No PyTorch, pretrained weights, microphone access or audio upload required. The demo uses synthetic signals.

[研究报告 PDF](../../digs/001-fisher/paper.pdf) · [复现实验](../../digs/001-fisher/replication/README.md) · [MIT](LICENSE)

## 先跑通

推荐用 Python 3.11 的虚拟环境。从仓库根目录运行以下两条命令。

```bash
python -m pip install ./projects/fisher-words
fisher-words demo
```

演示临时生成上扫和下扫两类信号，写入 WAV、训练、保存、重新加载并评估，随后清理临时目录。它只验证程序能跑通。若系统找不到 `fisher-words` 命令，用 `python -m fisher_words demo`。

## 还没录音？先让五个人教电脑听第六个人

[FSDD](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1) 把所有英文数字录音放在同一个文件夹里。如果随机分文件，模型可能在训练时就听过测试者。下面按说话人划分，从完整的 3,000 条 WAV 开始，不用自己整理目录。

在仓库根目录执行。Windows PowerShell 请将 `curl` 换成 `curl.exe`。也可以[手动下载指定版本](https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/26eb9aaf76e81b692f806f9140c2d2777410d7a1)，存为 `fsdd.zip`，从第二行开始。

```bash
curl -fL https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/26eb9aaf76e81b692f806f9140c2d2777410d7a1 -o fsdd.zip
python projects/fisher-words/fsdd_split.py fsdd.zip samples/fsdd --hold-out jackson
fisher-words fit fsdd.npz samples/fsdd/train
fisher-words predict fsdd.npz samples/fsdd/test/7/jackson_32.wav
fisher-words evaluate fsdd.npz samples/fsdd/test
```

**本地实测**　5 位说话人的 2,500 条录音用于训练，留出 jackson 的 500 条。示例 WAV 两版均输出 7。整词版错 37 条，分段版错 35 条。具体看，6 条改对，4 条改错。这里只展示一个留出人，不代表其他人、语言或设备的效果。与论文的 MSWC 任务分开报告。

转换程序只用 Python 标准库。它检查文件名和音频内容，创建 `train/0/` 到 `train/9/` 以及对应的 `test/`，在 `split.json` 里记录划分。原 ZIP 不变，已有目录和模型不会被覆盖。更换留出人时请另起目录和模型名。数据按原始 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 条款使用，仓库不附录音。

**English quick start.** Install the tool above and run the five commands from the repository root. The [standalone exporter](fsdd_split.py) works without scientific Python packages. It converts the pinned FSDD ZIP into per-digit training and test folders without changing the source. The example holds out one speaker, not the standard index split. Use a new directory and model filename for each fold.

## 同一个识词器，接着做两个实验

在 FSDD 上轮流留出六位说话人中的一位。先看[打乱声音片段后，三个时间窗还有用吗](../../sandbox/fsdd-shuffle/)，再看[训练时加入白噪声，测试时能少错多少](../../sandbox/fsdd-noise/)。后者在 15 dB 白噪声测试下让分段版从 78.67% 提高到 86.96%，原声则从 90.17% 变为 89.93%。两项变化都相对等量复制原声的对照组。

加噪只在[实验脚本](../../sandbox/fsdd-noise/REPRODUCE.md)里启用。下方的 `fit` 命令只用你提供的录音。两个实验也可以从仓库根目录直接核对统计，无需下载录音。

```bash
python sandbox/fsdd-shuffle/summary.py
python sandbox/fsdd-noise/summary.py
```

## 试用自动切换

[第五铲](../../sandbox/adaptive-noise/)的独立脚本可以用 FSDD 训练两个模型。给它一条英语数字 WAV，程序按这一条录音的能量变化先选模型，再识别。该试验需要存两份模型，默认训练和识别命令不变。

[第六铲](../../sandbox/cpu-cost/)保留相同的选择规则，提供[可连续读取本地文件的程序](../../sandbox/cpu-cost/predict.py)。精简版只输出分段判断，省去了训练校验信息和整词输出权重。

[第七铲](../fisher-cpp/)提供独立的 C++17 英语数字识别器。Windows 版可用文件选择窗口，批量处理可用命令行。模型由 Python 训练并导出，运行时无需安装 Python。[编译与复现](../fisher-cpp/REPRODUCE.md)

## 换成自己的声音

准备至少两个词，每段 WAV 只说一个词。比如做一个「开灯 / 关灯」识别器。文件夹名就是标签，可以用中文。每类至少两条，训练集至少六条不同录音。实际使用时尽量多录几个人和几种环境。请让测试者与训练者分开，保留一组始终不参与调参的测试录音。

```text
samples/
  train/
    开灯/    01.wav  02.wav  03.wav  …
    关灯/    01.wav  02.wav  03.wav  …
  test/
    开灯/    11.wav  12.wav  …
    关灯/    11.wav  12.wav  …
```

```bash
fisher-words fit my-words.npz samples/train
fisher-words predict my-words.npz samples/test/开灯/11.wav
fisher-words evaluate my-words.npz samples/test
```

- `fit` 只读取训练目录，按路径排序学习词表和参数，拒绝覆盖已有模型。请保留训练与测试文件夹分开的结构。
- `predict` 输出 `whole` 和 `regional` 两个标签，遇到陌生词也会选一个已知词。它没有唤醒、拒识和连续听写功能。请勿直接接入设备控制。
- `evaluate` 列出样本量、整词错误数、分段错误数、改对数 `fixed` 和改错数 `broken`。净少错等于 `fixed - broken`，可能为负。它会拒绝训练集中出现过的完全相同的输入特征和未知标签，无法代替说话人分组或近重复检测。
- 输入为 SciPy 支持的 PCM 或浮点 WAV，至少 25 毫秒，推荐每段 0.2–2 秒。程序会混为单声道并重采样至 8 kHz。请仅加载可信来源的模型和录音，不要提交含个人声音的文件或训练模型。

## Python 接口

```python
from fisher_words import FisherWords, folder, read_wav

model = FisherWords().fit(*folder("samples/train"))
features = read_wav("samples/test/开灯/11.wav")
whole, regional = model.predict(features[None])
print(whole[0], regional[0])
print(model.evaluate(*folder("samples/test")))
```

## 从论文到实现

1. `read_wav` 和 `cepstra` 把一段音频映射到 28 个相对时间位置。`features` 加入局部差分，形成 28 × 20 的输入。
2. `fit` 只在训练集上估计均值、方差及 24 分量对角高斯混合模型。`_encode` 对每帧计算 Fisher 贡献。
3. 整词版输出 984 维。分段版保留整词和三个窗口（从零起算的半开区间 `[0,12)`、`[8,20)`、`[16,28)`），共 3,936 维。四块分别做带符号平方根和 L2 归一化，平方权重为 0.6 和三个 0.4/3。
4. 两个分类器都用岭回归。工具按样本数与特征数选择较小的线性系统；论文原程序固定用特征空间求解。两版共用语音前端，分类器容量有差别。

## 怎样检查它与论文的一致性

[原实验说明](../../digs/001-fisher/replication/README.md)提供从公开语料获取录音、分割训练测试集和重跑 GRU 的流程。完成中文或全部任务的重跑后，在仓库根目录指定该次运行生成的两个目录。

```bash
python projects/fisher-words/compare_archive.py RUN/mlcommons/prepared RUN/many_results/pred
```

脚本重新拟合两个 Fisher 分类器，按 ID 对齐已准备好的任务并逐条比对预测。留意输出的任务名与总数。我们在本地使用原实验缓存的声学特征测试，15 个任务两版各 25,554 条预测全部匹配。该检查从声学特征开始，未重新解码全量录音，未重训 GRU，也不代表所有平台都会给出完全相同的结果。

```bash
python -m unittest discover -s projects/fisher-words -v
```

# 算法考古局 · 入藏记录

## 未发布 · 金手套

[AlgoDig Robotics](https://github.com/nickfast2025/algodig-robotics/blob/main/README.zh-CN.md) 作为机器人番外加入图鉴。金手套和二阶魔方一起出现在中英文图鉴中。第一项对照用传统算法在 MuJoCo 中试出三个手势，完成二阶魔方的最后一拧。[看对照](https://github.com/nickfast2025/algodig-robotics/blob/main/runs/one-mm-zh.mp4) · [读实验数据](https://github.com/nickfast2025/algodig-robotics/tree/main/runs)。Fisher Words 仍为七项进展。

## [v0.2.0](https://github.com/nickfast2025/AlgoDig/releases/tag/v0.2.0)　Fisher Words 离线识别器

**项目 001 · Fisher Words** 从第一份研究报告到一款能双击运行的工具，共七铲。图鉴中，咖啡馆现场录音是本项目的后续方向，HOG 和 BM25 属于另列的候选项目。每件藏品都有实验记录。实物表示已经做过对照，虚线保留给还在等待验证的想法。藏品的材质不表示成绩排名。

[下载 Windows x64 数字识别器](https://github.com/nickfast2025/AlgoDig/releases/download/v0.2.0/AlgoDig-Fisher-Windows-x64.zip) · [下载项目 001 交互图鉴](https://github.com/nickfast2025/AlgoDig/releases/download/v0.2.0/AlgoDig-001-Fisher-Words.html) · [回到首页](README.md)

| Fisher Words 进展 | 对应工作 | 证据 |
| --- | --- | --- |
| [01 玉璧](digs/001-fisher/) | 给整词加三个时间窗 | 15 项单词分类测试净少错 543 条，研究最初发表于 v0.1.0。 |
| [02 竹简](sandbox/fsdd-shuffle/) | 时间顺序对照 | 逐条洗牌后表现下降，换训练顺序后差距缩小。 |
| [03 铜铃](sandbox/fsdd-noise/) | 训练时加白噪声 | 对照组等量复制原声，15 dB 下从 78.67% 提至 86.96%，GRU 为 86.97%。 |
| [04 瓷杯](sandbox/hd-scenes/) | 咖啡馆与路口混音 | 15 dB 主测试未通过。与等量复制原声相比，5 dB 压力测试分别提高 5.77、3.35 个百分点。 |
| [05 罗盘](sandbox/adaptive-noise/) | 自动选择模型 | AudioMNIST 五种条件等权平均 84.63%，海德堡未超过固定加噪版。 |
| [06 金块](sandbox/cpu-cost/) | CPU 部署 | 比较常驻时间、进程内存和模型存储。Fisher 用时更短，GRU 权重文件更小。 |
| [07 元宝](projects/fisher-cpp/) | C++17 离线识别 | 同权重常驻中位耗时由 1.12 降至 0.33 毫秒。程序和两份权重共 964,640 字节。 |

### 下载后怎么用

- 完整解压 Windows 压缩包，保持 `FisherWords.exe` 与 `models` 文件夹同级。双击选择只说了一个英语数字的 WAV。程序未签名。请只运行来自可信来源的文件。
- 支持 zero 到 nine 十个词。没有连续听写、未知词拒识或麦克风监听。使用自己词表时，请用 [Python 训练工具](projects/fisher-words/)。
- 交互图鉴为单个 HTML 文件，在电脑上用浏览器打开。无需服务器，可以逐件选择藏品查看数据与复算命令。
- 原创软件采用 MIT 许可。模型由 FSDD 训练，原始数据、插图、论文与权重另计，详见 [NOTICE](NOTICE.md) 和压缩包内的说明。没有打包原始录音。

Windows ZIP 的 SHA-256

```text
03f637f66567fdadf257fb888bf66e0e5428c25386f722e06bf4177d0a882d3e
```

## [v0.1.0](https://github.com/nickfast2025/AlgoDig/releases/tag/v0.1.0)　第一铲

发布 [Fisher Words](projects/fisher-words/)、[15 项语音实验及复现材料](digs/001-fisher/)和 [Sigmoid 查表试掘](sandbox/)。报告尚未经过同行评审。后续语音追踪单列，保留原论文与复现包。

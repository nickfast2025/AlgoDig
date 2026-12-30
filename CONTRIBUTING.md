# 算法考古局招募启事

**不要求挖到宝。挖过的坑，请立块牌子。** 欢迎用中文或英文在 [Issues](https://github.com/nickfast2025/AlgoDig/issues/new/choose) 里推荐论文、复核结果和提交反例。不要上传含个人身份的录音、访问密钥或无权公开的数据。

## 如果你只有一个点子

把这句话填完就行。

> 我发现 ____ 会丢掉 ____ 。如果只改 ____ ，也许能在 ____ 任务上减少 ____ 。假如 ____ ，我就放弃这个解释。

## 给每次发现留一个位置

先分清项目和项目内的进展。**项目 001 · Fisher Words** 的七件藏品对应第 01–07 铲，包含原始研究和六次追踪。后续实验沿用项目编号，按项目内的顺序编号。每篇记录都注明项目名称和第几铲。

已有项目的待验证方向用项目内的虚线展位，例如 Fisher Words 的咖啡馆现场录音。独立候选项目放在另一栏，例如 HOG 和 BM25，正式立项时再分配项目编号。Sigmoid 查表这类独立试掘单列。

拿到可复查的结果后，在该项目下增加一件实物标记，附上研究记录、比较数字、适用边界及复算命令。主测试未通过也可以入藏，请直接写明。补充已有实验时保留原结果，另写本次变化。

更新 [首页](README.md)、[英文索引](README.en.md)、[藏品图](docs/collection.svg)、[交互图鉴](docs/treasures.html) 和 [版本记录](CHANGELOG.md)，让每一件实物都能找到实验。原实验的封存代码与数据保持不变。

在交互图鉴里画好藏品和虚线轮廓，更新 [生成脚本](docs/build_collection.py) 中的条目后，从仓库根目录运行 `python docs/build_collection.py`，即可用同一批图形生成首页的藏品图。

## 接着做一次追踪

选一条已有的研究记录，接着问它还没回答的问题。[提交追踪提案](https://github.com/nickfast2025/AlgoDig/issues/new?template=follow-up.md)时附上原链接。一次改一个条件，留下对照、逐组结果和复现命令。复现失败、发现适用边界、提出更公平的对照都值得记下来。

**例如，白噪声训练能帮模型听清真实咖啡馆里的新说话人吗？** 我们测过[合成噪声](sandbox/fsdd-noise/)和[实录背景混音](sandbox/hd-scenes/)。下一步可以这样做。

1. 找独立的新说话人，让他们在安静环境和真实咖啡馆分别说同一组词。事先划分训练和测试人员，记录采集许可。把真实场景录音和后期混入背景声的录音分开报告。
2. 固定说话人、词表、模型和特征，比较原声、原声加等量复制、原声加 15 dB 白噪声副本。给双向 GRU 同样的训练材料。先写下主指标、可接受的原声代价和停止规则。
3. 对每位测试者记录换成加噪副本后，嘈杂场景少错多少、安静场景多错多少。若效果只出现在个别人或单一地点，说明这个局限。只分享授权范围内的汇总。

在同一算法下新增一条追踪记录，链接到上一条证据。把可复算的结果放入 `sandbox/`，在项目首页写清收益和代价，保留历史结果。考虑将改动做成工具选项时，说明适用环境、开销及回归测试。默认行为的变更另行说明。

## 其他可以接手的问题

1. **Fisher 的增益来自哪里？** 保留每段长度、窗口重叠、权重和总维度，在所有音频上应用同一个预先固定的时间索引置换，再按窗口汇聚已有帧贡献。对比整词、随机分组、连续分段。多次置换报告分布。原有 15 组已看过结果，用它们做探索，另找留出任务做确认。
2. **衣服的位置变了怎么办？** 在 [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) 上比较 HOG + 线性分类器、允许局部位移的 HOG 和小 CNN。三者使用相同训练增强。把干净图像和固定平移后的成绩分开报，先锁定边缘填充值及平移幅度。
3. **词序对了就更准吗？** [在线出一道题](https://nickfast2025.github.io/AlgoDig/bm25-order/#coat)，或独立复算 [BM25 商品反例](sandbox/bm25-order/)。请在 [#3](https://github.com/nickfast2025/AlgoDig/issues/3) 里留言。正式评测还在[讨论方案](sandbox/bm25-order/PLAN.md)，尤其欢迎审查相邻词的对照和加分权重。

## 如果你准备开挖

- **先写计划。** 记录前人工作、主指标、算力、内存和调参预算、随机种子、分组去重和停止规则。预先写明看过哪些测试结果。修改计划要留痕。
- **再跑对照。** 保留原版、改造版和合理的现代基线。能给对手同样改造就再测一组。区分改造带来的收益和单纯增加特征数、数据或计算量的收益。
- **最后翻答案。** 训练和验证决定超参数，锁定预测后再看测试答案。保留每次运行，写清反例、不确定性、失败和排除项。不要把用过的测试集说成全新盲测。
- **留下能用的东西。** 研究记录放在 `digs/`，能安装运行的工具放在 `projects/`，小型诊断放在 `sandbox/`。在合并请求里附命令、运行环境、预期输出和授权来源。请勿修改第一期已封存的原实验脚本来适配新想法。

## 本地核查

```bash
python digs/001-fisher/replication/stats/check_scores.py
python sandbox/fsdd-shuffle/summary.py
python sandbox/fsdd-noise/summary.py
python sandbox/hd-scenes/summary.py
python sandbox/adaptive-noise/summary.py
python sandbox/cpu-cost/summary.py
python projects/fisher-cpp/summary.py
python sandbox/sigmoid.py
python -m unittest discover -s sandbox/bm25-order -v
python -m pip install ./projects/fisher-words
python -m unittest discover -s projects/fisher-words -v
fisher-words demo
```

只提交你有权按本仓库 [MIT 许可](LICENSE) 提供的原创代码。外部材料请注明原始来源和许可，只提供链接也可以。

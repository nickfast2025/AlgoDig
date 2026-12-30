# 给搜索出道题 · BM25

**算法考古局 AlgoDig　／　候选项目　／　方案讨论**

**[在线试一下 · 红色外套](https://nickfast2025.github.io/AlgoDig/bm25-order/#coat)**　·　[换成车票方向](https://nickfast2025.github.io/AlgoDig/bm25-order/#route)　·　[评测计划](PLAN.md)　·　[一起出题](https://github.com/nickfast2025/AlgoDig/issues/3)

搜“红色女款外套”，为什么卖黑色外套的店反而排第一？试试把“甲店的商品写法”换成“颜色 / 款式 / 品类”，看看排名怎么变。同一个词序规则用在车票上，又能分清出发地和目的地。

在线试验无需安装，自编内容只在本地计算。下载仓库后，也可直接用浏览器打开 [docs/bm25-order/index.html](../../docs/bm25-order/index.html)。

## 先试，再出题

1. 填搜索词和两条结果。中文也要用空格分词。例如 `北京 到 上海`，保留“到”。
2. 选出你认为更合适的结果。这个选择只用来标明预期，完全不参与评分。
3. 展开“查看加分的词对与计算规则”。点“生成评论草稿”后可编辑或复制，页面不会自动发帖。欢迎在 [AlgoDig #3](https://github.com/nickfast2025/AlgoDig/issues/3#issuecomment-8192618275) 提交可公开的例子。

## 买一件红色女款外套

我们把一家店的两件商品当成一条搜索结果。只有甲店有货。

| 店铺 | 商品清单 | 原版 | A 只看相邻 | B 还看顺序 |
| --- | --- | ---: | ---: | ---: |
| 甲 | 外套 女款 红色 ｜ 衬衫 男款 黑色 | 0.547 | **2.547** | 0.547 |
| 乙 | 女款 外套 黑色 ｜ 男款 衬衫 红色 | 0.547 | 1.547 | **1.547** |

搜 `红色 女款 外套`，两家店包含的词和出现次数完全相同。甲店的“女款 红色”和“外套 女款”正好与查询中的两个相邻词对方向相反。A 给甲店加 2 分，B 一分也不给。乙店两种规则都能靠“女款 外套”拿 1 分，但它卖的红色商品其实是男款衬衫。

**只变写法，商品不变。** 每家店可以按六种顺序排列颜色、款式和品类，店内两件衣服采用同一种写法。外套一直在前，衬衫一直在后，两个商品之间保留独立的分隔符。两家店共 6 × 6 种组合。

| 方法 | 有货的甲领先 | 平局 | 缺货的乙领先 |
| --- | ---: | ---: | ---: |
| 原版 | 0 | 36 | 0 |
| A | 20 | 16 | 0 |
| B | 14 | 16 | 6 |

只看两家店写法一致的 6 种组合，A 有 4 次选对、2 次打平，B 有 2 次选对、4 次打平。B 的 6 次错排全部发生在两家店写法不同的时候。这个分组是在看过结果后追加的检查。

**能得出的结论很有限。** 这是一条手写查询的 36 种变体，不能据此估计真实搜索准确率。把搜索单位从整店换成单件商品，或把配色与款式分字段存储，都可能改变结果。另一道例题“狗追猫”里，B 会纠正 A 的错排。

## 复算

在本目录用 Python 3.11 运行，无需安装第三方库或联网。

```sh
python -X utf8 bm25_order.py
python -X utf8 bm25_order.py "红色 女款 外套" "外套 女款 红色 ｜ 衬衫 男款 黑色" "女款 外套 黑色 ｜ 男款 衬衫 红色" --json
python -X utf8 catalog.py
python -X utf8 -m unittest discover -v
```

- [bm25_order.py](bm25_order.py) 支持多条候选，输出每条的三种分数和命中的查询词对。
- [catalog.py](catalog.py) 会在本目录重新生成 [catalog.csv](catalog.csv)。编号 1 至 6 对应脚本打印的六种属性顺序。`first` 是甲，`second` 是乙。
- [PLAN.md](PLAN.md) 是正式检索评测的讨论草案，尚未冻结。当前包没有下载数据集或运行正式评测的功能。

## 给愿意一起做的人

- **出一道反例**　只要查询、两条结果和你的理由。公开例题会标为已知案例，不能充当盲测。
- **审查对照**　提出一处可能让一方占便宜的细节，例如删掉停用词会不会让原本隔开的词被误判为相邻。
- **独立复算**　先独立计算你最感兴趣的一题，再核对程序输出。正式评测等方案冻结后再进行。

### For collaborators

[Try the interactive example](https://nickfast2025.github.io/AlgoDig/bm25-order/#coat) or open `docs/bm25-order/index.html` offline. You can also run `python -X utf8 bm25_order.py "Beijing to Shanghai" "Beijing to Shanghai" "Shanghai to Beijing"`. Input is case-sensitive and whitespace-tokenized. A rewards adjacent query pairs in either order. B accepts only the original order. All examples are design checks. The 36 catalog layouts vary one hand-written query, and the SciFact evaluation is still a proposal. Share a counterexample or review the controls in [issue #3](https://github.com/nickfast2025/AlgoDig/issues/3).

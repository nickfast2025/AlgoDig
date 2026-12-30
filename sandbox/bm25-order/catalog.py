"""穷举同一个商品例子的排版变体，输出 UTF-8 CSV。无网络或外部依赖。"""
import csv
import itertools
from collections import Counter
from pathlib import Path

from bm25_order import score, winners


QUERY = "红色 女款 外套"
IN_STOCK = ("红色 女款 外套", "黑色 男款 衬衫")
OTHER = ("黑色 女款 外套", "红色 男款 衬衫")
FIELDS = ("颜色", "款式", "品类")
ORDERS = list(itertools.permutations(range(3)))
METHODS = ("base", "a", "b")
LABEL = {(1,): "甲", (2,): "乙", (1, 2): "平"}


def shop(items, order):
    return " ｜ ".join(" ".join(item.split()[j] for j in order) for item in items)


def grid():
    """每家店内部使用相同的字段顺序，两家店可以采用不同顺序。"""
    for i, j in itertools.product(range(len(ORDERS)), repeat=2):
        left = shop(IN_STOCK, ORDERS[i])
        right = shop(OTHER, ORDERS[j])
        assert Counter(left.split()) == Counter(right.split())
        rows = score(QUERY, [left, right])
        assert rows == score(QUERY, [right, left])[::-1]
        row = dict(query=QUERY, first_order=i + 1, second_order=j + 1,
                   first=left, second=right)
        for key in METHODS:
            row[key + "_first"] = format(rows[0][key], ".12f")
            row[key + "_second"] = format(rows[1][key], ".12f")
            row[key + "_winner"] = LABEL[tuple(winners(rows, key))]
        yield row


def totals(rows, key):
    count = Counter(r[key + "_winner"] for r in rows)
    return tuple(count[x] for x in ("甲", "平", "乙"))


if __name__ == "__main__":
    rows = list(grid())
    for i, order in enumerate(ORDERS, 1):
        print(i, " / ".join(FIELDS[k] for k in order))
    print("方法    甲领先  平局  乙领先")
    for name in METHODS:
        print(f"{name:6}", "%6d %5d %6d" % totals(rows, name))
    with Path(__file__).with_name("catalog.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

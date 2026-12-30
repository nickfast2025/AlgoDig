"""对同一组候选比较 BM25、无序相邻加分和有序相邻加分。"""

import argparse
import json
import math
from collections import Counter


K1 = 1.2
B = 0.75
TOL = 1e-9


def _tokens(text, name):
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{name}须为非空文本")
    return text.split()


def score(query: str, docs: list[str]) -> list[dict]:
    """只在给定候选内计算 IDF 和平均长度，按输入顺序返回每条得分。"""
    q = _tokens(query, "查询")
    if not isinstance(docs, list) or not docs:
        raise ValueError("请提供非空候选列表")
    corpus = [_tokens(text, f"候选 {i}") for i, text in enumerate(docs, 1)]
    n = len(corpus)
    avgdl = sum(map(len, corpus)) / n
    df = Counter(word for doc in corpus for word in set(doc))
    idf = {
        w: math.log1p((n - df[w] + 0.5) / (df[w] + 0.5))
        for w in dict.fromkeys(q)
    }
    # 用原始位置组成有向词对，再按首次出现的顺序去重。
    pairs = list(dict.fromkeys(zip(q, q[1:])))
    rows = []
    for doc in corpus:
        tf = Counter(doc)
        norm = K1 * (1 - B + B * len(doc) / avgdl)
        base = sum(weight * tf[w] * (K1 + 1) / (tf[w] + norm)
                   for w, weight in idf.items())
        adjacent = set(zip(doc, doc[1:]))
        a_pairs = [list(p) for p in pairs if p in adjacent or p[::-1] in adjacent]
        b_pairs = [list(p) for p in pairs if p in adjacent]
        rows.append({
            "base": base, "a": base + len(a_pairs), "b": base + len(b_pairs),
            "a_pairs": a_pairs, "b_pairs": b_pairs,
        })
    return rows


def winners(rows, method):
    """返回所有与最高分绝对差不超过 1e-9 的候选编号，从 1 开始。"""
    best = max(row[method] for row in rows)
    return [i for i, row in enumerate(rows, 1) if best - row[method] <= TOL]


def _show_pairs(pairs):
    return "、".join(" → ".join(p) for p in pairs) or "无"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("texts", nargs="*", metavar="文本",
                        help="依次输入查询和候选，每段用引号包住，词之间留空格")
    parser.add_argument("--json", action="store_true", help="按输入顺序导出得分数组")
    args = parser.parse_args()
    query, *docs = args.texts or ["北京 到 上海", "北京 到 上海", "上海 到 北京"]
    try:
        rows = score(query, docs)
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    print(f"查询　{query}")
    for i, (text, row) in enumerate(zip(docs, rows), 1):
        print(f"\n候选 {i}　{text}")
        print(f"  BM25　{row['base']:.6f}")
        print(f"  A 无序相邻　{row['a']:.6f}　命中查询词对　{_show_pairs(row['a_pairs'])}")
        print(f"  B 有序相邻　{row['b']:.6f}　命中查询词对　{_show_pairs(row['b_pairs'])}")
    print()
    for key, name in [("base", "BM25"), ("a", "A 无序相邻"), ("b", "B 有序相邻")]:
        ids = winners(rows, key)
        rank = "并列第一" if len(ids) > 1 else "第一"
        print(f"{name}　候选 {'、'.join(map(str, ids))} {rank}")


if __name__ == "__main__":
    main()

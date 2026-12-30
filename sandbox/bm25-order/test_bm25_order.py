"""固定小例子检查计算规则，不依赖外部语料。"""

import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

from bm25_order import score, winners


class TestBM25Order(unittest.TestCase):
    def test_reverse_query_and_keep_ties(self):
        docs = ["北京 到 上海", "上海 到 北京", "北京 到 上海"]
        for q, expected in [(docs[0], [1, 3]), (docs[1], [2])]:
            rows = score(q, docs)
            self.assertEqual(winners(rows, "base"), [1, 2, 3])
            self.assertEqual(winners(rows, "a"), [1, 2, 3])
            self.assertEqual(winners(rows, "b"), expected)
            self.assertAlmostEqual(rows[0]["base"], 3 * math.log(8 / 7))

    def test_query_frequency_is_ignored_and_document_frequency_is_normalized(self):
        rows = score("a a absent", ["a a b", "b"])
        # N=2, df=1, tf=2, 文档长 3，平均长 2。
        self.assertAlmostEqual(rows[0]["base"], math.log(2) * 4.4 / 3.65)
        self.assertEqual(rows[1]["base"], 0)

    def test_distinct_directed_query_pairs_only(self):
        row = score("x y x y", ["y x z y x"])[0]
        self.assertEqual(row["a_pairs"], [["x", "y"], ["y", "x"]])
        self.assertEqual(row["b_pairs"], [["y", "x"]])
        self.assertAlmostEqual(row["a"], row["base"] + 2)
        self.assertAlmostEqual(row["b"], row["base"] + 1)

    def test_self_pair_scores_once(self):
        row = score("x x x", ["x x x x"])[0]
        self.assertEqual(row["a_pairs"], [["x", "x"]])
        self.assertEqual(row["b_pairs"], [["x", "x"]])

    def test_original_positions_case_and_punctuation(self):
        texts = ["A to B", "A , B", "a B", "A B.", "B\tA", "A\nB"]
        rows = score(" A  B ", texts)
        self.assertEqual([len(r["a_pairs"]) for r in rows], [0, 0, 0, 0, 1, 1])
        self.assertEqual([len(r["b_pairs"]) for r in rows], [0, 0, 0, 0, 0, 1])

    def test_single_word_and_no_overlap(self):
        rows = score("北京", ["上海", "广州"])
        self.assertEqual(winners(rows, "b"), [1, 2])
        for row in rows:
            self.assertEqual([row[k] for k in ("base", "a", "b")], [0, 0, 0])

    def test_absolute_tolerance(self):
        rows = [{"base": x} for x in (100, 100 - 5e-10, 100 - 2e-9)]
        self.assertEqual(winners(rows, "base"), [1, 2])

    def test_invalid_inputs(self):
        for query, docs in [(" ", ["x"]), (None, ["x"]), ("q", "x"),
                            ("q", []), ("q", ["ok", "\t"]), ("q", [1])]:
            with self.subTest(query=query, docs=docs):
                with self.assertRaises(ValueError):
                    score(query, docs)

    def test_json_cli(self):
        cli = Path(__file__).with_name("bm25_order.py")
        args = ["猫 追 狗", "狗 追 猫", "猫 追 狗"]
        result = subprocess.check_output(
            [sys.executable, "-B", "-X", "utf8", str(cli), *args, "--json"]
        )
        self.assertEqual(json.loads(result), score(args[0], args[1:]))


if __name__ == "__main__":
    unittest.main()

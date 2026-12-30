import unittest
from collections import Counter

from bm25_order import score, winners
from catalog import grid, totals


class CatalogTests(unittest.TestCase):
    def test_all_order_combinations(self):
        rows = list(grid())
        self.assertEqual(len(rows), 36)
        self.assertEqual(len({(x["first"], x["second"]) for x in rows}), 36)
        self.assertEqual(totals(rows, "base"), (0, 36, 0))
        self.assertEqual(totals(rows, "a"), (20, 16, 0))
        self.assertEqual(totals(rows, "b"), (14, 16, 6))
        same = [x for x in rows if x["first_order"] == x["second_order"]]
        self.assertEqual(totals(same, "a"), (4, 2, 0))
        self.assertEqual(totals(same, "b"), (2, 4, 0))

    def test_single_catalog_reversal(self):
        left = "外套 女款 红色 ｜ 衬衫 男款 黑色"
        right = "女款 外套 黑色 ｜ 男款 衬衫 红色"
        self.assertEqual(Counter(left.split()), Counter(right.split()))
        rows = score("红色 女款 外套", [left, right])
        self.assertEqual([winners(rows, key) for key in ("base", "a", "b")],
                         [[1, 2], [1], [2]])

    def test_counterexample_in_the_other_direction(self):
        rows = score("狗 追 猫", ["猫 追 狗 了", "猫 被 狗 追"])
        self.assertEqual([winners(rows, key) for key in ("base", "a", "b")],
                         [[1, 2], [1], [2]])

    def test_no_pairs_to_match(self):
        rows = score("北京 到 上海", ["目的地 是 上海 出发地 是 北京", "目的地 是 北京 出发地 是 上海"])
        self.assertTrue(all(winners(rows, k) == [1, 2] for k in ("base", "a", "b")))


if __name__ == "__main__":
    unittest.main()

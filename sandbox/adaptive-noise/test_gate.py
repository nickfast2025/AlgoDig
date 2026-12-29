"""Deterministic unit checks with synthetic inputs only."""
import unittest

import numpy as np

from gate import use_augmented


class GateTests(unittest.TestCase):
    def test_reject(self):
        for x in (np.zeros(800), np.arange(199), np.full(800, np.nan), np.ones((800, 2))):
            with self.assertRaises(ValueError):
                use_augmented(x)

    def test_static_and_burst(self):
        n = np.tile([1., -1.], 4000)
        pulse = n.copy()
        pulse[2000:6000] = 0
        for gain in (-0.25, 1., 20.):
            self.assertTrue(use_augmented(n*gain+1.))
            self.assertFalse(use_augmented(pulse*gain+1.))

    def test_short_clip(self):
        x = np.tile([1., -1.], 460)
        self.assertFalse(use_augmented(x[:-1]))
        self.assertTrue(use_augmented(x))

    def test_independent_of_other_clips(self):
        # A repeated deterministic input should be independent of intervening clips.
        x = np.sin(np.arange(8000))
        result = use_augmented(x)
        use_augmented(np.arange(10000))
        self.assertEqual(result, use_augmented(x))


if __name__ == "__main__":
    unittest.main()

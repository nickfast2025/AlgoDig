import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from fisher_words import FisherWords, cepstra, folder, read_wav


class WordsTest(unittest.TestCase):
    def test_bad_inputs(self):
        for x in [np.zeros(300), np.arange(70), np.full(300, np.nan)]:
            with self.assertRaises(ValueError):
                cepstra(x, 8000)

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            rng = np.random.default_rng(2026)
            for group, n in (("train", 10), ("test", 3)):
                for label, hz in (("low", 340), ("high", 2210)):
                    d = root / group / label
                    d.mkdir(parents=True)
                    for j in range(n):
                        t = np.arange(5200) / 16000
                        s = np.sin(2 * np.pi * (hz + rng.normal()) * t)
                        pcm = (12000*s + rng.normal(size=len(t))*125).astype("<i2")
                        wavfile.write(d / f"{j}.wav", 16000, np.column_stack((pcm, pcm)))
            test = folder(root / "test")
            train = folder(root / "train")
            self.assertEqual(train[0].shape, (20, 28, 10))
            model = FisherWords().fit(*train)
            target = root / "model.npz"
            model.save(target)
            with self.assertRaises(FileExistsError):
                model.save(target)
            loaded = FisherWords.load(target)
            self.assertEqual(loaded.evaluate(*test)["regional_errors"], 0)
            for a, b in zip(loaded.predict(test[0]), model.predict(test[0])):
                np.testing.assert_array_equal(a, b)
            with self.assertRaisesRegex(ValueError, "training features"):
                loaded.evaluate(*train)
            with self.assertRaises(ValueError):
                loaded.evaluate(test[0], ["unseen"] * 6)
            self.assertEqual(read_wav(root / "test/low/0.wav").shape, (28, 10))


if __name__ == "__main__":
    unittest.main()

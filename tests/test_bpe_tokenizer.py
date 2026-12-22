"""Run from the repository root with: python3 -m unittest"""
import tempfile
import unittest

from partb.bpe_tokenizer import BPETokenizer

CORPUS = ["यह एक परीक्षण है", "यह हिंदी भाषा का एक मॉडल है", "भाषा मॉडल का परीक्षण"] * 3


def trained(corpus, vocab_size=300):
    tokenizer = BPETokenizer(vocab_size)
    tokenizer.train(corpus)
    return tokenizer


class BPETokenizerTest(unittest.TestCase):
    def test_round_trip(self):
        tokenizer = trained(CORPUS)
        for text in CORPUS + ["unseen शब्द 123"]:
            self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_cached_result_matches_first_result(self):
        tokenizer = trained(CORPUS)
        first = tokenizer.encode(CORPUS[0])
        first_copy = list(first)
        first.append(-1)  # Changing a result must not change the cache
        self.assertEqual(tokenizer.encode(CORPUS[0]), first_copy)

    def test_retraining_clears_cache(self):
        tokenizer = trained(CORPUS)
        tokenizer.encode("abab")
        tokenizer.train(["abab abab"])
        self.assertEqual(tokenizer.encode("abab"), trained(["abab abab"]).encode("abab"))

    def test_loading_clears_cache(self):
        source = trained(["abab abab"])
        tokenizer = trained(CORPUS)
        tokenizer.encode("abab")
        with tempfile.TemporaryDirectory() as path:
            source.save(path)
            tokenizer.load(path)
        self.assertEqual(tokenizer.encode("abab"), source.encode("abab"))


if __name__ == "__main__":
    unittest.main()

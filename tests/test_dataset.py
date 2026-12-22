import os
import tempfile
import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch is not installed")

from partb.bpe_tokenizer import BPETokenizer
from partc.train_model import TextDataset


class TextDatasetTest(unittest.TestCase):
    def test_every_real_token_is_predicted(self):
        text = "यह एक परीक्षण है"
        tokenizer = BPETokenizer(270)
        tokenizer.train([text])
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "data.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write(text + "\n")
            sample = TextDataset(path, tokenizer)[0]
        self.assertEqual(sample["input_ids"][0].item(), tokenizer.token_to_id["<bos>"])
        self.assertEqual(sample["labels"].tolist(), tokenizer.encode(text))


if __name__ == "__main__":
    unittest.main()

"""Run from the repository root with: python3 -m unittest"""
import io
import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("PyTorch is not installed")

from parta.model import LanguageModel


def build(**overrides):
    config = {"vocab_size": 50, "d_model": 32, "n_heads": 4, "n_layers": 2, "max_seq_len": 16}
    config.update(overrides)
    torch.manual_seed(0)
    return LanguageModel(config)


class LanguageModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.ids = torch.randint(1, 50, (2, 10))
        self.mask = torch.ones_like(self.ids)

    def test_checkpoint_reloads_after_forward_pass(self):
        model = build(dropout=0.2).eval()
        expected = model(self.ids, self.mask)
        checkpoint = io.BytesIO()
        torch.save(model.state_dict(), checkpoint)
        checkpoint.seek(0)

        reloaded = build(dropout=0.2)
        with torch.no_grad():
            for parameter in reloaded.parameters():
                parameter.zero_()  # The match must come from the checkpoint
        reloaded.load_state_dict(torch.load(checkpoint, weights_only=True))
        self.assertTrue(torch.equal(reloaded.eval()(self.ids, self.mask), expected))

    def test_dropout_is_active_only_in_training(self):
        model = build(dropout=0.5)
        model.train()
        self.assertFalse(torch.equal(model(self.ids, self.mask), model(self.ids, self.mask)))
        model.eval()
        self.assertTrue(torch.equal(model(self.ids, self.mask), model(self.ids, self.mask)))

    def test_dropout_defaults_to_off(self):
        model = build().train()
        self.assertTrue(torch.equal(model(self.ids, self.mask), model(self.ids, self.mask)))

    def test_future_tokens_do_not_change_earlier_logits(self):
        model = build().eval()
        changed = self.ids.clone()
        changed[:, 6:] = (changed[:, 6:] % 49) + 1
        before, after = model(self.ids, self.mask), model(changed, self.mask)
        self.assertTrue(torch.allclose(before[:, :6], after[:, :6], atol=1e-6))
        self.assertFalse(torch.allclose(before[:, 6:], after[:, 6:], atol=1e-6))


if __name__ == "__main__":
    unittest.main()

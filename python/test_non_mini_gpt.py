import unittest
import torch
from non_mini_gpt import MiniGPTConfig, NonMiniGPT, next_token_loss, pack_token_sequences


class NonMiniGPTTests(unittest.TestCase):
    def test_forward_shape_and_finite(self):
        cfg = MiniGPTConfig(vocab_size=128, context_size=16)
        model = NonMiniGPT(cfg)
        logits = model(torch.randint(0, cfg.vocab_size, (3, 12)))
        self.assertEqual(tuple(logits.shape), (3, 12, cfg.vocab_size))
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_weight_tying(self):
        model = NonMiniGPT(MiniGPTConfig(vocab_size=128, context_size=16))
        self.assertIs(model.token_embedding.weight, model.output_weight)

    def test_forward_last_matches_last_full_position(self):
        model = NonMiniGPT(MiniGPTConfig(vocab_size=128, context_size=16)).eval()
        inputs = torch.randint(1, 128, (2, 9))
        with torch.no_grad():
            full = model(inputs)[:, -1, 1:]
            efficient = model.forward_last(inputs)[:, 1:]
        torch.testing.assert_close(efficient, full)

    def test_padding_tokens_do_not_change_real_token_context(self):
        model = NonMiniGPT(MiniGPTConfig(vocab_size=128, context_size=8)).eval()
        inputs = torch.tensor([[0, 0, 3, 4, 5]])
        with torch.no_grad():
            before = model.forward_last(inputs)[:, 1:]
            model.token_embedding.weight[0].fill_(1000.0)
            after = model.forward_last(inputs)[:, 1:]
        torch.testing.assert_close(after, before, rtol=1e-5, atol=1e-6)

    def test_all_padding_forward_stays_finite(self):
        model = NonMiniGPT(MiniGPTConfig(vocab_size=64, context_size=8)).eval()
        logits = model(torch.zeros((2, 8), dtype=torch.long))
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_causal_attention(self):
        torch.manual_seed(7)
        model = NonMiniGPT(MiniGPTConfig(vocab_size=64, context_size=8)).eval()
        a = model(torch.tensor([[4, 5, 6, 7]]))
        b = model(torch.tensor([[4, 5, 20, 21]]))
        self.assertTrue(torch.allclose(a[:, :2], b[:, :2], atol=1e-6, rtol=1e-5))

    def test_loss_ignores_padding_targets(self):
        logits = torch.randn(2, 4, 20, requires_grad=True)
        targets = torch.tensor([[1, 2, -100, -100], [3, 4, 5, -100]])
        loss = next_token_loss(logits, targets)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_pack_sequences_preserves_boundaries(self):
        x, y = pack_token_sequences([[4, 5], [6, 7]], context_size=4)
        self.assertEqual(tuple(x.shape), (2, 4))
        self.assertEqual(y[0, 1].item(), 2)
        self.assertEqual(y[1, 1].item(), 2)
        self.assertEqual(y[0, 2].item(), -100)

    def test_default_parameter_budget(self):
        self.assertLess(NonMiniGPT().parameter_count(), 450_000)


if __name__ == "__main__":
    unittest.main()

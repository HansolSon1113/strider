import math
import unittest
from unittest.mock import patch

import torch
from torch.testing import assert_close

from examples.graph import distances
from strider import GraphShortcuts, Strider, StriderConfig, alignment_loss, readout


class GraphTests(unittest.TestCase):
    def test_boundary_intervention(self):
        table = distances([0, 0])
        d = torch.tensor([[0, math.inf, math.inf, math.inf],
                          [0, math.inf, 2, math.inf]])
        assert_close(readout(d, table), torch.tensor([[0., 2., 3., 6.], [0., 2., 2., 5.]]))

    def test_jacobian_and_temperature_bound(self):
        table = distances([0, 0])
        d = torch.tensor([0., 50., 2., 50.], requires_grad=True)
        hard = readout(d, table)
        soft = readout(d, table, tau=0.3)
        self.assertTrue(((hard >= soft) & (hard - soft <= 0.3 * math.log(4))).all())
        jac = torch.autograd.functional.jacobian(lambda x: readout(x, table, 0.3), d)
        assert_close(jac.sum(-1), torch.ones(4))
        self.assertEqual(jac[3].argmax().item(), 2)

    def test_multiple_queries(self):
        model = GraphShortcuts(4, 2)
        zones, inputs = torch.rand(3, 2), torch.rand(5, 3, 4)
        matrices = model.tables(zones)
        for matrix in matrices:
            self.assertTrue((matrix >= 0).all())
            self.assertTrue((matrix.diagonal(dim1=-2, dim2=-1) == 0).all())
        assert_close(model.query(inputs, matrices), torch.stack([model(x, zones) for x in inputs]))


class SequenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(137)
        self.model = Strider(StriderConfig.tiny()).eval()
        # Exercise nonzero relative offsets before running any optimizer steps.
        with torch.no_grad():
            for block in self.model.blocks:
                block.w_shared.normal_(0, 0.04)
        self.tokens = torch.randint(256, (2, 13))
        self.delta = torch.tensor([13, 32768])

    def test_causal_prefixes(self):
        x = self.tokens
        changed = x.clone()
        changed[:, 6:] = (changed[:, 6:] + 5) % 256
        assert_close(self.model(x)[:, :6], self.model(changed)[:, :6])

    def test_prefill_has_no_prefix_scan(self):
        with patch.object(torch.Tensor, "cummin", side_effect=AssertionError("unexpected scan")):
            with patch.object(torch, "cummin", side_effect=AssertionError("unexpected scan")):
                _, state = self.model.prefill(self.tokens)
        self.assertEqual(tuple(state.shape), (3, 2, 32))
        self.assertEqual(state.numel() * state.element_size(), 2 * self.model.cfg.state_bytes)

    @torch.no_grad()
    def test_suffix_matches_decoding(self):
        for hard in (True, False):
            for p in (1, 6, 13):
                kw = dict(delta=self.delta, hard=hard)
                logits, state = self.model.prefill(self.tokens[:, :p], **kw)
                steps = [logits]
                for t in range(p, self.tokens.size(1)):
                    out, updated = self.model.decode_step(self.tokens[:, t], t, state, **kw)
                    self.assertTrue((updated <= state).all())
                    self.assertEqual(updated.shape, state.shape)
                    state = updated
                    steps.append(out)
                assert_close(self.model(self.tokens, prompt=p, **kw),
                             torch.stack(steps, dim=1), atol=1e-5, rtol=1e-5)

    def test_alignment_gradients(self):
        loss = alignment_loss(self.model, self.tokens[:, :-1], self.tokens[:, 1:],
                              prompt=5, delta=self.delta)
        loss.backward()
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        self.assertGreater(self.model.blocks[1].w_shared.grad.abs().sum().item(), 0)

    def test_paper_model(self):
        model = Strider()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 33_818_576)
        _, state = model.prefill(self.tokens[:1, :3])
        self.assertEqual(state.numel() * state.element_size(), 18 * 1024)


if __name__ == "__main__":
    unittest.main()

from collections import Counter
import math
import unittest

import torch
from torch.testing import assert_close
from torch.utils._python_dispatch import TorchDispatchMode

from examples.graph import distances
from strider import GraphShortcuts, Strider, StriderConfig, alignment_loss, readout
from strider.model import _center_table, _prompt_min


class ReductionTrace(TorchDispatchMode):
    """Observe operations below both the Tensor methods and torch functions."""

    def __init__(self):
        super().__init__()
        self.ops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func._schema.name.split("::")[-1]
        if name.startswith("cum") or "scan" in name:
            self.ops["scan"] += 1
        elif name == "amin" and args[0].ndim == 3 and list(args[1]) == [1]:
            self.ops["prompt"] += 1
        elif name == "minimum":
            self.ops["step"] += 1
        return func(*args, **(kwargs or {}))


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

    def test_generation_has_no_prefix_scan(self):
        layers = self.model.cfg.n_layers
        for hard in (False, True):
            for p in (1, 6, 12):
                with self.subTest(hard=hard, prompt=p):
                    with ReductionTrace() as trace:
                        _, state = self.model.prefill(self.tokens[:, :p], hard=hard)
                    self.assertEqual(trace.ops, {"prompt": layers})
                    self.assertEqual(state.numel() * state.element_size(), 2 * self.model.cfg.state_bytes)
                    for t in range(p, self.tokens.size(1)):
                        with ReductionTrace() as trace:
                            _, state = self.model.decode_step(self.tokens[:, t], t, state, hard=hard)
                        self.assertEqual(trace.ops, {"step": layers})

    @torch.no_grad()
    def test_scoring_reductions_in_eval_mode(self):
        layers = self.model.cfg.n_layers
        with ReductionTrace() as trace:
            self.model(self.tokens)
        self.assertEqual(trace.ops, {"scan": layers})
        with ReductionTrace() as trace:
            self.model(self.tokens, prompt=6)
        self.assertEqual(trace.ops, {"prompt": layers, "scan": layers, "step": layers})

    def test_tied_minima_follow_training_kernel(self):
        proposals = torch.tensor([[[1.], [1.], [3.]]], requires_grad=True)
        _prompt_min(proposals).sum().backward()
        assert_close(proposals.grad, torch.tensor([[[1.], [0.], [0.]]]))
        # (1, 0) beats (0, 1) by destination, then (2, 0) by source.
        z = torch.tensor([[2., 0., 1.], [0., 2., 2.], [0., 1., 2.]], requires_grad=True)
        _center_table(z).sum().backward()
        expected = torch.ones_like(z)
        expected[1, 0] -= z.numel()
        assert_close(z.grad, expected)

    def test_basis_reuse_and_refresh(self):
        block = self.model.blocks[0]
        _, state = self.model.prefill(self.tokens[:, :6])
        basis = block._basis_cache
        assert_close(basis, block.Bm_U @ block.Bm_V)
        self.model.decode_step(self.tokens[:, 6], 6, state)
        self.model.prefill(self.tokens)
        self.assertIs(block._basis_cache, basis)
        self.assertFalse(any("cache" in k for k in self.model.state_dict()))
        with torch.no_grad():
            block.Bm_V.add_(0.25)
        self.model.prefill(self.tokens)
        self.assertIsNot(block._basis_cache, basis)
        assert_close(block._basis_cache, block.Bm_U @ block.Bm_V)
        self.model.load_state_dict(self.model.state_dict())
        self.assertIsNone(block._basis_cache)
        self.model.prefill(self.tokens)
        self.model.train()
        self.assertIsNone(block._basis_cache)
        self.model(self.tokens).square().mean().backward()
        for factor in (block.Bm_U, block.Bm_V):
            self.assertGreater(factor.grad.abs().sum().item(), 0)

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
        bases = [block._basis_cache for block in model.blocks]
        self.assertEqual(sum(b.numel() * b.element_size() for b in bases), 13_824 * 1024)


if __name__ == "__main__":
    unittest.main()

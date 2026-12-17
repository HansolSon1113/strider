"""Portable FP32 implementation of Sections 7 through 9."""
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .readout import readout


@dataclass(frozen=True)
class StriderConfig:
    """Defaults describe the 34M parameter model used for PG-19."""

    vocab_size: int = 32768
    n_layers: int = 12
    d_model: int = 384
    d_ff: int = 1008
    C: int = 24  # matrix channels
    N: int = 16  # nodes per channel
    M: int = 48  # basis matrices
    K: int = 384  # proposal width
    H: int = 192  # coefficient network hidden width
    bm_r: int = 2
    F_pe: int = 32
    p_min: float = 2.1
    p_max: float = 512.0
    gains: tuple[float, ...] = (0.0, 0.35, 1.0, 3.0)
    rms_eps: float = 1e-6
    ln_eps: float = 1e-5

    def __post_init__(self):
        if min(self.vocab_size, self.n_layers, self.d_model, self.d_ff, self.C, self.N,
               self.M, self.K, self.H, self.bm_r, self.F_pe) <= 0:
            raise ValueError("Dimensions must be positive")
        if not self.gains or self.K % len(self.gains):
            raise ValueError("K must be divisible by the number of cost scales")
        if self.d_model < 2 * self.F_pe or not 0 < self.p_min <= self.p_max:
            raise ValueError("Check position encoding dimensions and periods")

    @classmethod
    def tiny(cls):
        """Small demonstration with the same broadcast and reduction rules."""
        return cls(vocab_size=256, n_layers=3, d_model=32, d_ff=80, C=4,
                   N=8, M=8, K=32, H=16, F_pe=8, p_max=16.0)

    @property
    def state_bytes(self) -> int:
        return self.n_layers * self.K * 4


def _rms(x: Tensor, eps: float) -> Tensor:
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


def _center_table(raw: Tensor) -> Tensor:
    # Match the training kernel's tie order: first destination, then first source.
    if torch.is_grad_enabled():
        ground = raw.min(-2, keepdim=True).values.min(-1, keepdim=True).values
    else:
        ground = raw.amin(dim=(-2, -1), keepdim=True)
    return raw - ground


def _prompt_min(e: Tensor) -> Tensor:
    # During alignment the first minimizing position receives the gradient.
    if torch.is_grad_enabled():
        return e.min(dim=1, keepdim=True).values
    return e.amin(dim=1, keepdim=True)


def _linear(width, out, bias, gen):
    bound = 1.0 / math.sqrt(width)
    w = (torch.rand(width, out, generator=gen) * 2.0 - 1.0) * bound
    b = (torch.rand(out, generator=gen) * 2.0 - 1.0) * bound if bias else None
    return w, b


class _Block(nn.Module):
    def __init__(self, cfg: StriderConfig, gen: torch.Generator, first: bool):
        super().__init__()
        self.cfg, self.first = cfg, first
        d, K, H, M, C, N, R = cfg.d_model, cfg.K, cfg.H, cfg.M, cfg.C, cfg.N, cfg.bm_r
        # Preserve the training implementation's parameter names and RNG order.
        P = nn.Parameter
        tok_w, tok_b = _linear(d, K, True, gen)
        w1, b1 = _linear(K + 2, H, True, gen)
        w2, _ = _linear(H, M, False, gen)
        self.norm_in = P(torch.ones(d))
        self.tok_proj_w, self.tok_proj_b = P(tok_w), P(tok_b)
        self.w_shared = P(torch.zeros(d if first else N))
        gains = torch.tensor(cfg.gains).repeat(K // len(cfg.gains))
        self.register_buffer("gains", gains, persistent=False)
        self.g_norm_w, self.g_norm_b = P(torch.ones(K)), P(torch.zeros(K))
        self.mlp_w1, self.mlp_b1, self.mlp_w2 = P(w1), P(b1), P(w2)
        self.Zbar = P(torch.zeros(C, N, N))
        scale = math.sqrt(2.0 / math.sqrt(M * R))
        self.Bm_U = P(torch.randn(M, C, N, R, generator=gen) * scale)
        self.Bm_V = P(torch.randn(M, C, R, N, generator=gen) * scale)
        self.register_buffer("_basis_cache", None, persistent=False)
        self._basis_key = None
        self.register_load_state_dict_post_hook(self._after_load)
        boundary = torch.randn(d, C * N, generator=gen) * (0.60 / math.sqrt(d))
        self.d0_proj_w = P(boundary[:, N:].clone() if first else boundary)
        self.d0_proj_b = P(torch.zeros(C * N))
        self.theta_taus_dk = P(torch.full((C,), -0.3))
        self.read_ln_w, self.read_ln_b = P(torch.ones(C * N)), P(torch.zeros(C * N))
        scale = 0.50 / math.sqrt(C * N) / math.sqrt(2 * cfg.n_layers)
        self.out_proj_w = P(torch.randn(C * N, d, generator=gen) * scale)
        self.norm_ffn = P(torch.ones(d))
        self.ffn_w_gate_up = P(_linear(d, 2 * cfg.d_ff, False, gen)[0])
        down = 1.0 / math.sqrt(cfg.d_ff) / math.sqrt(2 * cfg.n_layers)
        self.ffn_w_down = P(torch.randn(cfg.d_ff, d, generator=gen) * down)

    def _after_load(self, module, incompatible_keys):
        self._basis_cache = self._basis_key = None

    def train(self, mode: bool = True):
        if mode:
            self._basis_cache = self._basis_key = None
        return super().train(mode)

    def _basis(self) -> Tensor:
        """Share the expanded basis across prompts and steps with fixed weights."""
        u, v = self.Bm_U, self.Bm_V
        if torch.is_grad_enabled():
            return u @ v
        # Optimizer updates and checkpoint copies advance the version counters.
        # Parameters created inside inference_mode have no counter.
        key = tuple((id(p), None if p.is_inference() else p._version, p.device, p.dtype)
                    for p in (u, v))
        if self._basis_cache is None or self._basis_key != key:
            with torch.autocast(device_type=u.device.type, enabled=False):
                self._basis_cache = u @ v
            self._basis_key = key
        return self._basis_cache

    def table(self, z: Tensor) -> Tensor:
        """Map [batch, contexts, K] to directed matrices [batch, contexts, C, N, N]."""
        k = self.cfg.K
        mean = z.mean(-1, keepdim=True)
        var = (z - mean).square().mean(-1, keepdim=True)
        norm = (z - mean) * torch.rsqrt(var + self.cfg.ln_eps)
        features = norm * self.g_norm_w + self.g_norm_b
        hidden = features @ self.mlp_w1[:k]
        hidden = hidden + torch.asinh(mean / 4) * self.mlp_w1[k]
        hidden = hidden + torch.asinh(torch.sqrt(var + 1e-12) / 4) * self.mlp_w1[k + 1]
        weights = F.silu(hidden + self.mlp_b1) @ self.mlp_w2
        raw = self.Zbar + torch.einsum("blm,mcij->blcij", weights, self._basis())
        return _center_table(raw)

    def forward(self, h, ref, prompt, previous, hard):
        cfg = self.cfg
        x = _rms(h, cfg.rms_eps) * self.norm_in
        u = x @ self.tok_proj_w + self.tok_proj_b
        q = 4.0 * ((x if self.first else ref) @ self.w_shared)
        offset = q.unsqueeze(-1) if self.first else q.unsqueeze(-1) * self.gains
        e = u + offset

        if previous is not None:  # one incremental step
            g = torch.minimum(previous[:, None], e)
        elif prompt == 0:  # all causal prefix targets
            g = e.cummin(dim=1).values
        else:  # one prompt context, followed by optional supervised suffixes
            g = _prompt_min(e[:, :prompt])
            if prompt < e.size(1):
                suffix = e[:, prompt:].cummin(dim=1).values
                g = torch.cat((g, torch.minimum(g, suffix)), dim=1)
            offset = torch.cat((offset[:, :1], offset[:, prompt:]), dim=1)

        # Store the uncentered minimum. The current origin changes at each step.
        table = self.table(g if self.first else g - offset)
        if 0 < prompt < h.size(1):
            table = torch.cat((table[:, :1].expand(-1, prompt, -1, -1, -1),
                               table[:, 1:]), dim=1)

        v = x @ self.d0_proj_w
        if self.first:
            v = F.pad(v, (cfg.N, 0))  # fixed start in channel zero
        v = (v + self.d0_proj_b).unflatten(-1, (cfg.C, cfg.N))
        boundary = v - v.min(dim=-1, keepdim=True).values
        temperature = None if hard else 0.05 + 0.95 * self.theta_taus_dk.sigmoid()
        a = readout(boundary, table, temperature)
        if self.first:
            ref = _rms(a[:, :, 0], cfg.rms_eps)

        a = F.layer_norm(a.flatten(-2), (cfg.C * cfg.N,), self.read_ln_w,
                         self.read_ln_b, cfg.ln_eps)
        y = h + a @ self.out_proj_w
        gate, up = (_rms(y, cfg.rms_eps) * self.norm_ffn @ self.ffn_w_gate_up).chunk(2, -1)
        return y + (F.silu(gate) * up) @ self.ffn_w_down, ref, g[:, -1]


class Strider(nn.Module):
    """Token IDs have shape [batch, length]. Optional delta has one offset per sequence."""

    def __init__(self, cfg: StriderConfig | None = None, seed: int = 42):
        super().__init__()
        self.cfg = c = cfg or StriderConfig()
        gen = torch.Generator().manual_seed(seed)
        self.emb_w = nn.Parameter(torch.randn(c.vocab_size, c.d_model, generator=gen) * 0.05)
        self.norm_out = nn.Parameter(torch.ones(c.d_model))
        self.blocks = nn.ModuleList(_Block(c, gen, i == 0) for i in range(c.n_layers))
        periods = np.logspace(math.log10(c.p_min), math.log10(c.p_max), c.F_pe, dtype=np.float32)
        rng = np.random.default_rng(12345)
        matrix = rng.standard_normal((c.d_model, 2 * c.F_pe)).astype(np.float32)
        lift = np.linalg.qr(matrix)[0] * math.sqrt(c.d_model / (2 * c.F_pe))
        self.register_buffer("periods", torch.from_numpy(periods), persistent=False)
        self.register_buffer("lift", torch.from_numpy(lift.astype(np.float32)), persistent=False)

    def _run(self, tokens, delta, prompt, state, position, hard):
        batch, length = tokens.shape
        if not length or not 0 <= prompt <= length:
            raise ValueError("Expected a nonempty input and 0 <= prompt <= length")
        pos = torch.arange(length, device=tokens.device, dtype=torch.float64)[None] + position
        if delta is not None:
            pos = pos + delta.to(device=tokens.device, dtype=torch.float64).view(batch, 1)
        periods = self.periods.double()
        phase = (2 * math.pi * (pos[..., None].remainder(periods) / periods)).float()
        code = torch.cat((phase.sin(), phase.cos()), dim=-1) @ self.lift.t()
        h = self.emb_w[tokens] * math.sqrt(self.cfg.d_model) + code
        ref, minima = None, []
        for layer, block in enumerate(self.blocks):
            prior = None if state is None else state[layer]
            h, ref, g = block(h, ref, prompt, prior, hard)
            minima.append(g)
        return h, minima

    def _logits(self, h):
        return (_rms(h, self.cfg.rms_eps) * self.norm_out) @ self.emb_w.t()

    def forward(self, tokens, *, delta=None, prompt=0, hard=False):
        """Score all prefixes with cummin even in eval mode. For generation use prefill.

        With prompt > 0, reduce the prompt once and scan only the supplied suffix.
        The first returned logit is at index prompt - 1.
        """
        h, _ = self._run(tokens, delta, prompt, None, 0, hard)
        return self._logits(h[:, max(0, prompt - 1):])

    @torch.no_grad()
    def prefill(self, tokens, *, delta=None, hard=False):
        """One global reduction per layer, zero prefix scans. Return logits and minima."""
        h, minima = self._run(tokens, delta, tokens.size(1), None, 0, hard)
        return self._logits(h[:, -1]), torch.stack(minima)

    @torch.no_grad()
    def decode_step(self, token, position: int, state, *, delta=None, hard=False):
        """Update cached minima with one token per batch item, without a prefix scan."""
        if token.ndim != 1 or state.shape != (self.cfg.n_layers, token.size(0), self.cfg.K):
            raise ValueError("Expected token [batch] and state [layers,batch,K]")
        h, minima = self._run(token[:, None], delta, 0, state, position, hard)
        return self._logits(h[:, 0]), torch.stack(minima)


def alignment_loss(model: Strider, tokens: Tensor, targets: Tensor, prompt: int, *, delta=None):
    """Section 9.4. Targets are the input stream shifted one token ahead."""
    if not 0 < prompt < tokens.size(1):
        raise ValueError("The prompt must leave at least one suffix input")
    teacher = model(tokens, delta=delta)
    student = model(tokens, prompt=prompt, delta=delta)[:, 1:]
    ce = F.cross_entropy(teacher.transpose(1, 2), targets)
    suffix = F.cross_entropy(student.transpose(1, 2), targets[:, prompt:])
    log_t = teacher.detach()[:, prompt:].log_softmax(-1)
    kl = (log_t.exp() * (log_t - student.log_softmax(-1))).sum(-1).mean()
    return 0.5 * (ce + suffix + kl)

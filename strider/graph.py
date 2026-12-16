"""Two independently conditioned shortcut matrices for observed graphs."""
import math
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .readout import readout


class _Basis(nn.Module):
    def __init__(self, nodes: int, zones: int, bases: int, rank: int):
        super().__init__()
        self.cond_net = nn.Sequential(nn.Linear(zones, 64), nn.SiLU(), nn.Linear(64, bases))
        self.U = nn.Parameter(torch.randn(bases, nodes, rank) * 0.12)
        self.V = nn.Parameter(torch.randn(bases, rank, nodes) * 0.12)

    def forward(self, conditions: Tensor) -> Tensor:
        return torch.einsum("bm,mij->bij", self.cond_net(conditions), self.U @ self.V)


class GraphShortcuts(nn.Module):
    """Section 5, two distinct tables. Each batch item specifies one edge-cost regime."""

    def __init__(self, nodes: int, zones: int, bases=16, rank=24, init_cost=15.0):
        super().__init__()
        self.T1_base = nn.Parameter(torch.full((nodes, nodes), float(init_cost)))
        self.T2_base = nn.Parameter(torch.full((nodes, nodes), float(init_cost)))
        self.b1 = _Basis(nodes, zones, bases, rank)
        self.b2 = _Basis(nodes, zones, bases, rank)
        self.log_tau1 = nn.Parameter(torch.tensor(math.log(0.20)))
        self.log_tau2 = nn.Parameter(torch.tensor(math.log(0.12)))
        self.register_buffer("diagonal", torch.eye(nodes, dtype=torch.bool), persistent=False)

    def tables(self, conditions: Tensor) -> tuple[Tensor, Tensor]:
        """Construct the two [batch, nodes, nodes] tables once per configuration."""
        first = F.softplus(self.T1_base + self.b1(conditions)).masked_fill(self.diagonal, 0)
        second = F.softplus(self.T2_base + self.b2(conditions)).masked_fill(self.diagonal, 0)
        return first, second

    def query(self, boundary: Tensor, tables: tuple[Tensor, Tensor]) -> Tensor:
        """Reuse tables across queries, e.g. boundary with shape [queries, batch, nodes]."""
        t1, t2 = tables
        hidden = readout(boundary, t1, self.log_tau1.exp().clamp(0.01, 1.5))
        return readout(hidden, t2, self.log_tau2.exp().clamp(0.01, 1.5))

    def forward(self, boundary: Tensor, conditions: Tensor) -> Tensor:
        return self.query(boundary, self.tables(conditions))

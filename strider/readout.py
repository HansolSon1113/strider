"""A boundary query over a directed shortcut matrix."""
import torch
from torch import Tensor


def readout(boundary: Tensor, table: Tensor, tau: Tensor | float | None = None) -> Tensor:
    """Reduce the source axis i of d[..., i] + T[..., i, j].

    Leading dimensions broadcast. Pass a positive scalar temperature or a
    tensor broadcastable to the leading dimensions. None selects the hard min.
    """
    costs = boundary.unsqueeze(-1) + table
    if tau is None:
        return costs.amin(dim=-2)
    if isinstance(tau, (float, int)) and tau <= 0:
        raise ValueError("Temperature must be positive. Use None for a hard minimum.")
    scale = torch.as_tensor(tau, device=costs.device, dtype=costs.dtype)[..., None]
    return -scale * torch.logsumexp(-costs / scale.unsqueeze(-1), dim=-2)

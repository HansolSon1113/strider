# Reference guide

## Two domains, one reduction

The entry in row i and column j represents the cost of reaching j from i. For each destination, add the boundary cost of each source and compute the hard minimum or its temperature-smoothed counterpart.

```python
from strider import readout
import torch

table = torch.tensor([[0., 2., 3., 6.],
                      [8., 0., 1., 4.],
                      [7., 9., 0., 3.],
                      [4., 6., 7., 0.]])
starts = torch.tensor([0., torch.inf, 2., torch.inf])
assert readout(starts, table).tolist() == [0., 2., 2., 5.]
```

The soft readout is the negative temperature times the log of the sum of exponentiated negative scaled costs. Pass a positive `tau` to enable it. Keep at least one finite candidate in each queried column. For training with learnable temperature, use a sufficiently large finite cost to mask unused starts.

- **Graph (Sections 3–5).** Each of two independent generators uses a static square matrix and a learned mixture of low-rank products. The graph scaling experiment fixes the diagonal to zero. Call `model.tables(conditions)` once and pass the result to `model.query(boundary, tables)` for each new set of starts. With 128 nodes, 12 zones, 16 bases and rank 24, the model has 233,122 parameters.
- **Sequence (Sections 7–9).** Each layer mixes 48 rank-two products per channel in the 34M model. A single minimum over the two matrix axes sets the origin per channel. Starting costs are centered over source nodes. The first channel of layer zero uses a learned constant boundary. Its normalized arrivals feed the other eleven layers with four interleaved gains of 0, 0.35, 1 and 3.

## Execution and indexing

Token IDs are integer tensors of shape `[B,L]`. The optional `delta` is an offset tensor of shape `[B]`. It defaults to zero. The PG-19 training runs sampled offsets from zero through `64*L-1` and kept the maximum period at 512. Keep the same offset across a prompt and all its decoding steps.

| Call | Returned logits | Time-axis operation per layer | Prefix scans per layer |
| --- | --- | --- | --- |
| `model(x)` | `[B,L,V]` | `cummin` over all causal prefixes | 1 |
| `model(x, prompt=P)` with `0 < P < L` | `[B,L-P+1,V]` | One prompt minimum and `cummin` over the supplied suffix | 1 |
| `model.prefill(x)` | `[B,V]` and state | One global `amin` over the prompt | 0 |
| `model.decode_step(token, t, state)` | `[B,V]` and updated state | Elementwise `minimum` of the prior minima and the current proposal | 0 |

The call selects the execution path. Calling `model.eval()` or disabling gradients still leaves `model(x)` in all-prefix scoring mode. With `prompt=L` the suffix is empty and the forward pass reduces the prompt once. The time-axis counts above exclude minima over latent nodes and matrix entries.

The default forward pass shares prefix minima to supervise every position. Global prefill makes the first-layer reference constant within the prompt. This changes upper-layer costs relative to causal prefix scoring. The exact equivalence tested here is between prompt-conditioned suffix scoring and decoding from the **same** prompt. The first decoding input is at position P. The final prompt logit at P-1 predicts that input.

The state stores uncentered minima. Allocate a fresh state for every new prompt. Keep model weights, device and batch order fixed throughout a continuation. Use `hard=True` consistently across calls to replace the soft node readout with exact source selection.

## Training objective

```python
import torch
from strider import Strider, StriderConfig, alignment_loss

model = Strider(StriderConfig.tiny())
stream = torch.randint(0, 256, (2, 33))
x, y = stream[:, :-1], stream[:, 1:]
delta = torch.randint(64 * x.size(1), (x.size(0),))
loss = alignment_loss(model, x, y, prompt=16, delta=delta)
loss.backward()
```

The teacher contributes causal cross-entropy on every target. The student contributes cross-entropy and a teacher-to-student KL divergence on indices P through L-1. The KL term detaches the teacher distribution. The prompt's final prediction is excluded from the student objective. The two parts have equal weight.

For tied prompt minima, the first minimizing position receives the gradient. For ties in the global matrix minimum, the training kernel selects the smallest destination index and then the smallest source index. The reference follows both conventions.

## Resource use and validation

The first inference call computes the products of the low-rank factors and caches them on the model. All sequences reuse these products while each context supplies its own mixing coefficients. At 34M the FP32 products occupy 13.5 MiB shared across the batch, in addition to 18 KiB of context per sequence. The cache is excluded from `state_dict()`. Loading weights or returning to training clears it. Gradient-enabled calls compute the products directly so both factors receive gradients.

The reference builds explicit tensors with axes `[batch, context, channel, source, destination]`. During training a single FP32 tensor of this shape at batch one and length 8,192 occupies 192 MiB for the 34M model. Several such tensors can be live at once. For the prompt path the matrix is shared, while the local cost comparisons still cover each token. Start with the tiny configuration or short sequences.

The parameter names, initialization order and FP32 operations follow the research implementation. For release validation, both implementations were run on CPU at seed 42, with two 12-token inputs, a six-token prompt, distinct offsets and nonzero reference projections. Maximum absolute logit differences across causal, suffix, prefill and incremental paths were below 0.000006 for soft and hard selection. The test suite separately checks these API contracts using synthetic inputs. These checks concern numerical behavior at short lengths. The paper's hardware timings used optimized GPU kernels.

# Strider

**Amortized Emulation of Dijkstra Shortcut Cost Matrices and Parallel Linear-Time Sequence Modeling**

[![Strider preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25368552.svg)](https://doi.org/10.5281/zenodo.25368552)

[Read the preprint](https://zenodo.org/records/25368552) · [Download PDF](https://zenodo.org/records/25368552/files/Strider.pdf)

[Hansol Son](https://orcid.org/0009-0002-3707-3783) · [Reference guide](docs/reference.md) · [Measurements](results/README.md) · [Citation](CITATION.cff) · [Apache-2.0](LICENSE)

**Dijkstra emulation.** The [graph predictor](strider/graph.py) learns directed shortcut cost matrices from final distances alone. For each set of edge costs on a fixed graph, it builds the matrices once and reuses them across queries. Each readout takes a soft minimum over the cost of entering at each source plus the shortcut cost to the destination.

**Sequence modeling.** Strider applies the same minimum-cost readout to latent nodes. Each token proposes costs from its content and position. A single minimum over prompt positions per layer determines the shortcut matrices, and one fixed vector per layer carries the context into generation.

## Quick start

Use Python 3.10 or later. From a fresh checkout, run these commands in a virtual environment.

```bash
python -m pip install -e .
python -m examples.graph
python -m examples.sequence
python -m unittest discover -s tests -v
```

Both examples run on CPU using synthetic data.

- [Graph example](examples/graph.py) reproduces Figure 2. Adding C as a second start with entry cost 2 lowers the cost of reaching D from 6 to 5. The example then trains a two-stage predictor and identifies C by differentiating the predicted cost at D.
- [Sequence example](examples/sequence.py) trains a small byte model, aligns its suffix predictions and continues a repeated pattern.

## Prefill and decode

**Use `prefill()` and `decode_step()` for generation.** Each layer reduces the complete prompt once, then compares one new proposal with the stored minima at each decoding step. Both calls use zero prefix scans. The default `model(x)` scores every causal prefix with `cummin`, including in evaluation mode.

```python
import torch
from strider import Strider, StriderConfig

model = Strider(StriderConfig.tiny()).eval()
prompt = torch.tensor([list(b"shortcut")])
logits, state = model.prefill(prompt)

for position in range(prompt.size(1), prompt.size(1) + 4):
    token = logits.argmax(dim=-1)
    logits, state = model.decode_step(token, position, state)
```

This snippet demonstrates the API with random weights. Use `Strider()` for the paper's 33,818,576-parameter configuration. Its FP32 state has shape `[12, batch, 384]` and occupies **18 KiB per sequence**. The expanded basis matrices occupy 13.5 MiB shared by all sequences. Weights and temporary tensors use additional memory.

| Task | Entry point |
| --- | --- |
| Query a cost matrix | [readout](strider/readout.py) |
| Learn two directed graph matrices | [GraphShortcuts](strider/graph.py) |
| Train on all causal prefixes | [Strider.forward](strider/model.py) |
| Align a prompt and its continuation | [alignment_loss](strider/model.py) |
| Check correctness | [CPU tests](tests/test_strider.py) |

## Paper results

### Dijkstra emulation

In the 128-node within-group evaluation ([Table 2](https://zenodo.org/records/25368552)), gradients of predicted distances with respect to entry costs identified the winning source for **98.85%** of destinations reached by at least one edge. Combining predicted distances with observed incoming edges recovered the immediate predecessor for **95.84%** of those destinations.

### Sequence modeling

![Training and prefill speed relative to the 34M Transformer on one Tesla T4](docs/speed.png)

At 8,192 tokens, the 34M Strider implementation achieved 1.29x training throughput and 1.65x batch-one prefill speed relative to a 34M sinusoidal Transformer on a single Tesla T4. Mean PG-19 test cross-entropy was 3.6024 and 3.2967 nats/token, respectively. The [training curves and timing data](results/README.md) show how these comparisons change with length.

## Release scope

This repository provides a portable FP32 PyTorch reference for the graph predictor and the long-context Strider architecture. It includes the objective and operations for causal training, prompt alignment, prefill and decoding. It also includes the measurement records used for the plots. The full PG-19 corpus, tokenizer, pretrained weights, optimized GPU kernels and distributed training infrastructure are outside this release. Use short inputs for CPU experiments. The [reference guide](docs/reference.md) explains the memory cost.

## Citation and license

If you use Strider in research, please cite the [preprint](https://doi.org/10.5281/zenodo.25368552).

> Son, H. (2026). *Strider: Amortized Emulation of Dijkstra Shortcut Cost Matrices and Parallel Linear-Time Sequence Modeling* (v1) [Preprint]. Zenodo. [https://doi.org/10.5281/zenodo.25368552](https://doi.org/10.5281/zenodo.25368552)

[CITATION.cff](CITATION.cff) includes the software metadata and the preferred paper citation.

Copyright 2026 Hansol Son. The software is distributed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE).

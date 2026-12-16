# Recorded measurements

The CSV files contain logged scalars from the paper's 34M comparison. They contain no book text or model weights.

| File | Contents |
| --- | --- |
| [t4_speed.csv](t4_speed.csv) | Single Tesla T4 training rates and prefill latencies at four lengths, Figure 8 |
| [pg19_training.csv](pg19_training.csv) | 737 training loss records for two models, two seeds and three context lengths, Figure 9 |

Both runs used FP16 and compiled PyTorch execution on T4 without activation checkpointing. Training throughput uses 65,536 tokens per optimizer update in the timing benchmark. Prefill uses one prompt. Training ratios divide Strider throughput by Transformer throughput. Prefill ratios divide Transformer latency by Strider latency. The 16,384-token measurement is a systems benchmark beyond the final training length.

![Training loss by seed and context length](../docs/training.png)

The training records use nats per token. Stage steps restart at each context length. The cumulative token count includes earlier stages. Training used 1,525 updates of 32,768 tokens at length 1,024, then 762 and 4,577 updates of 65,536 tokens at lengths 4,096 and 8,192, respectively. Both seeds reached 399,867,904 tokens per model. Missing log intervals are left open. The plotting code separates points when the gap exceeds 1.5 times the median interval for that series.

## Redraw the figures

From the repository root, run the following commands.

```bash
python -m pip install -e '.[plots]'
python -m examples.plot_results
```

The PNGs in `outputs/` use the recorded values. The script performs no training or hardware benchmarking.

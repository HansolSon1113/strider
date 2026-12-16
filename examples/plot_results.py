"""Plot the recorded measurements for Figures 8 and 9 without downloading data."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import csv

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = Path("outputs")
TEAL, BLUE = "#00766d", "#3454b4"


def rows(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def style(ax):
    ax.grid(axis="y", color="#dee6eb", lw=0.8)
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)


def speed():
    data = rows("t4_speed.csv")
    fig, ax = plt.subplots(figsize=(8, 3.7), layout="constrained")
    style(ax)
    ax.axhline(1, color="#526574", lw=1, ls=":")
    x = list(range(len(data)))
    for field, label, color, marker, shift in [
            ("training_ratio", "Training", BLUE, "o", -0.20),
            ("prefill_ratio", "Prefill, batch 1", TEAL, "s", 0.13)]:
        y = [float(row[field]) for row in data]
        ax.plot(x, y, marker=marker, color=color, label=label, lw=2)
        for i, value in enumerate(y):
            ax.text(i, value + shift, f"{value:.2f}x", ha="center", va="center", color=color,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.55))
    ax.set_xticks(x, [f"{int(row['tokens']):,}" for row in data])
    ax.set(xlabel="Context length in tokens", ylabel="Strider / Transformer speed",
           ylim=(0, 3), xlim=(-0.22, len(data) - 0.78))
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("34M parameters  /  single Tesla T4  /  FP16", loc="left")
    fig.savefig(OUT / "speed.png", dpi=180)
    plt.close(fig)


def training():
    groups = defaultdict(list)
    for row in rows("pg19_training.csv"):
        group = row["model"], int(row["seed"]), int(row["context_tokens"])
        groups[group].append((int(row["stage_step"]), int(row["cumulative_tokens"]) / 1e6,
                              float(row["training_loss_nats_per_token"])))
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharey="col", sharex="col")
    for i, seed in enumerate((42, 137)):
        for j, length in enumerate((1024, 4096, 8192)):
            ax = axes[i, j]
            style(ax)
            for model, color, line in [("Strider", TEAL, "-"), ("Transformer", BLUE, "--")]:
                points = sorted(groups[model, seed, length])
                interval = median(b[0] - a[0] for a, b in zip(points, points[1:]))
                x, y = [], []
                for k, (step, tokens, loss) in enumerate(points):
                    if k and step - points[k - 1][0] > 1.5 * interval:
                        x.append(float("nan"))
                        y.append(float("nan"))
                    x.append(tokens)
                    y.append(loss)
                ax.plot(x, y, color=color, linestyle=line, linewidth=1.3, label=model)
            if i == 0:
                ax.set_title(f"Context {length:,}")
            if j == 0:
                ax.set_ylabel(f"Seed {seed}")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2)
    fig.supylabel("PG-19 cross-entropy (nats/token)")
    fig.supxlabel("Cumulative training tokens (millions)")
    fig.tight_layout(rect=(0.02, 0.025, 1, 0.93))
    fig.savefig(OUT / "training.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    speed()
    training()

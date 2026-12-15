"""Regenerate both figures and Markdown tables from benchmark CSVs."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("benchmarks/results")
COLORS = {
    "Flat": "#334155",
    "IVF": "#008573",
    "HNSW": "#3565d8",
    "hnswlib": "#cd6038",
    "FAISS": "#8c54ac",
}


def render():
    table = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    bars, bar_axes = plt.subplots(1, 2, figsize=(12, 5.3), layout="constrained")
    for ax, bar, dataset, title in zip(
        axes, bar_axes, ["sift", "glove"], ["SIFT  •  squared L2", "GloVe  •  cosine"]
    ):
        table.extend(
            [
                "",
                f"### {title}",
                "",
                "|Index|Effort|Recall@10|QPS|p50 ms|p95 ms|Build s|Peak MiB|",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        labels = []
        rates = []
        colors = []
        for name, color in COLORS.items():
            with (ROOT / f"{dataset}-{name}.csv").open() as f:
                rows = list(csv.DictReader(f))
            ax.plot(
                [float(r["p50_ms"]) for r in rows],
                [float(r["recall10"]) for r in rows],
                marker="o",
                color=color,
                label=name,
            )
            for r in rows:
                labels.append(name + (" " + r["effort"] if r["effort"] != "0" else ""))
                rates.append(float(r["qps"]))
                colors.append(color)
                table.append(
                    "|"
                    + "|".join(
                        r[k]
                        for k in [
                            "index",
                            "effort",
                            "recall10",
                            "qps",
                            "p50_ms",
                            "p95_ms",
                            "build_s",
                            "peak_rss_MiB",
                        ]
                    )
                    + "|"
                )
        bar.barh(labels, rates, color=colors)
        bar.invert_yaxis()
        bar.set(xlabel="Queries per second", title=title)
        ax.set(
            title=title,
            xscale="log",
            ylabel="Recall@10",
            xlabel="Median query time (ms, log scale)",
            ylim=(0.35, 1.05),
        )
        ax.legend(loc="lower left", frameon=False)
        for a in (ax, bar):
            a.spines[["top", "right"]].set_visible(False)
            a.grid(axis="x", alpha=0.19)
    fig.savefig(ROOT / "recall.png", dpi=155)
    bars.savefig(ROOT / "qps.png", dpi=155)
    (ROOT / "tables.md").write_text("\n".join(table) + "\n")


if __name__ == "__main__":
    render()

"""Cross-instance comparison plots per model from results/summary.csv.

Usage (from repo root):
    uv run --project benchmark python results/scripts/plot_comparison.py

Outputs to results/graphs/:
    - peak_rps_by_model.png
    - latency_p50_by_model.png
    - cost_per_1k_by_model.png

Re-run whenever summary.csv gains new rows.
"""

from __future__ import annotations

import csv
import pathlib
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
CSV = REPO / "results" / "summary.csv"
OUT = REPO / "results" / "graphs"
OUT.mkdir(exist_ok=True)

INSTANCE_ORDER = ["g6.xlarge", "g6e.xlarge", "c7i.2xlarge", "c6g.2xlarge"]
INSTANCE_COLOR = {
    "g6.xlarge": "#4C72B0",
    "g6e.xlarge": "#55A868",
    "c7i.2xlarge": "#C44E52",
    "c6g.2xlarge": "#8172B2",
}

METRICS = [
    ("throughput_rps", "Peak throughput (req/s) — higher is better", "peak_rps_by_model.png"),
    ("latency_ms_p50", "p50 latency (ms) — lower is better", "latency_p50_by_model.png"),
    (
        "cost_usd_per_1k_requests",
        "Cost per 1,000 decisions ($) — lower is better",
        "cost_per_1k_by_model.png",
    ),
]


def short_model(model: str) -> str:
    return model.rsplit("/", 1)[-1].replace("strands-decider-", "")


def load_rows() -> list[dict]:
    with CSV.open() as f:
        return list(csv.DictReader(f))


def plot(rows: list[dict], metric: str, title: str, out: str) -> None:
    # group: model -> instance -> value
    by_model: dict[str, dict[str, float]] = defaultdict(dict)
    for r in rows:
        if not r.get(metric):
            continue
        try:
            by_model[short_model(r["model"])][r["instance_type"]] = float(r[metric])
        except ValueError:
            continue
    if not by_model:
        print(f"[skip] no data for {metric}")
        return

    models = sorted(by_model.keys())
    n_models = len(models)
    n_inst = len(INSTANCE_ORDER)
    x = np.arange(n_models)
    bar_w = 0.8 / n_inst

    fig, ax = plt.subplots(figsize=(max(6, 1.6 * n_models + 3), 4.5))
    for i, inst in enumerate(INSTANCE_ORDER):
        offset = (i - (n_inst - 1) / 2) * bar_w
        labeled = False
        for xi, m in zip(x + offset, models, strict=True):
            v = by_model[m].get(inst, 0.0)
            if v > 0:
                ax.bar(xi, v, bar_w, color=INSTANCE_COLOR[inst], label=None if labeled else inst)
                labeled = True
                ax.text(xi, v, f"{v:.3g}", ha="center", va="bottom", fontsize=8)
            else:
                ax.text(
                    xi,
                    0,
                    "pending",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color="#888",
                    style="italic",
                )

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=0, fontsize=9)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel(title.split("—")[0].strip())
    ax.legend(loc="best", fontsize=8, title="Instance")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    out_path = OUT / out
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] {out_path.relative_to(REPO)}")


def main() -> None:
    rows = load_rows()
    print(f"Rows in summary.csv: {len(rows)}")
    for m, t, o in METRICS:
        plot(rows, m, t, o)


if __name__ == "__main__":
    main()

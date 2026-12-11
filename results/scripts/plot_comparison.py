"""Cross-instance comparison plots per model from results/summary.csv.

Usage (from repo root):
    uv run --project benchmark python results/scripts/plot_comparison.py

Outputs to results/graphs/:
    - comparison.png              (combined 3-panel: all models, all instances)
    - comparison-<model>.png      (per-model 3-panel: one bar per instance)
    - peak_rps_by_model.png       (individual metric, all models)
    - latency_p50_by_model.png
    - cost_per_1k_by_model.png

Re-run whenever summary.csv gains new rows.
"""

from __future__ import annotations

import csv
import json
import pathlib
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, MultipleLocator, ScalarFormatter

REPO = pathlib.Path(__file__).resolve().parents[2]
CSV = REPO / "results" / "summary.csv"
OUT = REPO / "results" / "graphs"
OUT.mkdir(exist_ok=True)

INSTANCE_ORDER = ["g6.xlarge", "g6e.xlarge", "g6.48xlarge", "c7i.2xlarge", "c6g.2xlarge"]
INSTANCE_COLOR = {
    "g6.xlarge": "#4C72B0",
    "g6e.xlarge": "#55A868",
    "g6.48xlarge": "#DD8452",
    "c7i.2xlarge": "#C44E52",
    "c6g.2xlarge": "#8172B2",
}

METRICS = [
    ("throughput_rps", "Peak throughput (req/s)\nhigher is better", "peak_rps_by_model.png"),
    (
        "latency_ms_p50",
        "p50 latency at concurrency 1 (ms)\nlower is better",
        "latency_p50_by_model.png",
    ),
    (
        "cost_usd_per_1k_requests",
        "Cost per 1,000 decisions ($)\nlower is better",
        "cost_per_1k_by_model.png",
    ),
]


def _plain_log_ticks(ax) -> None:
    """Show log-scaled y-axis ticks as whole numbers, with fewer total ticks."""
    fmt = ScalarFormatter()
    fmt.set_scientific(False)
    fmt.set_useOffset(False)
    # Major ticks at 1, 10, 100, 1000, ... — cuts clutter vs. the default 1,2,3,...
    ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,), numticks=6))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=(2.0, 5.0), numticks=12))
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.set_minor_formatter(fmt)


def _bar_label(v: float) -> str:
    """Plain-number formatting for value-on-bar labels (never scientific)."""
    if v == 0:
        return "0"
    if abs(v) >= 100:
        return f"{v:.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    if abs(v) >= 1:
        return f"{v:.2f}"
    return f"{v:.3f}"


_MODEL_SIZE_RE = re.compile(r"strands-decider-([A-Za-z0-9]+)", re.IGNORECASE)
_SIZE_PARAM_BILLIONS = {
    "e2b": 2.0,
    "e4b": 4.0,
    "12b": 12.0,
    "26b": 26.0,
    "26b-a4b": 26.0,
    "31b": 31.0,
    "2b": 2.0,  # legacy v1 qwen rows, if any
}


def short_model(model: str) -> str:
    """Return just the size label, e.g. 'e2b', '31b', '26b'."""
    m = _MODEL_SIZE_RE.search(model)
    if not m:
        return model.rsplit("/", 1)[-1]
    size = m.group(1).lower()
    # Collapse "26b-a4b" to "26b" per user request
    return size.split("-")[0]


def _sort_key(label: str) -> tuple[float, str]:
    return (_SIZE_PARAM_BILLIONS.get(label.lower(), 1e9), label)


def sorted_models(models) -> list[str]:
    return sorted(models, key=_sort_key)


def _c1_latency_from_run(run_id: str) -> float | None:
    """Find and return the serial-latency-sweep c=1 p50 for a run by run_id."""
    # Artifact dir shares the run_id name under results/runs/<date>/<run_id>/summary.json
    for p in (REPO / "results" / "runs").rglob("summary.json"):
        if p.parent.name != run_id:
            continue
        try:
            data = json.loads(p.read_text())
        except Exception:
            return None
        hl = data.get("headline") or {}
        ref = hl.get("reference_latency") or {}
        v = ref.get("p50_ms")
        return float(v) if v is not None else None
    return None


def load_rows() -> list[dict]:
    with CSV.open() as f:
        rows = list(csv.DictReader(f))
    # Overwrite latency_ms_p50 with the true c=1 serial-latency p50 when available.
    for r in rows:
        rid = r.get("run_id")
        if not rid:
            continue
        c1 = _c1_latency_from_run(rid)
        if c1 is not None:
            r["latency_ms_p50"] = str(c1)
    return rows


def group(rows: list[dict], metric: str) -> dict[str, dict[str, float]]:
    by_model: dict[str, dict[str, float]] = defaultdict(dict)
    for r in rows:
        if not r.get(metric):
            continue
        try:
            by_model[short_model(r["model"])][r["instance_type"]] = float(r[metric])
        except ValueError:
            continue
    return by_model


def draw_panel(ax, by_model: dict[str, dict[str, float]], title: str, log: bool = False) -> None:
    if not by_model:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes, color="#888")
        ax.set_title(title, fontsize=11)
        return

    models = sorted_models(by_model.keys())
    n_models = len(models)
    n_inst = len(INSTANCE_ORDER)
    x = np.arange(n_models)
    bar_w = 0.8 / n_inst

    for i, inst in enumerate(INSTANCE_ORDER):
        offset = (i - (n_inst - 1) / 2) * bar_w
        labeled = False
        for xi, m in zip(x + offset, models, strict=True):
            v = by_model[m].get(inst, 0.0)
            if v > 0:
                ax.bar(xi, v, bar_w, color=INSTANCE_COLOR[inst], label=None if labeled else inst)
                labeled = True
                ax.text(xi, v, _bar_label(v), ha="center", va="bottom", fontsize=7)
            else:
                ax.text(
                    xi,
                    0,
                    "pending",
                    ha="center",
                    va="bottom",
                    fontsize=6,
                    color="#888",
                    style="italic",
                )

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=0, fontsize=8)
    ax.set_title(title, fontsize=10)
    if log:
        ax.set_yscale("log")
        _plain_log_ticks(ax)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)


def plot_single(rows: list[dict], metric: str, title: str, out: str) -> None:
    by_model = group(rows, metric)
    if not by_model:
        print(f"[skip] no data for {metric}")
        return
    n_models = len(by_model)
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * n_models + 3), 4.5))
    draw_panel(ax, by_model, title)
    ax.set_ylabel(title.split("\n")[0])
    ax.legend(loc="best", fontsize=8, title="Instance")
    fig.tight_layout()
    out_path = OUT / out
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] {out_path.relative_to(REPO)}")


def plot_combined(rows: list[dict]) -> None:
    groups = [(group(rows, m), m, t) for m, t, _ in METRICS]
    n_models = max((len(g) for g, _, _ in groups), default=1)
    fig, axes = plt.subplots(1, 3, figsize=(max(14, 3.2 * n_models + 6), 5))
    for ax, (by_model, metric, title) in zip(axes, groups, strict=True):
        # Latency and cost benefit most from log scale when CPU rows dwarf GPU
        log = metric in {"latency_ms_p50", "cost_usd_per_1k_requests"}
        draw_panel(ax, by_model, title, log=log)
    # Shared legend from the first axes that has entries
    handles, labels = [], []
    for ax in axes:
        h, lbl = ax.get_legend_handles_labels()
        if h:
            handles, labels = h, lbl
            break
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=len(labels),
            fontsize=9,
            title="Instance",
            frameon=False,
        )
    fig.suptitle("strands-decider — per-model comparison across instances", fontsize=12, y=1.07)
    fig.tight_layout()
    out_path = OUT / "comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] {out_path.relative_to(REPO)}")


def plot_per_model(rows: list[dict]) -> None:
    """One image per model: 3 panels (RPS, p50, $/1k) with instances on x-axis."""
    all_models: set[str] = set()
    for r in rows:
        if r.get("model"):
            all_models.add(short_model(r["model"]))

    for model in sorted_models(all_models):
        model_rows = [r for r in rows if short_model(r.get("model", "")) == model]
        values_by_metric: dict[str, dict[str, float]] = {}
        for metric, _, _ in METRICS:
            v: dict[str, float] = {}
            for r in model_rows:
                if not r.get(metric):
                    continue
                try:
                    v[r["instance_type"]] = float(r[metric])
                except ValueError:
                    continue
            values_by_metric[metric] = v

        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
        for ax, (metric, title, _) in zip(axes, METRICS, strict=True):
            vals = values_by_metric[metric]
            xs = np.arange(len(INSTANCE_ORDER))
            for i, inst in enumerate(INSTANCE_ORDER):
                v = vals.get(inst, 0.0)
                if v > 0:
                    ax.bar(i, v, 0.7, color=INSTANCE_COLOR[inst])
                    ax.text(i, v, _bar_label(v), ha="center", va="bottom", fontsize=8)
                else:
                    ax.bar(i, 0, 0.7, color=INSTANCE_COLOR[inst])
                    ax.text(
                        i,
                        0,
                        "pending",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        color="#888",
                        style="italic",
                    )
            ax.set_xticks(xs)
            ax.set_xticklabels(INSTANCE_ORDER, rotation=20, fontsize=8, ha="right")
            ax.set_title(title, fontsize=10)
            if metric in {"latency_ms_p50", "cost_usd_per_1k_requests"} and any(
                v > 0 for v in vals.values()
            ):
                ax.set_yscale("log")
                _plain_log_ticks(ax)
            ax.grid(axis="y", alpha=0.3)
            ax.set_axisbelow(True)

        fig.suptitle(f"strands-decider — {model}", fontsize=12)
        fig.tight_layout()
        out_path = OUT / f"comparison-{model}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[ok] {out_path.relative_to(REPO)}")


def plot_instance_scaling(rows: list[dict], instance_type: str) -> None:
    """3-panel chart for ONE instance type across all its models, size-ordered."""
    inst_rows = [r for r in rows if r.get("instance_type") == instance_type]
    if not inst_rows:
        print(f"[skip] no rows for {instance_type}")
        return
    models_present: dict[str, dict[str, float]] = {}
    for r in inst_rows:
        label = short_model(r.get("model", ""))
        if not label:
            continue
        models_present.setdefault(label, {})
        for metric, _, _ in METRICS:
            try:
                models_present[label][metric] = float(r[metric])
            except (TypeError, ValueError):
                pass
    models = sorted_models(models_present.keys())

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    xs = np.arange(len(models))
    color = INSTANCE_COLOR.get(instance_type, "#4C72B0")
    for ax, (metric, title, _) in zip(axes, METRICS, strict=True):
        for i, m in enumerate(models):
            v = models_present[m].get(metric, 0.0)
            if v > 0:
                ax.bar(i, v, 0.7, color=color)
                ax.text(i, v, _bar_label(v), ha="center", va="bottom", fontsize=8)
            else:
                ax.bar(i, 0, 0.7, color=color)
                ax.text(
                    i, 0, "n/a", ha="center", va="bottom", fontsize=7, color="#888", style="italic"
                )
        ax.set_xticks(xs)
        ax.set_xticklabels(models, rotation=0, fontsize=9)
        ax.set_title(title, fontsize=10)
        has_data = any(models_present[m].get(metric, 0) > 0 for m in models)
        if metric == "latency_ms_p50" and has_data:
            # Linear scale with 500 ms steps per user request
            ax.yaxis.set_major_locator(MultipleLocator(500))
            ax.yaxis.set_minor_locator(MultipleLocator(100))
        elif metric == "cost_usd_per_1k_requests" and has_data:
            ax.set_yscale("log")
            _plain_log_ticks(ax)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

    fig.suptitle(f"strands-decider v2 on {instance_type} — scaling across model sizes", fontsize=12)
    fig.tight_layout()
    slug = instance_type.replace(".", "_")
    out_path = OUT / f"scaling-{slug}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] {out_path.relative_to(REPO)}")


def main() -> None:
    rows = load_rows()
    print(f"Rows in summary.csv: {len(rows)}")
    plot_combined(rows)
    plot_per_model(rows)
    for m, t, o in METRICS:
        plot_single(rows, m, t, o)
    # Per-instance scaling plots — one image per instance
    all_instances = {r.get("instance_type") for r in rows if r.get("instance_type")}
    for inst in sorted(all_instances):
        plot_instance_scaling(rows, inst)


if __name__ == "__main__":
    main()

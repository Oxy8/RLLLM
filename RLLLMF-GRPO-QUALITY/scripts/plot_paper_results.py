#!/usr/bin/env python3
"""Build the paper's compact training figure from saved, verified update histories."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plots"))
from generate_plots import load_model, plotting_modules  # noqa: E402


def runtime_audit(sources, output):
    """Sum each selected lineage update once, rather than a resumed process runtime."""
    phases = []
    for source in sources:
        state = Path(source["state"])
        first, last = source["source_steps"]
        history = json.loads(state.read_text())["log_history"]
        rows = [r for r in history if first <= r.get("step", 0) <= last
                and "step_time" in r]
        expected = set(range(first, last + 1))
        if len(rows) != len(expected) or {r["step"] for r in rows} != expected:
            raise ValueError(f"Incomplete or duplicate update timings in {state}")
        if any(not math.isfinite(r["step_time"]) or r["step_time"] <= 0 for r in rows):
            raise ValueError(f"Invalid update timing in {state}")
        seconds = sum(r["step_time"] for r in rows)
        phases.append({"state": str(state), "state_sha256": hashlib.sha256(
            state.read_bytes()).hexdigest(), "source_steps": [first, last],
            "updates": len(rows), "seconds": seconds, "hours": seconds / 3600})
    seconds = sum(p["seconds"] for p in phases)
    output.write_text(json.dumps({
        "lineage_updates": sum(p["updates"] for p in phases), "phases": phases,
        "seconds": seconds, "hours": seconds / 3600,
        "measure": "Sum of logged step_time for each completed selected update, once",
        "excludes": ["SFT", "paused time", "model loading", "checkpoint save overhead",
                     "optimizer application outside training_step",
                     "abandoned branches and replayed updates", "separate evaluation"],
        "note": "This is update time, not total wall-clock or GPU kernel time.",
    }, indent=2) + "\n")


def main():
    manifest = json.loads((ROOT / "plots/experiments.json").read_text())
    cache, series, sources = {}, {}, {}
    for name in ("childishness-before-sft", "childishness-only-1536",
                 "childishness-quality-2560", "simplicity", "erudition"):
        # Validate against final trainer states, including runs whose plot index is stale.
        model = load_model(manifest[name], ROOT, cache, with_quality_audit=False)
        series[name] = model["history"]
        sources[name] = model["sources"]
    np, plt = plotting_modules(ROOT)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7,
                         "axes.labelsize": 7, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "legend.fontsize": 6})
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 3.0), sharex="col")
    fig.subplots_adjust(left=.065, right=.985, bottom=.13, top=.92, hspace=.34, wspace=.24)
    colors = {"direct": "#788190", "child": "#117d78", "quality": "#b97820",
              "simple": "#117d78", "erudite": "#705398"}

    def plot(ax, name, field, label, color, style="-"):
        history = series[name]
        x = [r["step"] for r in history]
        y = [r[field] for r in history]
        smooth = [np.mean(y[max(0, i - 31):i + 1]) for i in range(len(y))]
        ax.plot(x, smooth, label=label, color=color, linestyle=style, linewidth=1.2)

    for name, label, color in (
        ("childishness-before-sft", "Direto", colors["direct"]),
        ("childishness-only-1536", "Após aprendizado supervisionado", colors["child"]),
        ("childishness-quality-2560", "Após aprendizado supervisionado + Q", colors["quality"]),
    ):
        plot(axes[0, 0], name, "objective_mean", label, color)
        plot(axes[1, 0], name, "entropy", label, color)
    plot(axes[0, 1], "simplicity", "objective_mean", "Simplicidade", colors["simple"])
    plot(axes[0, 1], "simplicity", "quality_mean", "Q (simplicidade)", colors["quality"], "--")
    plot(axes[0, 1], "erudition", "objective_mean", "Erudição", colors["erudite"])
    plot(axes[1, 1], "simplicity", "entropy", "Simplicidade", colors["simple"])
    plot(axes[1, 1], "erudition", "entropy", "Erudição", colors["erudite"])
    for ax, title in zip(axes.flat, ("(a) Fala infantil", "(b) Registros científicos",
                                    "(c) Entropia: fala infantil", "(d) Entropia: SciQ")):
        ax.set_title(title, fontsize=8, loc="left", pad=4)
        ax.grid(alpha=.22, linewidth=.4)
        ax.tick_params(length=2)
    for ax in axes[0]:
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("Nota média")
        ax.legend(loc="upper left" if ax is axes[0, 0] else "lower left",
                  frameon=False, handlelength=1.5, labelspacing=.15)
    for ax in axes[1]:
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Entropia")
        ax.set_xlabel("Atualizações de GRPO")
    axes[1, 0].set_xlim(0, 2560)
    axes[1, 0].set_xticks([0, 512, 1024, 1536, 2048, 2560])
    axes[1, 1].set_xlim(0, 1024)
    axes[1, 1].set_xticks([0, 256, 512, 768, 1024])
    destination = ROOT / "artigo_grpo_overleaf/media/exp2_training.pdf"
    fig.savefig(destination, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    build = ROOT / "artigo_grpo_overleaf/build"
    build.mkdir(exist_ok=True)
    runtime_audit(sources["childishness-quality-2560"], build / "training-runtime.json")
    fields = ["experiment", "step", "objective_mean", "quality_mean", "entropy"]
    rows = [{"experiment": name, **{k: r[k] for k in fields[1:]}}
            for name, history in series.items() for r in history]
    with (build / "figure-data.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (build / "figure-provenance.json").write_text(json.dumps({
        "sources": sources, "smoothing": "trailing 32 updates; partial opening windows",
        "figure_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "note": "Descriptive training measurements; entropy does not identify a cause.",
    }, indent=2) + "\n")
    print(destination)


if __name__ == "__main__":
    main()

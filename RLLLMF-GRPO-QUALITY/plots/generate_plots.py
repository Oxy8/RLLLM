#!/usr/bin/env python3
"""Standardized, offline plots of saved RL histories; never load models or call APIs.

Legacy judge logs are aligned with memory.jsonl's chronological optimizer counters.
Replayed updates and abandoned groups are excluded, then score and token means are
checked against the exact checkpoint history used for each selected lineage.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

COLORS = {"objective": "#0c766b", "quality": "#b06b21", "entropy": "#735b9e",
          "length": "#406797", "visible_length": "#b06b21"}


class IncompleteRun(ValueError):
    """The experiment has no completed final training state yet."""


def read_json(path):
    return json.loads(path.read_text())


def complete_lines(path):
    """Take a bounded read-only snapshot, tolerating only an unfinished final line."""
    with path.open("rb") as stream:
        remaining = os.fstat(stream.fileno()).st_size
        index = 0
        while remaining:
            line = stream.readline(remaining)
            remaining -= len(line)
            index += 1
            try:
                yield index, json.loads(line)
            except json.JSONDecodeError:
                if remaining or line.endswith(b"\n"):
                    raise ValueError(f"Invalid JSON at {path}:{index}") from None


def finite(value, label):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Non-finite or missing {label}")
    return float(value)


def read_groups(run, objective):
    manifest = read_json(run / "run.json")
    training = manifest["settings"]["training"]
    answers = training["micro_batch_size"] * training["gradient_accumulation_steps"]
    generations = training["num_generations"]
    if answers % generations:
        raise ValueError(f"Non-integral groups per update: {run}")
    expected_groups = answers // generations
    groups = []
    for line, row in complete_lines(run / "judge.jsonl"):
        judgments, diagnostics = row["judgments"], row["generation_diagnostics"]
        if (len(judgments) != generations or len(diagnostics) != generations
                or len(row["responses"]) != generations):
            raise ValueError(f"Incomplete group at {run}/judge.jsonl:{line}")
        group_hash = hashlib.sha256(json.dumps(
            [row["instruction"], row["responses"]], ensure_ascii=False
        ).encode()).hexdigest()
        samples = []
        for index, (judgment, info) in enumerate(zip(judgments, diagnostics, strict=True)):
            score = finite(judgment[objective], objective)
            quality = judgment.get("task_quality")
            quality = finite(quality, "quality") if quality is not None else None
            if not 0 <= score <= 1 or quality is not None and not 0 <= quality <= 1:
                raise ValueError(f"Out-of-range judge score: {run}:{line}")
            samples.append({
                "objective_score": score, "task_quality": quality,
                "answer_tokens": finite(info["final_answer_tokens"], "answer length"),
                "judge_answer_tokens": finite(info["judge_answer_tokens"], "judge length"),
                "generated_tokens": finite(info["generated_tokens"], "generation length"),
                "judge_clipped": bool(info["answer_truncated_for_judge"]),
                "generation_limit_hit": bool(info["hit_token_limit"]),
                "source_line": line, "candidate_index": index + 1,
                "group_hash": group_hash,
            })
            if any(samples[-1][key] < 0 for key in
                   ("answer_tokens", "judge_answer_tokens", "generated_tokens")):
                raise ValueError(f"Negative token count: {run}:{line}")
        groups.append({"declared_step": row.get("training_step"), "samples": samples})
    explicit = [g["declared_step"] is not None for g in groups]
    by_step = defaultdict(list)
    if all(explicit):
        for group in groups:
            by_step[group["declared_step"]].append(group)
        alignment = "Explicit training_step fields"
    elif not any(explicit):
        counters = [row["step"] for _, row in complete_lines(run / "memory.jsonl")]
        if len(groups) != len(counters) * expected_groups:
            raise ValueError(
                f"Legacy groups cannot be aligned safely: {run}; "
                f"{len(groups)} groups, {len(counters)} completed-update markers"
            )
        for index, step in enumerate(counters):
            start = index * expected_groups
            by_step[step].extend(groups[start:start + expected_groups])
        alignment = "Chronological memory.jsonl counters, including restarts"
    else:
        raise ValueError(f"Mixed legacy/explicit step logs need an explicit mapping: {run}")
    return by_step, expected_groups, manifest, alignment


def step_limited_spec(spec, project_root, through_step):
    """Select a saved prefix without requiring the final model to exist."""
    if through_step < 1:
        raise ValueError("The last plotted step must be positive")
    if len(spec["segments"]) != 1 or spec["segments"][0]["offset"] != 0:
        raise ValueError("Step-limited plots require a single-run experiment")
    bounded = copy.deepcopy(spec)
    segment = bounded["segments"][0]
    run = project_root / segment["run"]
    candidates = [run / segment["state"], *run.glob("checkpoint-*/trainer_state.json")]
    available = [(read_json(path)["global_step"], path) for path in candidates if path.is_file()]
    covering = [(step, path) for step, path in available if step >= through_step]
    if not covering:
        raise IncompleteRun(f"No saved trainer history reaches step {through_step}")
    _, state_path = min(covering, key=lambda entry: entry[0])
    segment["state"] = str(state_path.relative_to(run))
    segment["last"] = through_step
    bounded["expected_steps"] = through_step
    return bounded


def load_model(spec, project_root, source_cache, with_quality_audit=True, through_step=None):
    if through_step is not None:
        spec = step_limited_spec(spec, project_root, through_step)
    terminal = project_root / spec["segments"][-1]["run"]
    state_path = terminal / spec["segments"][-1]["state"]
    if not state_path.is_file():
        raise IncompleteRun("No saved trainer state")
    terminal_state = read_json(state_path)
    if through_step is None:
        if not any((terminal / "final").glob("*.safetensors")):
            raise IncompleteRun("No completed final model and trainer state")
        if terminal_state["global_step"] != terminal_state["max_steps"]:
            raise IncompleteRun("Saved trainer state has not reached its target")
    history, points, provenance = [], [], []
    for segment in spec["segments"]:
        run = (project_root / segment["run"]).resolve()
        if (run, spec["objective"]) not in source_cache:
            source_cache[run, spec["objective"]] = read_groups(run, spec["objective"])
        by_step, group_count, manifest, alignment = source_cache[run, spec["objective"]]
        saved = read_json(run / segment["state"])
        logs = {r["step"]: r for r in saved["log_history"] if "reward" in r}
        first, last = segment["first"], segment["last"] or saved["global_step"]
        excluded, verified = 0, 0
        for local_step in range(first, last + 1):
            if local_step not in logs or len(by_step[local_step]) < group_count:
                raise ValueError(f"Missing completed history at {run}, step {local_step}")
            available = by_step[local_step]
            selected = available[-group_count:]
            excluded += len(available) - group_count
            values = [dict(s) for g in selected for s in g["samples"]]
            log = logs[local_step]
            objective_mean = statistics.mean(v["objective_score"] for v in values)
            expected = log.get("judge/" + spec["objective"], log["reward"])
            generated_mean = statistics.mean(v["generated_tokens"] for v in values)
            if abs(objective_mean - expected) > 1e-6:
                raise ValueError(f"Score alignment failed at {run}, step {local_step}")
            if abs(generated_mean - log["completions/mean_length"]) > 1e-5:
                raise ValueError(f"Token alignment failed at {run}, step {local_step}")
            qualities = [v["task_quality"] for v in values]
            if segment["quality"]:
                if any(q is None for q in qualities):
                    raise ValueError(f"Missing quality scores at {run}, step {local_step}")
                quality_mean = statistics.mean(qualities)
                if abs(quality_mean - log["judge/task_quality"]) > 1e-6:
                    raise ValueError(f"Quality alignment failed at {run}, step {local_step}")
            else:
                quality_mean = None
                # Do not invent historical quality from later audits or diagnostics.
                for value in values:
                    value["task_quality"] = None
            step = local_step + segment["offset"]
            for value in values:
                value.update({"step": step, "source_run": run.name, "source_step": local_step,
                              "quality_origin": "training" if segment["quality"] else None})
            points.extend(values)
            entropy = log.get("entropy")
            history.append({
                "step": step, "objective_mean": objective_mean, "quality_mean": quality_mean,
                "entropy": finite(entropy, "entropy") if entropy is not None else None,
                "answer_tokens_mean": statistics.mean(v["answer_tokens"] for v in values),
                "judge_answer_tokens_mean": statistics.mean(
                    v["judge_answer_tokens"] for v in values
                ),
                "generated_tokens_mean": generated_mean, "answers": len(values),
                "source_run": run.name, "source_step": local_step,
                "quality_origin": "training" if segment["quality"] else None,
            })
            verified += 1
        provenance.append({
            "run": str(run), "state": str(run / segment["state"]),
            "source_steps": [first, last], "plot_steps": [first + segment["offset"],
                                                         last + segment["offset"]],
            "quality_available": segment["quality"], "alignment": alignment,
            "verified_updates": verified, "excluded_replayed_or_abandoned_groups": excluded,
            "score_name": spec["objective"],
            "model": manifest["settings"]["training"]["model"],
            "judge_answer_token_limit": manifest["settings"]["training"].get("max_answer_tokens"),
            "rubric_sha256": hashlib.sha256((run / "judge-rubric.txt").read_bytes()).hexdigest()
            if (run / "judge-rubric.txt").is_file() else None,
        })
    steps = [r["step"] for r in history]
    if steps != list(range(1, len(history) + 1)):
        raise ValueError(f"Non-continuous or duplicated lineage: {spec['title']}")
    if spec.get("expected_steps") and len(history) != spec["expected_steps"]:
        raise ValueError(f"Wrong lineage length: {spec['title']}")
    model = {"spec": spec, "history": history, "points": points, "sources": provenance}
    if through_step is not None:
        model.update(snapshot_through_step=through_step,
                     training_target=terminal_state["max_steps"])
    if with_quality_audit and spec.get("quality_backfill"):
        apply_quality_backfill(model, project_root / spec["quality_backfill"])
    return model


def apply_quality_backfill(model, path):
    """Add post-hoc quality only; never rewrite actual training scores or rewards."""
    if not path.is_file():
        return
    lookup = {(p["source_run"], p["source_line"], p["candidate_index"]): p
              for p in model["points"]}
    applied = set()
    for _, row in complete_lines(path):
        for index, judgment in enumerate(row["judgments"], 1):
            key = (row["source_run"], row["source_line"], index)
            if key not in lookup:
                raise ValueError(f"Quality audit contains an unexpected source answer: {key}")
            point = lookup[key]
            if point["group_hash"] != row["group_hash"]:
                raise ValueError(f"Quality audit refers to changed question/answer text: {key}")
            if point["quality_origin"] == "training":
                raise ValueError("A retrospective audit cannot replace recorded training quality")
            quality = finite(judgment["task_quality"], "retrospective quality")
            if not 0 <= quality <= 1:
                raise ValueError("Retrospective quality is outside [0, 1]")
            if key in applied:
                raise ValueError(f"Duplicate quality audit answer: {key}")
            point["task_quality"] = quality
            point["quality_origin"] = "retrospective"
            applied.add(key)
    by_step = defaultdict(list)
    for point in model["points"]:
        by_step[point["step"]].append(point)
    for row in model["history"]:
        values = by_step[row["step"]]
        if (row["quality_origin"] != "training"
                and all(p["task_quality"] is not None for p in values)):
            row["quality_mean"] = statistics.mean(p["task_quality"] for p in values)
            row["quality_origin"] = "retrospective"
    model["quality_audit"] = {"file": str(path), "matched_answers": len(applied)}


def rolling(values, window, np):
    average, low, high = [], [], []
    for index, value in enumerate(values):
        if value is None:
            average.append(math.nan)
            low.append(math.nan)
            high.append(math.nan)
            continue
        chunk = [v for v in values[max(0, index + 1 - window):index + 1] if v is not None]
        average.append(statistics.mean(chunk))
        low.append(float(np.quantile(chunk, .1)))
        high.append(float(np.quantile(chunk, .9)))
    return average, low, high


def length_bins(points, field, count, np):
    valid = [p for p in points if p[field] is not None]
    if not valid:
        return []
    lengths = np.array([p["answer_tokens"] for p in valid])
    scores = np.array([p[field] for p in valid])
    edges = np.unique(np.quantile(lengths, np.linspace(0, 1, count + 1)))
    if len(edges) < 2:
        assignments = np.zeros(len(lengths), dtype=int)
    else:
        assignments = np.clip(np.searchsorted(edges, lengths, side="right") - 1, 0,
                              len(edges) - 2)
    result = []
    for index in np.unique(assignments):
        mask = assignments == index
        if mask.sum() < 8:
            continue
        result.append({"mean_tokens": float(lengths[mask].mean()),
                       "mean_score": float(scores[mask].mean()),
                       "score_p10": float(np.quantile(scores[mask], .1)),
                       "score_p90": float(np.quantile(scores[mask], .9)),
                       "answers": int(mask.sum())})
    return result


def plotting_modules(project_root, font_scale=1.0):
    if not math.isfinite(font_scale) or font_scale <= 0:
        raise ValueError("Font scale must be positive and finite")
    try:
        import matplotlib
    except ModuleNotFoundError:
        for path in (project_root / ".cache/plotting",
                     project_root.parent / "RLLLMF-GRPO/.cache/plotting"):
            if (path / "matplotlib").is_dir():
                sys.path.insert(0, str(path))
                break
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/rlllmf-standard-plots-matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10 * font_scale,
        "axes.labelsize": 10 * font_scale, "xtick.labelsize": 10 * font_scale,
        "ytick.labelsize": 10 * font_scale,
        "axes.spines.top": False, "axes.spines.right": False,
        "text.color": "#1e3440", "axes.labelcolor": "#344f5f",
        "xtick.color": "#536977", "ytick.color": "#536977",
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })
    return np, plt


def scaled_font(plt, points):
    return points * plt.rcParams["font.size"] / 10


def base_figure(plt, title, model, footer, panels=1):
    large = plt.rcParams["font.size"] > 10
    doubled = plt.rcParams["font.size"] >= 19
    size = (12.8, 8.0) if doubled else (12.8, 7.4) if large else (12, 6.7)
    fig, axes = plt.subplots(1, panels, figsize=size, squeeze=False)
    fig.subplots_adjust(left=.12 if large else .09, right=.97,
                        bottom=.30 if doubled else .23 if large else .18,
                        top=.70 if doubled and panels > 1 else .77 if large else .79,
                        wspace=.20 if panels == 1 else .25)
    fig.text(.12 if large else .09, .93 if doubled else .94, title,
             fontsize=scaled_font(plt, 19), weight="bold")
    fig.text(.12 if large else .09, .85 if doubled else .87 if large else .885,
             f"{model['spec']['title']} | {len(model['history']):,} RL updates",
             fontsize=scaled_font(plt, 11), color="#536977")
    if doubled:
        lines = []
        for line in footer:
            parts = line.split(" Shading:", 1)
            lines.append(parts[0])
            if len(parts) == 2:
                lines.append("Shading:" + parts[1])
        footer = lines
    for i, line in enumerate(footer):
        y = .07 - i * .045 if doubled else .05 - i * .035
        fig.text(.12 if large else .09, y if large else .055 - i * .035, line,
                 fontsize=scaled_font(plt, 8.7), color="#536977")
    for ax in axes[0]:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e7ecef", linewidth=.8)
        for name in ("left", "bottom"):
            ax.spines[name].set_color("#cbd7dd")
    return fig, list(axes[0])


def step_series(ax, history, field, color, label, window, np):
    steps = [r["step"] for r in history]
    raw = [r[field] for r in history]
    smooth, low, high = rolling(raw, window, np)
    plotted = [math.nan if v is None else v for v in raw]
    ax.fill_between(steps, low, high, color=color, alpha=.10, linewidth=0)
    ax.plot(steps, plotted, color=color, alpha=.22, linewidth=.65)
    ax.plot(steps, smooth, color=color, linewidth=2.5, label=label)


def save_figure(fig, stem, plt, formats=("png", "svg", "pdf")):
    for extension in formats:
        final = stem.with_suffix("." + extension)
        temporary = final.with_name(final.stem + ".tmp." + extension)
        fig.savefig(temporary, dpi=200 if plt.rcParams["font.size"] > 10 else 180,
                    facecolor="white")
        temporary.replace(final)
    plt.close(fig)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render_model(model, output, window, bin_count, limits, np, plt, shared_scales=False,
                 formats=("png", "svg", "pdf"), export_data=True):
    output.mkdir(parents=True, exist_ok=True)
    history, points, spec = model["history"], model["points"], model["spec"]
    label = spec["objective"].capitalize()
    dual = any(r["quality_mean"] is not None for r in history)
    foot = [f"Dark line: {window}-update mean. Faint line: actual values. "
            "Shading: rolling 10th-90th percentile."]
    definitions = [("objective_mean", label + " score", "objective", "objective-score-by-step", 1)]
    if dual:
        definitions.append(("quality_mean", "Task quality", "quality", "quality-by-step", 1))
    if any(r["entropy"] is not None for r in history):
        definitions.append(("entropy", "Recorded token entropy", "entropy", "entropy-by-step",
                            limits["entropy"]))
    definitions.append(("answer_tokens_mean", "Final-answer length (tokens)", "length",
                        "answer-length-by-step", limits["length"]))
    figures = []
    for field, ylabel, color_key, filename, ymax in definitions:
        title = {"objective_mean": label + " versus training step",
                 "quality_mean": "Task quality versus training step",
                 "entropy": "Entropy versus training step",
                 "answer_tokens_mean": "Answer length versus training step"}[field]
        fig, (ax,) = base_figure(plt, title, model, foot)
        step_series(ax, history, field, COLORS[color_key], f"{window}-update mean", window, np)
        ax.set_xlim(0, len(history))
        ax.set_ylim(0, ymax)
        ax.set_xlabel("Training step", labelpad=10)
        ax.set_ylabel(ylabel, labelpad=10)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2,
                  borderaxespad=0, frameon=False, fontsize=scaled_font(plt, 9))
        save_figure(fig, output / filename, plt, formats=formats)
        figures.append(filename)
    if dual:
        fig, (ax,) = base_figure(plt, "Both objectives versus training step", model, foot)
        for field, color, series_label in [("objective_mean", COLORS["objective"], label),
                                           ("quality_mean", COLORS["quality"], "Task quality")]:
            step_series(ax, history, field, color, series_label, window, np)
        ax.set_xlim(0, len(history))
        ax.set_ylim(0, 1)
        ax.set_xlabel("Training step", labelpad=10)
        ax.set_ylabel("Mean score (0-1)", labelpad=10)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2,
                  borderaxespad=0, frameon=False, fontsize=scaled_font(plt, 9))
        save_figure(fig, output / "both-objectives-by-step", plt, formats=formats)
        figures.append("both-objectives-by-step")
    clipped = sum(p["judge_clipped"] for p in points)
    fig, axes = base_figure(
        plt, "Answer length versus scores", model,
        ["Faint points: individual answers. Dark line: binned mean. "
         "Shading: within-bin 10th-90th percentile."], panels=2 if dual else 1,
    )
    bins = []
    fields = [("objective_score", label, COLORS["objective"])]
    if dual:
        fields.append(("task_quality", "Task quality", COLORS["quality"]))
    for ax, (field, series_label, color) in zip(axes, fields, strict=True):
        selected = [p for p in points if p[field] is not None]
        ax.scatter([p["answer_tokens"] for p in selected], [p[field] for p in selected],
                   color=color, alpha=.065, s=6, linewidths=0, rasterized=True)
        binned = length_bins(points, field, bin_count, np)
        if binned:
            x = [r["mean_tokens"] for r in binned]
            ax.fill_between(x, [r["score_p10"] for r in binned],
                            [r["score_p90"] for r in binned], color=color, alpha=.12)
            ax.plot(x, [r["mean_score"] for r in binned], color=color, linewidth=2.5,
                    marker="o", markersize=3)
            bins.extend({"score": field, **row} for row in binned)
        ax.set_xlim(0, limits["answer_tokens"])
        ax.set_ylim(0, 1)
        xlabel = ("Final-answer tokens\n(thinking excluded)"
                  if plt.rcParams["font.size"] >= 19 and dual
                  else "Final-answer tokens (thinking excluded)")
        ax.set_xlabel(xlabel, labelpad=10)
        ax.set_ylabel(series_label + " (0-1)", labelpad=10)
        panel_title = (f"{series_label}\n{len(selected):,} answers"
                       if plt.rcParams["font.size"] >= 19 and dual
                       else f"{series_label} | {len(selected):,} answers")
        ax.set_title(panel_title, fontsize=scaled_font(plt, 11))
    save_figure(fig, output / "answer-length-vs-scores", plt, formats=formats)
    figures.append("answer-length-vs-scores")
    if export_data:
        write_csv(output / "per-step.csv", history)
        write_csv(output / "per-answer.csv", points)
        write_csv(output / "length-score-bins.csv", bins)
    summary = {
        "model": spec["title"], "objective": spec["objective"], "steps": len(history),
        "answers": len(points), "quality_scored_answers": sum(p["task_quality"] is not None
                                                              for p in points),
        "smoothing_window": window, "requested_length_bins": bin_count,
        "axis_limits": limits, "shared_non_score_scales": shared_scales,
        "judge_clipped_answers": clipped,
        "missing_quality_steps": sum(r["quality_mean"] is None for r in history),
        "training_quality_answers": sum(p["quality_origin"] == "training" for p in points),
        "retrospective_quality_answers": sum(
            p["quality_origin"] == "retrospective" for p in points
        ),
        "quality_audit": model.get("quality_audit"),
        "figures": figures, "formats": list(formats), "sources": model["sources"],
        "notes": ["SFT updates are not included in RL step counts.",
                  "Final-answer lengths exclude thinking and are measured before the judge cap.",
                  "Bands describe observed data variation, not uncertainty across training seeds.",
                  "Training logs only; no models, judge API calls, or trainer changes."],
    }
    if "snapshot_through_step" in model:
        summary.update(snapshot_through_step=model["snapshot_through_step"],
                       training_target=model["training_target"])
    if export_data:
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def axis_limits(models):
    history = [r for model in models for r in model["history"]]
    return {
        "entropy": max(.25, math.ceil(max((r["entropy"] or 0) for r in history) * 1.05 * 10) / 10),
        "length": max(25, math.ceil(max(r["answer_tokens_mean"] for r in history) * 1.05 / 10)
                      * 10),
        "answer_tokens": max(50, math.ceil(max(p["answer_tokens"] for m in models
                                                for p in m["points"]) * 1.03 / 50) * 50),
    }


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=here.parent)
    parser.add_argument("--manifest", type=Path, default=here / "experiments.json")
    parser.add_argument("--output", type=Path,
                        help="Output root; snapshots default to a new folder")
    parser.add_argument("--model", action="append", help="Folder ID to render; default: all")
    parser.add_argument("--through-step", type=int,
                        help="Plot only steps 1-N from saved history; requires --model")
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--bins", type=int, default=20)
    parser.add_argument("--shared-scales", action="store_true",
                        help="Use common entropy and length limits across completed experiments")
    args = parser.parse_args()
    if args.window < 1 or args.bins < 2:
        parser.error("--window must be positive and --bins at least 2")
    if args.through_step is not None and (args.through_step < 1 or not args.model):
        parser.error("--through-step must be positive and requires --model")
    args.output = args.output or (here / f"first-{args.through_step}-steps"
                                  if args.through_step is not None else here)
    experiments = read_json(args.manifest)
    unknown = set(args.model or ()) - set(experiments)
    if unknown:
        parser.error(f"Unknown model IDs: {sorted(unknown)}")
    if args.through_step is not None:
        experiments = {name: spec for name, spec in experiments.items() if name in args.model}
    cache, ready, skipped = {}, {}, {}
    # Validate all finished experiments before rendering; this also supports shared limits.
    for name, spec in experiments.items():
        try:
            ready[name] = load_model(spec, args.project_root.resolve(), cache,
                                     through_step=args.through_step)
            print(f"Verified {name}: {len(ready[name]['history']):,} updates", flush=True)
        except IncompleteRun as exc:
            skipped[name] = str(exc)
            print(f"Waiting: {name} ({exc})", flush=True)
    for name, spec in experiments.items():
        directory = args.output / name
        directory.mkdir(parents=True, exist_ok=True)
        if name in skipped:
            (directory / "status.json").write_text(json.dumps({
                "model": spec["title"], "status": "waiting_for_completed_training",
                "reason": skipped[name],
            }, indent=2) + "\n")
    if not ready:
        return
    np, plt = plotting_modules(args.project_root.resolve())
    shared_limits = axis_limits(list(ready.values()))
    for name, model in ready.items():
        if args.model and name not in args.model:
            continue
        limits = shared_limits if args.shared_scales else axis_limits([model])
        summary = render_model(model, args.output / name, args.window, args.bins, limits, np, plt,
                               shared_scales=args.shared_scales)
        (args.output / name / "status.json").write_text(json.dumps({
            "status": "step_limited_plots" if args.through_step else "completed_plots",
            "steps": summary["steps"],
            "figures": len(summary["figures"]),
        }, indent=2) + "\n")
        print(f"Saved {len(summary['figures'])} plots: {args.output / name}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(f"Plot generation stopped: {error}") from None

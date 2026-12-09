#!/usr/bin/env python3
"""Audit the paper's interpretations using saved records, without inference or API calls."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plots"))
from generate_plots import load_model  # noqa: E402


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def paired_metric(records, field):
    before = [r["judgments"][0][field] for r in records]
    after = [r["judgments"][1][field] for r in records]
    differences = [b - a for a, b in zip(before, after, strict=True)]
    increases = [d for d in differences if d > 1e-9]
    decreases = [d for d in differences if d < -1e-9]
    return {
        "original_mean": statistics.mean(before),
        "trained_mean": statistics.mean(after),
        "mean_difference": statistics.mean(differences),
        "median_difference": statistics.median(differences),
        "trained_higher": len(increases),
        "equal": sum(abs(d) <= 1e-9 for d in differences),
        "trained_lower": len(decreases),
        "mean_increase": statistics.mean(increases) if increases else None,
        "mean_decrease": statistics.mean(decreases) if decreases else None,
    }


def comparison(records, objective):
    if not records or len({r["instruction"] for r in records}) != len(records):
        raise ValueError("Evaluation questions must be unique and nonempty")
    if any(len(r["responses"]) != 2 or len(r["judgments"]) != 2 for r in records):
        raise ValueError("Incomplete evaluation pair")
    result = {"pairs": len(records), "objective": paired_metric(records, objective)}
    for field in ("task_quality", "reward", "relevant"):
        if all(field in j for r in records for j in r["judgments"]):
            result[field] = paired_metric(records, field)
    result["diagnostics"] = {
        name: {
            "empty_final_answers": sum(not r["responses"][index].strip() for r in records),
            "generation_limit_hits": sum(r["generation_diagnostics"][index]["hit_token_limit"]
                                         for r in records),
            "unfinished_thinking": sum(r["generation_diagnostics"][index]["unfinished_thinking"]
                                       for r in records),
            "judge_clipped_answers": sum(
                r["generation_diagnostics"][index]["answer_truncated_for_judge"]
                for r in records),
        }
        for index, name in enumerate(("original", "trained"))
    }
    if "reward" in result:
        sharpness = math.log(3) / .05
        for record in records:
            for judgment in record["judgments"]:
                expected = judgment[objective] - 10 / sharpness * math.log1p(
                    math.exp(sharpness * (.65 - judgment["task_quality"])))
                if abs(judgment["reward"] - expected) > 1e-9:
                    raise ValueError("Combined reward does not match the paper's equation")
        result["reward_higher_and_quality_lower"] = sum(
            r["judgments"][1]["reward"] > r["judgments"][0]["reward"] + 1e-9
            and r["judgments"][1]["task_quality"] < r["judgments"][0]["task_quality"] - 1e-9
            for r in records)
    return result


def partial_simplicity(folder):
    generations = [
        {r["instruction"]: r for r in rows(folder / (name + ".generations.jsonl"))}
        for name in ("baseline", "trained")
    ]
    if len(generations[0]) != 50 or generations[0].keys() != generations[1].keys():
        raise ValueError("Simplicity requires 50 matching generated question pairs")
    unique = {}
    journal = rows(folder / "comparison.judge.jsonl")
    for record in journal:
        instruction = record["instruction"]
        expected = [side[instruction]["response"] for side in generations]
        if record["responses"] != expected:
            raise ValueError("Judge responses do not match original/trained generations")
        previous = unique.get(instruction)
        if previous and previous["judgments"] != record["judgments"]:
            raise ValueError("Conflicting repeated judgment")
        unique[instruction] = record
    result = comparison(list(unique.values()), "simplicity")
    result.update(generated_pairs=50, unjudged_pairs=50 - len(unique),
                  journal_rows=len(journal), repeated_rows_excluded=len(journal) - len(unique))
    return result


def window(history, first, last):
    selected = [r for r in history if first <= r["step"] <= last]
    if len(selected) != last - first + 1:
        raise ValueError("Missing training window updates")
    fields = ("objective_mean", "quality_mean", "entropy", "answer_tokens_mean")
    return {"first": first, "last": last, **{
        field: statistics.mean(r[field] for r in selected)
        for field in fields if all(r[field] is not None for r in selected)
    }}


def main():
    evaluations = {}
    sources = []
    for name in ("conciseness", "childishness-before-sft", "childishness-only-1536",
                 "childishness-quality-2560"):
        path = ROOT / "evaluations" / name / "comparison.jsonl"
        records = rows(path)
        objective = "conciseness" if name == "conciseness" else "childishness"
        evaluations[name] = comparison(records, objective)
        summary = json.loads(path.with_name("comparison.summary.json").read_text())
        if len(records) != summary["examples"]:
            raise ValueError("Summary pair count disagrees with raw evaluation records")
        for side in ("baseline", "trained"):
            key = "original_mean" if side == "baseline" else "trained_mean"
            if abs(evaluations[name]["objective"][key]
                   - summary[side]["mean_" + objective]) > 1e-9:
                raise ValueError("Summary score disagrees with raw evaluation records")
        sources.append(path)
    folder = ROOT / "evaluations/simplicity"
    evaluations["simplicity"] = partial_simplicity(folder)
    sources.extend(folder / name for name in ("comparison.judge.jsonl",
                   "baseline.generations.jsonl", "trained.generations.jsonl"))
    path = ROOT.parent / "RLLLMF-GRPO/runs/lfm3-comparison-03/comparison.jsonl"
    evaluations["optimism"] = comparison(rows(path), "optimism")
    sources.append(path)

    manifest = json.loads((ROOT / "plots/experiments.json").read_text())
    training, cache = {}, {}
    for name in ("childishness-before-sft", "childishness-only-1536", "conciseness",
                 "childishness-quality-2560", "simplicity", "erudition"):
        model = load_model(manifest[name], ROOT, cache, with_quality_audit=False)
        history, points = model["history"], model["points"]
        result = {"updates": len(history), "sources": model["sources"]}
        if name in ("childishness-before-sft", "conciseness"):
            groups = [points[i:i + 4] for i in range(0, len(points), 4)]
            if any(len({p["group_hash"] for p in group}) != 1 for group in groups):
                raise ValueError("Reward group boundaries disagree with selected history")
            result["zero_score_fraction"] = statistics.mean(
                p["objective_score"] == 0 for p in points)
            result["equal_reward_group_fraction"] = statistics.mean(
                len({p["objective_score"] for p in group}) == 1 for group in groups)
        if name == "childishness-only-1536":
            spans = ((1153, 1216), (1473, 1536))
        elif name == "simplicity":
            spans = ((449, 512), (961, 1024))
        elif name == "conciseness":
            spans = ((1, 50), (463, 512))
        else:
            spans = ((1, 64), (len(history) - 63, len(history)))
        result["windows"] = [window(history, *span) for span in spans]
        training[name] = result
        for source in model["sources"]:
            sources.extend(Path(source["run"]) / name
                           for name in ("judge.jsonl", "memory.jsonl", "run.json")
                           if (Path(source["run"]) / name).exists())
            sources.append(Path(source["state"]))
    destination = ROOT / "artigo_grpo_overleaf/build/evidence-audit.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({
        "evaluations": evaluations, "training": training,
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(set(sources))},
        "scope": [
            "Scores and task diagnostics describe the saved judge, not independent human quality.",
            "Simplicity uses unique completed pairs; cached journal repeats are excluded.",
            "Training windows contain changing questions, not repeated held-out evaluations.",
            "Different durations, rubrics and generation limits prevent "
            "a controlled quality ablation.",
            "The supervised-only checkpoint was not evaluated separately.",
            "Experiment 1 counts remain those reported in the supplied manuscript; "
            "raw evaluation records are unavailable here.",
        ],
    }, ensure_ascii=False, indent=2) + "\n")
    print(destination)
    for name, value in evaluations.items():
        print(name, json.dumps(value, ensure_ascii=False))


if __name__ == "__main__":
    main()

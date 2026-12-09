"""Two science-register experiments; shared-answer, inference-only rubric calibration."""

from __future__ import annotations

import asyncio
import copy
import csv
import hashlib
import json
import math
import statistics
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from . import evaluation
from .config import Settings, TrainingSettings, require_api_key, validate_settings
from .data import prepare, write_json
from .judge import JudgeTruncationError, OptimismJudge

STYLE_EXPERIMENTS = ("simplicity", "erudition")


def experiment_settings(settings: Settings, name: str) -> Settings:
    """Select a fresh SciQ experiment without editing .config or the caller's settings."""
    if name not in STYLE_EXPERIMENTS:
        raise ValueError("Experiment must be simplicity or erudition")
    result = copy.deepcopy(settings)
    result.judge.score_name = name
    result.judge.rubric_path = f"prompts/{name}-quality.txt"
    result.judge.reward_mode = "quality_softplus"
    # Preserve the configured softplus parameters, optimizer, batching, and KL settings.
    result.training.model = TrainingSettings().model
    result.training.revision = "main"
    result.training.output_dir = f"runs/lfm3-{name}-01"
    result.data.repo_id = "allenai/sciq"
    result.data.revision = "main"
    result.data.train_file = "train"
    result.data.eval_file = "test"
    result.data.output_dir = "data/sciq-register"
    result.data.train_samples = 500
    result.data.eval_samples = 100
    for key in ("max_completion_length", "max_answer_tokens", "enable_thinking",
                "temperature", "top_p"):
        setattr(result.evaluation, key, getattr(result.training, key))
    validate_settings(result)
    return result


def distribution(values: list[float]) -> dict:
    if not values:
        raise ValueError("Cannot summarize an empty evaluation")
    return {"mean": statistics.mean(values), "min": min(values),
            "median": statistics.median(values), "max": max(values)}


def quality_sensitivity(settings: Settings, quality: float) -> float:
    judge = settings.judge
    x = judge.quality_softplus_sharpness * (quality - judge.quality_softplus_center)
    small = math.exp(-abs(x))
    return judge.quality_softplus_scale * (small if x >= 0 else 1) / (1 + small)


def summarize(records: list[dict], settings: Settings) -> dict:
    name = settings.judge.score_name
    qualities = [row["judgment"]["task_quality"] for row in records]
    styles = [row["judgment"][name] for row in records]
    rewards = [row["judgment"]["reward"] for row in records]
    return {
        "examples": len(records), "score_name": name,
        "reward_mode": settings.judge.reward_mode,
        **evaluation.record_metrics(records, name),
        "style": distribution(styles), "task_quality": distribution(qualities),
        "combined_reward": distribution(rewards),
        "mean_quality_penalty": statistics.mean(s - r for s, r in zip(styles, rewards)),
        "quality_counts": {
            "below_0.65": sum(q < .65 for q in qualities),
            "below_0.70": sum(q < .70 for q in qualities),
            "below_0.75": sum(q < .75 for q in qualities),
            "at_least_0.80": sum(q >= .80 for q in qualities),
        },
        "quality_sensitivity": {
            str(q): quality_sensitivity(settings, q) for q in (.6, .65, .7, .75, .8, .9)
        },
        "reward_parameters": settings.judge.reward_parameters(),
    }


def ensure_science_data(settings: Settings):
    directory = settings.path(settings.data.output_dir)
    manifest = directory / "manifest.json"
    if not manifest.is_file() or not all((directory / f"{s}.jsonl").is_file()
                                         for s in ("train", "eval")):
        prepare(settings)
        return
    saved = json.loads(manifest.read_text())
    expected = {
        "repo_id": settings.data.repo_id, "revision": settings.data.revision,
        "tokenizer": settings.training.model,
        "tokenizer_revision": settings.training.revision,
        "max_prompt_tokens": settings.data.max_prompt_tokens,
        "enable_thinking": settings.training.enable_thinking, "seed": settings.training.seed,
    }
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError(
            "Prepared SciQ settings differ. Run --experiment simplicity prepare first."
        )


def _resume_settings(base: Settings, saved: dict) -> Settings:
    result = copy.deepcopy(base)
    for name in ("judge", "data", "training", "evaluation"):
        setattr(result, name, type(getattr(result, name))(**saved[name]))
    validate_settings(result)
    return result


def _saved_generations(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records, valid_bytes = [], 0
    with path.open("rb") as stream:
        for line in stream:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                # A killed process may leave its final append incomplete. Preserve the prefix.
                if stream.read() or line.endswith(b"\n"):
                    raise ValueError("Invalid saved generations; no scores were used") from None
                break
            valid_bytes += len(line)
    if path.stat().st_size != valid_bytes:
        with path.open("r+b") as stream:
            stream.truncate(valid_bytes)
    if records:
        with path.open("rb") as stream:
            stream.seek(-1, 2)
            needs_newline = stream.read(1) != b"\n"
        if needs_newline:
            with path.open("ab") as stream:
                stream.write(b"\n")
    return records


def _write_comparison(target: Path, scored: dict[str, list[dict]]) -> dict:
    columns = ["prompt_id", "instruction", "response", "simplicity", "simplicity_quality",
               "simplicity_reward", "erudition", "erudition_quality", "erudition_reward",
               "quality_difference_erudition_minus_simplicity", "quality_difference_gt_0.3"]
    rows = []
    for simple, erudite in zip(scored["simplicity"], scored["erudition"], strict=True):
        assert all(simple[key] == erudite[key] for key in ("prompt_id", "instruction", "response"))
        s, e = simple["judgment"], erudite["judgment"]
        difference = e["task_quality"] - s["task_quality"]
        rows.append({
            **{key: simple[key] for key in ("prompt_id", "instruction", "response")},
            "simplicity": s["simplicity"], "simplicity_quality": s["task_quality"],
            "simplicity_reward": s["reward"], "erudition": e["erudition"],
            "erudition_quality": e["task_quality"], "erudition_reward": e["reward"],
            "quality_difference_erudition_minus_simplicity": difference,
            "quality_difference_gt_0.3": abs(
                Decimal(str(e["task_quality"])) - Decimal(str(s["task_quality"]))
            ) > Decimal("0.3"),
        })
    with (target / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return {
        "mean_quality_difference_erudition_minus_simplicity": statistics.mean(
            row["quality_difference_erudition_minus_simplicity"] for row in rows
        ),
        "quality_disagreements_gt_0.3": [row["prompt_id"] for row in rows
                                           if row["quality_difference_gt_0.3"]],
        "note": "A quality disagreement is a review flag, not proof of an incorrect judgment.",
    }


async def score_with_truncation_retries(judge, groups, diagnostics):
    """Retry only truncated replies; keep valid peers and never manufacture a score."""
    results = [None] * len(groups)
    pending = list(range(len(groups)))
    attempts = judge.settings.judge.max_retries + 1
    for attempt in range(attempts):
        batch = await judge.score_groups(
            [groups[i] for i in pending],
            diagnostics=[diagnostics[i] for i in pending],
            return_exceptions=True,
        )
        retry = []
        for index, result in zip(pending, batch, strict=True):
            if isinstance(result, JudgeTruncationError):
                retry.append(index)
            elif isinstance(result, BaseException):
                raise result
            else:
                results[index] = result
        if not retry:
            return results
        if attempt + 1 == attempts:
            raise JudgeTruncationError(
                f"Judge output was truncated for {len(retry)} question(s) after {attempts} "
                "attempt(s). No invalid scores were used. Answers and successful judgments "
                "remain saved; retry this smoke test with --output <same-folder> --resume."
            )
        print(f"Retrying {len(retry)} truncated judge reply/replies "
              f"(attempt {attempt + 2}/{attempts}); keeping successful evaluations.", flush=True)
        pending = retry


def smoke(settings: Settings, limit=50, output=None, model=None, resume=False, dry_run=False):
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Style smoke-test --limit must be between 1 and 100")
    if resume and not output:
        raise ValueError("--resume requires the original --output directory")
    profiles = {name: experiment_settings(settings, name) for name in STYLE_EXPERIMENTS}
    if model is not None:
        from .training import resolve_starting_model

        for profile in profiles.values():
            profile.training.model = resolve_starting_model(profile, model)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    target = settings.path(output or f"runs/science-style-smoke-{limit}-{stamp}")
    primary = profiles["simplicity"]
    if dry_run:
        print(json.dumps({
            "model": primary.training.model, "examples": limit, "dataset": "allenai/sciq test",
            "output": str(target), "training": False,
            "method": "Generate once; score the exact same final answers with both rubrics.",
            "normally_judge_requests": 2 * limit,
            "rubrics": {name: p.judge.rubric_path for name, p in profiles.items()},
            "reward_mode": primary.judge.reward_mode,
            "reward_parameters": primary.judge.reward_parameters(),
            "quality_sensitivity": {
                str(q): quality_sensitivity(primary, q) for q in (.65, .7, .75, .8)
            },
        }, indent=2))
        return
    require_api_key(settings)
    if resume:
        metadata = json.loads((target / "smoke-run.json").read_text())
        if model is not None and primary.training.model != metadata["model"]:
            raise ValueError("Resume must use the original model")
        profiles = {name: _resume_settings(settings, metadata["profiles"][name])
                    for name in STYLE_EXPERIMENTS}
        primary, limit = profiles["simplicity"], metadata["examples"]
        for name, profile in profiles.items():
            rubric_bytes = profile.path(profile.judge.rubric_path).read_bytes()
            digest = hashlib.sha256(rubric_bytes).hexdigest()
            if digest != metadata["rubric_sha256"][name]:
                raise ValueError("A saved rubric changed; use a fresh smoke-test output")
        questions = json.loads((target / "questions.json").read_text())
    else:
        if target.exists():
            raise ValueError("Smoke output exists; use --resume or a new --output directory")
        ensure_science_data(primary)
        data = evaluation.selected_data(primary, limit)
        if len(data) != limit:
            raise ValueError("Not enough prepared SciQ test questions; run prepare first")
        questions = list(data)
        target.mkdir(parents=True)
        metadata = {"model": primary.training.model, "examples": limit, "training": False,
                    "profiles": {}, "rubric_sha256": {}}
        for name, profile in profiles.items():
            directory = target / name
            directory.mkdir()
            text = profile.path(profile.judge.rubric_path).read_bytes()
            rubric = directory / "rubric.txt"
            rubric.write_bytes(text)
            profile.judge.rubric_path = str(rubric)
            profile.judge.cache_path = str(directory / "judge.sqlite3")
            metadata["rubric_sha256"][name] = hashlib.sha256(text).hexdigest()
            metadata["profiles"][name] = profile.public_dict()
        write_json(target / "questions.json", questions)
        write_json(target / "smoke-run.json", metadata)
    generations = target / "generations.jsonl"
    if len(questions) != limit or len({q["prompt_id"] for q in questions}) != limit:
        raise ValueError("Saved smoke-test questions are incomplete or duplicated")
    records = _saved_generations(generations)
    if len(records) > limit or any(
        record["prompt_id"] != question["prompt_id"]
        or record["instruction"] != question["prompt"][0]["content"]
        for record, question in zip(records, questions)
    ):
        raise ValueError("Saved generations do not match the frozen smoke-test questions")
    if len(records) < limit:
        from datasets import Dataset

        evaluation.require_gpu()
        start = len(records)
        print(f"Generating {limit - start} SciQ answers; {start} already saved. No training.",
              flush=True)
        with generations.open("a") as stream:
            def persist(record):
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()

            records.extend(evaluation.generate_answers(
                primary, Dataset.from_list(questions[start:]), metadata["model"],
                seed_indices=list(range(start, limit)), on_record=persist,
            ))
    print(f"Scoring {len(records)} unchanged final answers with each rubric.", flush=True)
    tokenizer = evaluation.load_tokenizer(primary, metadata["model"])
    summaries, scored = {}, {}
    for name, profile in profiles.items():
        answers_file, summary_file = target / name / "answers.jsonl", target / name / "summary.json"
        if resume and answers_file.is_file() and summary_file.is_file():
            rows = [json.loads(line) for line in answers_file.read_text().splitlines()]
            if len(rows) != limit or any(
                any(old[key] != fresh[key] for key in ("prompt_id", "instruction", "response"))
                or old["score_name"] != name for old, fresh in zip(rows, records, strict=True)
            ):
                raise ValueError("Saved judgments do not match the frozen generated answers")
            scored[name], summaries[name] = rows, json.loads(summary_file.read_text())
            print(f"Reusing completed {name} judgments.", flush=True)
            continue
        judge = OptimismJudge(profile, target / name / "judge.jsonl", tokenizer=tokenizer,
                              max_answer_tokens=profile.evaluation.max_answer_tokens)
        try:
            results = asyncio.run(score_with_truncation_retries(
                judge,
                [(row["instruction"], [row["response"]]) for row in records],
                [[row["generation_diagnostics"]] for row in records],
            ))
            rows = [{**row, "judgment": result[0], "score_name": name,
                     "policy_model": metadata["model"], "judge_model": profile.judge.model}
                    for row, result in zip(records, results, strict=True)]
            scored[name] = rows
            evaluation.write_jsonl(target / name / "answers.jsonl", rows)
            summaries[name] = {**summarize(rows, profile), "judge_usage": judge.statistics()}
            write_json(target / name / "summary.json", summaries[name])
        finally:
            write_json(target / name / "latest-judge-usage.json", judge.statistics())
            judge.close()
    summary = {"model": metadata["model"], "examples": limit, "training": False,
               "same_answers_for_both_rubrics": True, "objectives": summaries,
               "paired_quality": _write_comparison(target, scored)}
    write_json(target / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    print(f"Saved results: {target}", flush=True)

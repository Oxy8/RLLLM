#!/usr/bin/env python3
"""Resumable Haiku evaluation of saved answers missing numeric quality scores.

This is an API-only audit. It never generates answers, updates models, or rewrites
training logs. Original objective scores remain the ones used during training.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import generate_plots as plotting  # noqa: E402

from rlllmf.config import JudgeSettings, TrainingSettings, load_settings, require_api_key  # noqa: E402
from rlllmf.data import write_json  # noqa: E402
from rlllmf.judge import JudgeRequestError, JudgeTruncationError, OptimismJudge  # noqa: E402
from rlllmf.style_experiment import (  # noqa: E402
    _saved_generations,
    score_with_truncation_retries,
)
from rlllmf.training import load_tokenizer  # noqa: E402


def collect_jobs(model, rubric_hash, judge_model):
    wanted = defaultdict(dict)
    paths = {Path(s["run"]).name: Path(s["run"]) for s in model["sources"]}
    for point in model["points"]:
        if point["task_quality"] is None:
            wanted[point["source_run"]][point["source_line"]] = point
    jobs = []
    for name, lines in wanted.items():
        for line, row in plotting.complete_lines(paths[name] / "judge.jsonl"):
            if line not in lines:
                continue
            point = lines[line]
            fingerprint = hashlib.sha256(json.dumps(
                [row["instruction"], row["responses"]], ensure_ascii=False
            ).encode()).hexdigest()
            if fingerprint != point["group_hash"]:
                raise ValueError("Source answers changed while preparing quality jobs")
            identity = [str(paths[name]), line, fingerprint, rubric_hash, judge_model]
            jobs.append({
                "job_id": hashlib.sha256(json.dumps(identity).encode()).hexdigest(),
                "source_run": name, "source_path": str(paths[name]), "source_line": line,
                "source_step": point["source_step"], "plot_step": point["step"],
                "group_hash": fingerprint, "instruction": row["instruction"],
                "responses": row["responses"], "diagnostics": row["generation_diagnostics"],
            })
    return sorted(jobs, key=lambda row: (row["plot_step"], row["source_line"]))


def score_batch(judge, jobs):
    for attempt in range(3):
        try:
            return asyncio.run(score_with_truncation_retries(
                judge, [(j["instruction"], j["responses"]) for j in jobs],
                [j["diagnostics"] for j in jobs],
            ))
        except JudgeRequestError as exc:
            transient = isinstance(exc, JudgeTruncationError) or re.search(
                r"HTTP (429|5\d\d)|APIConnectionError|APITimeoutError", str(exc)
            )
            if not transient or attempt == 2:
                raise
            delay = (5, 15)[attempt]
            print(f"Temporary judge failure; retrying this cached batch in {delay}s.", flush=True)
            time.sleep(delay)


def run_jobs(settings, jobs, target, tokenizer, *, batch_size=16, judge_factory=OptimismJudge):
    path = target / "quality.jsonl"
    # Reuse the project's generic JSONL-tail repair for this audit's own output only.
    previous = _saved_generations(path)
    completed = {row["job_id"] for row in previous}
    expected = {j["job_id"] for j in jobs}
    if not completed <= expected or len(previous) != len(completed):
        raise ValueError("Saved audit records do not match this exact set of jobs")
    pending = [j for j in jobs if j["job_id"] not in completed]
    if not pending:
        print(f"All {len(jobs):,} groups already have saved quality scores.", flush=True)
        return
    invocation = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    judge = judge_factory(settings, target / "judge.jsonl", tokenizer=tokenizer,
                          max_answer_tokens=settings.training.max_answer_tokens)
    try:
        with path.open("a") as stream:
            for start in range(0, len(pending), batch_size):
                batch = pending[start:start + batch_size]
                results = score_batch(judge, batch)
                for job, judgments in zip(batch, results, strict=True):
                    record = {key: job[key] for key in (
                        "job_id", "source_run", "source_path", "source_line", "source_step",
                        "plot_step", "group_hash",
                    )}
                    record.update({
                        "quality_origin": "retrospective",
                        "judgments": [{"task_quality": j["task_quality"],
                                       "task_quality_reason": j["task_quality_reason"]}
                                      for j in judgments],
                    })
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    stream.flush()
                    completed.add(job["job_id"])
                progress = {"groups_completed": len(completed), "groups_total": len(jobs),
                            "answers_scored": sum(len(j["responses"]) for j in jobs
                                                  if j["job_id"] in completed),
                            "concurrency": settings.judge.concurrency,
                            "usage_this_invocation": judge.statistics()}
                write_json(target / "progress.json", progress)
                write_json(target / f"judge-usage.{invocation}.json", judge.statistics())
                print(f"Quality backfill: {len(completed):,}/{len(jobs):,} groups "
                      f"({progress['answers_scored']:,} answers); "
                      f"{judge.requests:,} requests this invocation.", flush=True)
    finally:
        write_json(target / f"judge-usage.{invocation}.json", judge.statistics())
        judge.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=HERE.parent)
    parser.add_argument("--model", default="childishness-quality-2560")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--concurrency", type=int, help="Audit-only concurrent API requests")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.concurrency is not None and args.concurrency < 1:
        parser.error("--concurrency must be positive")
    root = args.project_root.resolve()
    experiments = plotting.read_json(HERE / "experiments.json")
    spec = experiments[args.model]
    model = plotting.load_model(spec, root, {}, with_quality_audit=False)
    # Keep the established dual-score rubric/model exactly as used in the quality phase.
    quality_source = Path(next(s["run"] for s in model["sources"] if s["quality_available"]))
    frozen = plotting.read_json(quality_source / "run.json")["settings"]
    rubric = (quality_source / "judge-rubric.txt").read_bytes()
    rubric_hash = hashlib.sha256(rubric).hexdigest()
    settings = load_settings(root / ".config")
    settings.judge = JudgeSettings(**frozen["judge"])
    if args.concurrency is not None:
        settings.judge.concurrency = args.concurrency
    settings.training = TrainingSettings(**frozen["training"])
    jobs = collect_jobs(model, rubric_hash, settings.judge.model)
    target = (root / spec["quality_backfill"]).parent
    plan = {"model": spec["title"], "groups": len(jobs),
            "answers": sum(len(j["responses"]) for j in jobs),
            "saved_text_was_clipped": sum(d["answer_truncated_for_judge"]
                                          for j in jobs for d in j["diagnostics"]),
            "judge_model": settings.judge.model, "rubric_sha256": rubric_hash,
            "output": str(target), "concurrency": settings.judge.concurrency,
            "training": False, "generation": False}
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return
    require_api_key(settings)
    target.mkdir(parents=True, exist_ok=True)
    settings.judge.rubric_path = str(target / "rubric.txt")
    settings.judge.cache_path = str(target / "judge.sqlite3")
    settings.judge.max_requests = max(settings.judge.max_requests,
                                      len(jobs) * (settings.judge.max_retries + 1))
    metadata = {**plan, "job_ids": [j["job_id"] for j in jobs]}
    manifest = target / "audit-run.json"
    if manifest.exists():
        old = plotting.read_json(manifest)
        if any(old[key] != metadata[key] for key in ("job_ids", "rubric_sha256", "judge_model")):
            raise ValueError("Audit rubric/model/answers changed; refusing to mix scores")
    else:
        (target / "rubric.txt").write_bytes(rubric)
        write_json(manifest, metadata)
    if hashlib.sha256((target / "rubric.txt").read_bytes()).hexdigest() != rubric_hash:
        raise ValueError("The saved audit rubric changed")
    tokenizer = load_tokenizer(settings, str(quality_source / "initial_model"))
    # Do not apply an additional cap to text already saved by the historical run.
    max_saved_tokens = max(len(tokenizer.encode(text, add_special_tokens=False))
                           for job in jobs for text in job["responses"])
    settings.training.max_answer_tokens = max(settings.training.max_answer_tokens, max_saved_tokens)
    run_jobs(settings, jobs, target, tokenizer, batch_size=args.batch_size)
    records = _saved_generations(target / "quality.jsonl")
    write_json(target / "complete.json", {
        "groups": len(records), "answers": sum(len(r["judgments"]) for r in records),
        "rubric_sha256": rubric_hash, "training": False, "generation": False,
    })
    print("Quality audit complete. Regenerate the plots with plots/generate_plots.py.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        raise SystemExit(f"Quality backfill stopped: {error}") from None

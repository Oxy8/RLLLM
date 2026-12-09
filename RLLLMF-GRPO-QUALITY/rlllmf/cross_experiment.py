"""Frozen, resumable cross-evaluation of the two science-style experiments."""

from __future__ import annotations

import argparse
import ast
import asyncio
import copy
import csv
import fcntl
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
import tomllib
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "evaluations/cross-experiment.toml"
METRIC_FIELDS = ("erudition", "fk_grade", "flesch_ease", "avg_word_len", "ttr", "fidelity")


def digest(value):
    return hashlib.sha256(value).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def records(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def resume_records(path):
    # Share the existing recovery behavior for an interrupted final JSONL append.
    from .style_experiment import _saved_generations

    return _saved_generations(path)


def append_record(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


def question_text(row):
    text = row.get("instruction") or "\n\n".join(m["content"] for m in row.get("prompt", []))
    if "\nQuestion: " in text:
        text = text.split("\nQuestion: ", 1)[1].removesuffix("\nAnswer:")
    elif "\n\n" in text:
        text = text.rsplit("\n\n", 1)[1]
    return " ".join(text.casefold().split())


def metric_instruction(source):
    tree = ast.parse(source)
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "system_prompt" for t in node.targets)):
            value = ast.literal_eval(node.value)
            if isinstance(value, str) and value.strip():
                return value
    raise ValueError("Experiment 1 source has no literal system_prompt")


def read_benchmark(path, instruction, expected):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"question", "reference", "base_response", "simple_response",
                    "erudite_response"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError("Benchmark CSV is missing questions, references, or model responses")
        rows = list(reader)
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} CSV question rows, received {len(rows)}")
    questions, seen = [], set()
    for row in rows:
        question, reference = row["question"].strip(), row["reference"].strip()
        key = " ".join(question.casefold().split())
        if not question or not reference or key in seen:
            raise ValueError("CSV questions must be unique and have a reference passage")
        seen.add(key)
        text = instruction + f"\nQuestion: {question}\nAnswer:"
        questions.append({
            "prompt_id": digest(text.encode()), "question": question, "reference": reference,
            "instruction": text, "prompt": [{"role": "user", "content": text}],
        })
    return rows, questions


def checkpoint_signature(path):
    weights = sorted(path.glob("*.safetensors"))
    if (not weights or not (path / "config.json").is_file()
            or not (path / "tokenizer.json").is_file()):
        raise ValueError(f"Incomplete local checkpoint: {path}")
    return {
        "weights": {p.name: [p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino]
                    for p in weights},
        "metadata": {p.name: digest(p.read_bytes()) for p in sorted(path.glob("*.json"))},
    }


def validate_holdout(root, spec, questions):
    wanted = {" ".join(q["question"].casefold().split()) for q in questions}
    paths = {root / "data/sciq-register/train.jsonl"}
    for model in spec["models"].values():
        if "training_run" in model:
            paths.add(root / model["training_run"] / "judge.jsonl")
    checked = {}
    for path in sorted(paths):
        if not path.is_file():
            raise ValueError(f"Cannot verify held-out questions: missing {path}")
        seen = set()
        with path.open() as stream:
            for line in stream:
                if line.strip():
                    seen.add(question_text(json.loads(line)))
        if wanted & seen:
            raise ValueError(f"CSV benchmark overlaps recorded LFM training questions in {path}")
        checked[str(path.resolve())] = {"questions": len(seen),
                                       "sha256": digest(path.read_bytes())}
    return checked


def freeze_file(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != content:
        raise ValueError(f"Frozen input changed: {path}; choose a new --output")
    if not path.exists():
        path.write_bytes(content)


def prepare(root, spec_path, output=None, csv_path=None):
    from .config import load_settings

    spec = tomllib.loads(spec_path.read_text())
    csv_source = Path(csv_path or spec["csv"]).expanduser().resolve()
    target = (root / (output or spec["output"])).resolve()
    source = Path(spec["metric_source"]).expanduser().resolve()
    source_bytes, csv_bytes = source.read_bytes(), csv_source.read_bytes()
    raw, questions = read_benchmark(csv_source, metric_instruction(source_bytes.decode()),
                                    spec["expected_questions"])
    holdout = validate_holdout(root, spec, questions)
    model_specs = copy.deepcopy(spec["models"])
    for model in model_specs.values():
        if "path" in model:
            path = (root / model["path"]).resolve()
            model.update(path=str(path), signature=checkpoint_signature(path))
        if "training_run" in model:
            state = read_json(root / model["training_run"] / "trainer_state.json")
            if state["global_step"] != state["max_steps"]:
                raise ValueError("Selected scientific model has not finished training")
            model["training_updates"] = state["global_step"]
    settings = load_settings(root / ".config")
    settings.training.model = model_specs["exp2_base"]["path"]
    settings.training.output_dir = str(target)
    settings.training.seed = spec["generation"]["seed"]
    settings.training.enable_thinking = spec["generation"]["enable_thinking"]
    for name, value in spec["generation"].items():
        if name != "seed":
            setattr(settings.evaluation, name, value)
    for name, value in spec["judge"].items():
        setattr(settings.judge, name, value)
    settings.judge.score_name = "simplicity"
    settings.judge.rubric_path = str(target / "inputs/simplicity-rubric.txt")
    settings.data.repo_id = "allenai/sciq"
    settings.data.train_file, settings.data.eval_file = "train", "test"
    settings.data.eval_samples = spec["expected_questions"]
    settings.data.output_dir = str(target / "inputs")
    public = settings.public_dict()
    public.pop("api")
    public["root"] = str(root.resolve())
    objectives = copy.deepcopy(spec["objectives"])
    rubrics = {}
    for name, objective in objectives.items():
        rubrics[name] = (root / objective["rubric"]).read_bytes()
        objective["rubric_sha256"] = digest(rubrics[name])
    requirements = root / "evaluations/cross-experiment-requirements.txt"
    code_paths = [root / "rlllmf" / name for name in (
        "cross_experiment.py", "cross_metrics.py", "evaluation.py", "answers.py", "judge.py",
        "training.py", "style_experiment.py",
    )]
    manifest = {
        "schema": 1, "name": spec["name"], "training": False,
        "question_count": len(questions), "models": model_specs, "objectives": objectives,
        "csv_source": str(csv_source), "metric_source": str(source),
        "settings": public, "metrics": spec["metrics"], "holdout": holdout,
        "csv_sha256": digest(csv_bytes), "metric_source_sha256": digest(source_bytes),
        "requirements_sha256": digest(requirements.read_bytes()),
        "code_sha256": {p.name: digest(p.read_bytes()) for p in code_paths},
        "protocol": {
            "exp1": "Reuse CSV responses verbatim; historical decoding is not rerun.",
            "exp2": "Fresh greedy chat-template inference, thinking enabled, "
                    "one answer per question.",
            "judging": "Four anonymous candidates per question and objective; "
                       "original and trained models from both experiments.",
            "references": "CSV support passages used only for automatic fidelity, "
                          "never shown to Haiku or generation.",
            "automatic_metrics": "Recompute all six models with the CSV-exported metric "
                                 "definitions; exclude empty text from undefined text metrics "
                                 "and report coverage.",
            "limits": "Model, training and historical generation settings differ; "
                      "this is not a controlled reward-source ablation.",
        },
    }
    run_path = target / "run.json"
    if run_path.exists() and read_json(run_path) != manifest:
        raise ValueError("Frozen cross-experiment inputs, code, or checkpoints changed; "
                         "choose a new --output")
    freeze_file(target / "inputs/benchmark_responses.csv", csv_bytes)
    freeze_file(target / "inputs/experiment1_metrics.py", source_bytes)
    freeze_file(target / "inputs/metric-requirements.txt", requirements.read_bytes())
    freeze_file(target / "questions.jsonl", "".join(
        json.dumps(q, ensure_ascii=False) + "\n" for q in questions).encode())
    for name, rubric in rubrics.items():
        freeze_file(target / "inputs" / f"{name}-rubric.txt", rubric)
    write_json(run_path, manifest)
    for name, model in model_specs.items():
        if "csv_prefix" not in model:
            continue
        imported = []
        for row, question in zip(raw, questions, strict=True):
            prefix = model["csv_prefix"]
            response = row[f"{prefix}_response"]
            legacy = {key: float(row[f"{prefix}_{key}"]) for key in METRIC_FIELDS
                      if row.get(f"{prefix}_{key}", "").strip()}
            if any(not math.isfinite(value) for value in legacy.values()):
                raise ValueError("Non-finite legacy CSV metric")
            imported.append({
                "prompt_id": question["prompt_id"], "instruction": question["instruction"],
                "response": response, "legacy_metrics": legacy,
                "generation_diagnostics": {"source": "CSV; no token trace available",
                                           "empty_final_answer": not response.strip()},
            })
        freeze_file(target / "generations" / f"{name}.jsonl", "".join(
            json.dumps(r, ensure_ascii=False) + "\n" for r in imported).encode())
    if not (target / "status.json").exists():
        write_json(target / "status.json", {"status": "prepared", "questions": len(questions)})
    return target


def frozen_settings(root, target, objective=None):
    from .config import load_settings

    settings = load_settings(root / ".config")
    saved = read_json(target / "run.json")["settings"]
    for name in ("training", "evaluation", "judge", "data"):
        setattr(settings, name, type(getattr(settings, name))(**saved[name]))
    if objective:
        settings.judge.score_name = objective
        settings.judge.rubric_path = str(target / "inputs" / f"{objective}-rubric.txt")
        settings.judge.cache_path = str(target / "judgments" / f"{objective}.sqlite3")
        settings.training.model = "cross-experiment: anonymous mixed-model group"
    return settings


def verify_generations(saved, questions):
    by_id = {r["prompt_id"]: r for r in saved}
    wanted = {q["prompt_id"]: q for q in questions}
    if len(by_id) != len(saved) or not by_id.keys() <= wanted.keys():
        raise ValueError("Duplicate or unexpected saved generation question")
    for key, row in by_id.items():
        if row["instruction"] != wanted[key]["instruction"] or not isinstance(row["response"], str):
            raise ValueError("Saved generation instruction or response is invalid")
    return by_id


def generate_missing(settings, questions, model, path, generate=None):
    if generate is None:
        from .evaluation import generate_answers

        generate = generate_answers
    saved = verify_generations(resume_records(path), questions)
    missing = [i for i, q in enumerate(questions) if q["prompt_id"] not in saved]
    if missing:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as stream:
            def save(record):
                append_record(stream, record)
                saved[record["prompt_id"]] = record

            generate(settings, [questions[i] for i in missing], model,
                     seed_indices=missing, on_record=save)
    if len(saved) != len(questions):
        raise ValueError("Generation did not complete every frozen question")
    return [saved[q["prompt_id"]] for q in questions]


def wait_gpu(target, wait):
    from evaluations.run_evaluations import gpu_state

    while True:
        state = gpu_state()
        if state["ready"]:
            return
        if not wait:
            raise RuntimeError("Training/GPU is busy; rerun with --wait-for-gpu")
        write_json(target / "status.json", {"status": "waiting_for_gpu", **state})
        print(f"Waiting for training/GPU: {state}", flush=True)
        time.sleep(30)


def complete_generations(target):
    manifest, questions = read_json(target / "run.json"), records(target / "questions.jsonl")
    output = {}
    for name in manifest["models"]:
        indexed = verify_generations(records(target / "generations" / f"{name}.jsonl"), questions)
        if len(indexed) != len(questions):
            raise ValueError(f"Incomplete generations for {name}; run generation first")
        output[name] = [indexed[q["prompt_id"]] for q in questions]
    return questions, output


def response_fingerprint(question, names, generations, index):
    return digest(json.dumps([question["instruction"], names,
                             [generations[name][index]["response"] for name in names]],
                            ensure_ascii=False).encode())


async def score_objective(settings, target, objective, questions, generations,
                          tokenizer, judge_factory=None):
    from .judge import OptimismJudge, validate_scores

    manifest = read_json(target / "run.json")
    names = manifest["objectives"][objective]["models"]
    path = target / "judgments" / f"{objective}.scored.jsonl"
    saved_rows = resume_records(path)
    saved = {r["prompt_id"]: r for r in saved_rows}
    if len(saved) != len(saved_rows):
        raise ValueError("Duplicate saved judgment question")
    wanted = {q["prompt_id"] for q in questions}
    if not saved.keys() <= wanted:
        raise ValueError("Saved judgments contain unexpected questions")
    pending = []
    for index, question in enumerate(questions):
        key = question["prompt_id"]
        expected = response_fingerprint(question, names, generations, index)
        if key in saved:
            row = saved[key]
            if row["responses_sha256"] != expected or set(row["judgments"]) != set(names):
                raise ValueError("Saved judgment responses or model mapping changed")
            validate_scores({"scores": [dict(j, id=name) for name, j in row["judgments"].items()]},
                            names, objective, task_quality=True)
        else:
            pending.append(index)
    if not pending:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    judge = (judge_factory or OptimismJudge)(
        settings, target / "judgments" / f"{objective}.judge.jsonl", tokenizer=tokenizer,
        max_answer_tokens=settings.evaluation.max_answer_tokens)
    errors = []
    try:
        groups, diagnostics = [], []
        for index in pending:
            responses = [generations[name][index]["response"] for name in names]
            # Never silently score a different prefix from the text used by automatic metrics.
            if any(len(tokenizer.encode(text, add_special_tokens=False))
                   > settings.evaluation.max_answer_tokens for text in responses):
                raise ValueError("An answer exceeds the frozen judge cap; use a new experiment "
                                 "with a larger cap instead of silently truncating it")
            groups.append((questions[index]["instruction"], responses))
            diagnostics.append([generations[name][index]["generation_diagnostics"]
                                for name in names])
        results = await judge.score_groups(groups, diagnostics=diagnostics, return_exceptions=True)
        with path.open("a") as stream:
            for index, result in zip(pending, results, strict=True):
                if isinstance(result, BaseException):
                    errors.append({"prompt_id": questions[index]["prompt_id"],
                                   "error_type": type(result).__name__, "message": str(result)})
                    continue
                append_record(stream, {
                    "prompt_id": questions[index]["prompt_id"],
                    "responses_sha256": response_fingerprint(questions[index], names,
                                                             generations, index),
                    "judgments": dict(zip(names, result, strict=True)),
                })
    finally:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
        write_json(target / "judgments" / f"{objective}.usage.{stamp}.json", judge.statistics())
        judge.close()
    write_json(target / "judgments" / f"{objective}.pending-errors.json", errors)
    if errors:
        raise RuntimeError(f"{len(errors)} {objective} judgments remain unresolved; rerun the "
                           "same command to resume. No failed judgment was given a score.")


def metric_environment(root, target, install=False):
    directory = root / ".cache/cross-experiment-metrics"
    python = directory / "bin/python"
    if install:
        import site
        import venv

        venv.EnvBuilder(with_pip=True, system_site_packages=True).create(directory)
        # Reuse installed Torch/CUDA libraries without installing into the training venv.
        site_code = "import sysconfig; print(sysconfig.get_path('purelib'))"
        destination = Path(subprocess.check_output(
            [str(python), "-c", site_code], text=True).strip())
        (destination / "training_packages.pth").write_text("\n".join(site.getsitepackages()) + "\n")
        subprocess.run([str(python), "-m", "pip", "install", "--upgrade-strategy",
                        "only-if-needed", "-r", str(target / "inputs/metric-requirements.txt")],
                       check=True)
    if not python.is_file():
        raise ValueError("Metric environment missing; add --install-metrics once")
    environment = dict(os.environ, PYTHONPATH=str(root), TOKENIZERS_PARALLELISM="false",
                       NLTK_DATA=str(root / ".cache/cross-experiment-nltk"))
    subprocess.run([str(python), "-m", "rlllmf.cross_metrics", "--target", str(target),
                    "--check"], env=environment, check=True)
    return python, environment


def metric_records(target, questions, generations):
    rows = records(target / "metrics/scores.jsonl")
    indexed = {(r["model"], r["prompt_id"]): r for r in rows}
    wanted = {(name, q["prompt_id"]) for name in generations for q in questions}
    if len(indexed) != len(rows) or indexed.keys() != wanted:
        raise ValueError("Automatic metrics are incomplete, duplicated, or contain extra questions")
    for name, answers in generations.items():
        for answer in answers:
            row = indexed[name, answer["prompt_id"]]
            if row["response_sha256"] != digest(answer["response"].encode()):
                raise ValueError("Automatic metrics refer to changed responses")
            expected_empty = not answer["response"].strip()
            values = [row["metrics"][field] for field in METRIC_FIELDS]
            if expected_empty:
                if any(value is not None for value in values):
                    raise ValueError("Undefined empty-text metrics must remain null")
            elif any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
                raise ValueError("Non-finite automatic metric")
    return indexed


def directions(before, after):
    differences = [b - a for a, b in zip(before, after, strict=True)]
    return {"higher": sum(d > 1e-9 for d in differences),
            "equal": sum(abs(d) <= 1e-9 for d in differences),
            "lower": sum(d < -1e-9 for d in differences)}


def write_reports(target):
    from .judge import validate_scores

    manifest = read_json(target / "run.json")
    questions, generations = complete_generations(target)
    automatic = metric_records(target, questions, generations)
    summary, paired = [], []
    for objective, spec in manifest["objectives"].items():
        scored = records(target / "judgments" / f"{objective}.scored.jsonl")
        by_id = {r["prompt_id"]: r for r in scored}
        if len(by_id) != len(scored) or by_id.keys() != {q["prompt_id"] for q in questions}:
            raise ValueError(f"Incomplete {objective} judgments; a final table cannot be produced")
        for index, question in enumerate(questions):
            row = by_id[question["prompt_id"]]
            if row["responses_sha256"] != response_fingerprint(question, spec["models"],
                                                              generations, index):
                raise ValueError("Judgment responses changed before reporting")
            validate_scores({"scores": [dict(j, id=name) for name, j in row["judgments"].items()]},
                            spec["models"], objective, task_quality=True)
        for name in spec["models"]:
            model = manifest["models"][name]
            scores = [by_id[q["prompt_id"]]["judgments"][name] for q in questions]
            baseline = [by_id[q["prompt_id"]]["judgments"][model["baseline"]] for q in questions]
            metrics = [automatic[name, q["prompt_id"]]["metrics"] for q in questions]
            valid = [r for r in metrics if r["flesch_ease"] is not None]
            row = {
                "experiment": model["experiment"], "objective": objective, "model": name,
                "label": model["label"], "questions": len(questions), "automatic_n": len(valid),
                **{field: statistics.mean(r[field] for r in valid) if valid else None
                   for field in METRIC_FIELDS},
                "haiku_style": statistics.mean(j[objective] for j in scores),
                "haiku_quality": statistics.mean(j["task_quality"] for j in scores),
                "haiku_reward": statistics.mean(j["reward"] for j in scores),
                "delta_style": statistics.mean(j[objective] - b[objective]
                                               for j, b in zip(scores, baseline, strict=True)),
                "delta_quality": statistics.mean(j["task_quality"] - b["task_quality"]
                                                 for j, b in zip(scores, baseline, strict=True)),
                "style_directions": directions([b[objective] for b in baseline],
                                               [j[objective] for j in scores]),
                "quality_directions": directions([b["task_quality"] for b in baseline],
                                                 [j["task_quality"] for j in scores]),
                "empty_final_answers": len(questions) - len(valid),
            }
            summary.append(row)
            for q, score, base, metric in zip(questions, scores, baseline, metrics, strict=True):
                paired.append({"objective": objective, "model": name,
                               "prompt_id": q["prompt_id"], "question": q["question"],
                               **metric, "haiku_style": score[objective],
                               "haiku_quality": score["task_quality"],
                               "delta_style": score[objective] - base[objective],
                               "delta_quality": score["task_quality"] - base["task_quality"]})
    write_json(target / "comparison.summary.json", {
        "questions": len(questions), "rows": summary, "protocol": manifest["protocol"],
        "note": "Both Haiku rubrics score every question, including empty responses. Automatic "
                "text metrics describe nonempty outputs; coverage is reported separately.",
    })
    for filename, values in (("comparison.csv", summary), ("paired-results.csv", paired)):
        with (target / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows({k: json.dumps(v) if isinstance(v, dict) else v
                              for k, v in row.items()} for row in values)
    columns = ["Exp.", "Objetivo", "Modelo", "n auto", "FRE", "Fidelidade", "Haiku S", "Haiku Q"]
    def display(row):
        def number(key):
            return "—" if row[key] is None else f"{row[key]:.3f}"
        return [str(row["experiment"]), manifest["objectives"][row["objective"]]["label"],
                row["label"], str(row["automatic_n"]), number("flesch_ease"),
                number("fidelity"), number("haiku_style"), number("haiku_quality")]
    lines = ["# Common-question cross-evaluation", "", " | ".join(columns),
             " | ".join("---" for _ in columns)]
    lines.extend(" | ".join(display(row)) for row in summary)
    lines.extend(["", f"Haiku: all {len(questions)} questions per row. Automatic metrics: nonempty "
                  "answers only, with coverage in `n auto`. S = style; Q = task quality.", "",
                  "Use changes from each model's original baseline. Models, training, and "
                  "historical generation settings differ between experiments.", ""])
    (target / "comparison.md").write_text("\n".join(lines))
    tex = [r"\begin{table}[htbp]", r"\centering\small", r"\begin{tabular}{lllrrrrr}",
           r"\toprule", " & ".join(columns) + r" \\", r"\midrule"]
    tex.extend(" & ".join(display(row)).replace("—", "--") + r" \\" for row in summary)
    tex.extend([r"\bottomrule", r"\end{tabular}",
                r"\caption{Avaliação cruzada nas mesmas perguntas. S: estilo; Q: cumprimento "
                r"da tarefa. As notas do Haiku incluem todas as respostas; as métricas "
                r"automáticas usam respostas não vazias, com cobertura em $n$ auto.}",
                r"\label{tab:cross-experiment}", r"\end{table}", ""])
    (target / "comparison.tex").write_text("\n".join(tex))
    return summary


def run(root, target, wait=False, install_metrics=False, stages=None):
    from .config import require_api_key

    stages = stages or {"generate", "metrics", "judge", "report"}
    settings = frozen_settings(root, target)
    if "judge" in stages:
        require_api_key(settings)
    metric_python = metric_env = None
    if "metrics" in stages:
        metric_python, metric_env = metric_environment(root, target, install_metrics)
    manifest, questions = read_json(target / "run.json"), records(target / "questions.jsonl")
    if "generate" in stages:
        for name, model in manifest["models"].items():
            if "path" not in model:
                continue
            if checkpoint_signature(Path(model["path"])) != model["signature"]:
                raise ValueError("Model checkpoint changed after preparation")
            path = target / "generations" / f"{name}.jsonl"
            previous = verify_generations(resume_records(path), questions)
            if len(previous) != len(questions):
                runtime = {"python": sys.version, "packages": {
                    package: version(package) for package in ("torch", "transformers")}}
                runtime_path = target / "generation-runtime.json"
                if runtime_path.exists() and read_json(runtime_path) != runtime:
                    raise ValueError("Generation runtime changed; choose a new --output")
                write_json(runtime_path, runtime)
                wait_gpu(target, wait)
                write_json(target / "status.json", {"status": "generating", "model": name})
                settings.training.model = model["path"]
                generate_missing(settings, questions, model["path"], path)
    if "metrics" in stages:
        write_json(target / "status.json", {"status": "automatic_metrics"})
        subprocess.run([str(metric_python), "-m", "rlllmf.cross_metrics", "--target", str(target)],
                       env=metric_env, check=True)
    if "judge" in stages:
        from .training import load_tokenizer

        questions, generations = complete_generations(target)
        tokenizer = load_tokenizer(settings, manifest["models"]["exp2_base"]["path"])
        for objective in manifest["objectives"]:
            write_json(target / "status.json", {"status": "judging", "objective": objective})
            asyncio.run(score_objective(frozen_settings(root, target, objective), target, objective,
                                        questions, generations, tokenizer))
    if "report" in stages:
        write_reports(target)
        write_json(target / "status.json", {"status": "complete", "questions": len(questions)})
        print(f"Comparison table: {target / 'comparison.md'}", flush=True)
    else:
        write_json(target / "status.json", {"status": "selected_stages_complete",
                                          "stages": sorted(stages)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=SPEC)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--run", action="store_true",
                        help="Run inference, metrics and paid judging")
    parser.add_argument("--wait-for-gpu", action="store_true")
    parser.add_argument("--install-metrics", action="store_true",
                        help="Install pinned metric dependencies into a separate cached venv")
    parser.add_argument("--stage", action="append",
                        choices=("generate", "metrics", "judge", "report"),
                        help="Run only selected stages; repeat to select several (requires --run)")
    args = parser.parse_args(argv)
    if args.stage and not args.run:
        parser.error("--stage requires --run")
    lock_path = ROOT / "evaluations/.worker.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another evaluation worker is running") from None
        target = prepare(ROOT, args.spec, args.output, args.csv)
        print(f"Frozen experiment: {target}", flush=True)
        try:
            if args.run:
                run(ROOT, target, args.wait_for_gpu, args.install_metrics,
                    set(args.stage) if args.stage else None)
            else:
                if args.install_metrics:
                    metric_environment(ROOT, target, install=True)
                print("Prepared only: no model inference or Haiku requests.", flush=True)
        except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
            write_json(target / "status.json", {"status": "failed_resumable", "error": str(exc)})
            raise SystemExit(str(exc)) from None
    return 0

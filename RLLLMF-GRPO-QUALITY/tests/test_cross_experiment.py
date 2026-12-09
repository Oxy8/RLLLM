"""Cross-evaluation integrity checks; no model downloads, inference, or paid requests."""

import ast
import asyncio
import csv
import json
import shutil
from pathlib import Path

import pytest

from rlllmf import cross_experiment as cross
from rlllmf.cross_metrics import FUNCTIONS, selected_functions
from rlllmf.judge import JudgeResponseError, OptimismJudge


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    root = tmp_path / "repo"
    root.mkdir()
    (root / "prompts").mkdir()
    (root / "prompts/test.txt").write_text("test rubric")
    (root / ".config").write_text(
        '[api]\nanthropic_api_key="secret-never-export"\n'
        '[judge]\nrubric_path="prompts/test.txt"\n')
    for name in ("cross_experiment.py", "cross_metrics.py", "evaluation.py", "answers.py",
                 "judge.py", "training.py", "style_experiment.py"):
        path = root / "rlllmf" / name
        path.parent.mkdir(exist_ok=True)
        shutil.copy2(cross.ROOT / "rlllmf" / name, path)
    (root / "evaluations").mkdir()
    (root / "evaluations/cross-experiment-requirements.txt").write_text("# fixture\n")
    source = tmp_path / "metric_source.py"
    source.write_text('system_prompt = "Answer clearly and completely."\n')
    benchmark = tmp_path / "benchmark.csv"
    write_csv(benchmark, [{"question": f"Question {i}?", "reference": f"Support {i}.",
                           "base_response": f"Original {i}.", "simple_response": f"Simple {i}.",
                           "erudite_response": f"Erudite {i}."} for i in range(2)])
    spec = cross.SPEC.read_text().replace(
        'csv = "/home/estevan/Downloads/benchmark_responses.csv"', f'csv = "{benchmark}"')
    spec = spec.replace(
        'metric_source = "/home/estevan/Ambientes/minimal_grpo/grpo_flesch_optimized.py"',
        f'metric_source = "{source}"').replace("expected_questions = 100", "expected_questions = 2")
    spec_path = root / "evaluations/cross-experiment.toml"
    spec_path.write_text(spec)
    for relative in ("../RLLLMF-GRPO/runs/conciseness-01/initial_model",
                     "runs/lfm3-simplicity-01/final", "runs/lfm3-erudition-01/final"):
        model = root / relative
        model.mkdir(parents=True)
        (model / "model.safetensors").write_bytes(b"fixture weights; never loaded")
        for name in ("config.json", "tokenizer.json"):
            (model / name).write_text("{}")
    for objective in ("simplicity", "erudition"):
        run = root / f"runs/lfm3-{objective}-01"
        (run / "judge-rubric.txt").write_text(f"Evaluate {objective} and task_quality")
        cross.write_json(run / "trainer_state.json", {"global_step": 1024, "max_steps": 1024})
        save_rows(run / "judge.jsonl", [{"instruction": "Training instruction\n\nUnseen?"}])
    save_rows(root / "data/sciq-register/train.jsonl", [
        {"prompt": [{"role": "user", "content": "Training instruction\n\nUnseen?"}]}])
    target = cross.prepare(root, spec_path)
    return root, spec_path, target


def populate_generations(target):
    manifest = cross.read_json(target / "run.json")
    questions = cross.records(target / "questions.jsonl")
    for name, model in manifest["models"].items():
        if "path" in model:
            save_rows(target / "generations" / f"{name}.jsonl", [
                {"prompt_id": q["prompt_id"], "instruction": q["instruction"],
                 "response": "" if name == "exp2_simple" and i == 1 else f"Answer {name} {i}",
                 "generation_diagnostics": {"empty_final_answer": name == "exp2_simple" and i == 1}}
                for i, q in enumerate(questions)])
    return cross.complete_generations(target)


def test_preparation_freezes_csv_rubrics_and_checkpoints_without_exporting_key(prepared):
    root, spec, target = prepared
    before = (target / "run.json").read_bytes()
    cross.prepare(root, spec)
    assert (target / "run.json").read_bytes() == before
    assert b"secret-never-export" not in before
    assert len(cross.records(target / "questions.jsonl")) == 2
    assert not (target / "generations/exp2_base.jsonl").exists()
    assert (target / "inputs/benchmark_responses.csv").is_file()
    assert cross.read_json(target / "run.json")["training"] is False


def test_preparation_refuses_changed_csv_without_overwriting_previous_input(prepared):
    root, spec, target = prepared
    frozen = (target / "inputs/benchmark_responses.csv").read_bytes()
    # Use the recorded input path rather than any user data.
    import tomllib

    source = Path(tomllib.loads(spec.read_text())["csv"])
    source.write_text(source.read_text().replace("Original 0.", "Changed 0."))
    with pytest.raises(ValueError, match="Frozen cross-experiment"):
        cross.prepare(root, spec)
    assert (target / "inputs/benchmark_responses.csv").read_bytes() == frozen


def test_overlap_detection_compares_questions_despite_different_instruction_prefixes(prepared):
    root, spec, _ = prepared
    save_rows(root / "data/sciq-register/train.jsonl", [
        {"prompt": [{"role": "user", "content": "A different instruction\n\nQUESTION 0?"}]}])
    with pytest.raises(ValueError, match="overlaps recorded LFM training"):
        cross.prepare(root, spec)


def test_changed_checkpoint_cannot_reuse_generations(prepared):
    root, spec, _ = prepared
    (root / "runs/lfm3-simplicity-01/final/model.safetensors").write_bytes(b"new checkpoint")
    with pytest.raises(ValueError, match="Frozen cross-experiment"):
        cross.prepare(root, spec)


def test_duplicate_csv_questions_are_not_counted_as_independent_samples(tmp_path):
    path = tmp_path / "benchmark.csv"
    row = {"question": "Same question?", "reference": "Support.", "base_response": "A",
           "simple_response": "B", "erudite_response": "C"}
    write_csv(path, [row, dict(row, question=" SAME QUESTION? ")])
    with pytest.raises(ValueError, match="unique"):
        cross.read_benchmark(path, "Answer", 2)


def test_resume_preserves_seed_indices_and_recovers_only_interrupted_last_append(prepared):
    _, _, target = prepared
    questions = cross.records(target / "questions.jsonl")
    path = target / "generations/exp2_base.jsonl"
    first = {"prompt_id": questions[0]["prompt_id"], "instruction": questions[0]["instruction"],
             "response": "Previously saved", "generation_diagnostics": {}}
    save_rows(path, [first])
    with path.open("a") as stream:
        stream.write('{"interrupted":')
    calls = []
    def generate(settings, selected, model, *, seed_indices, on_record):
        calls.append(seed_indices)
        for q in selected:
            on_record({"prompt_id": q["prompt_id"], "instruction": q["instruction"],
                       "response": "New answer", "generation_diagnostics": {}})
    rows = cross.generate_missing(None, questions, "fixture", path, generate)
    assert calls == [[1]]
    assert rows[0] == first
    cross.generate_missing(None, questions, "fixture", path, generate)
    assert calls == [[1]]


class Tokenizer:
    def encode(self, text, **kwargs):
        return text.split()


def test_judge_refusal_preserves_valid_peers_and_resumes_without_fabricating_scores(prepared):
    root, _, target = prepared
    questions, generations = populate_generations(target)
    settings = cross.frozen_settings(root, target, "simplicity")
    calls, refuse = [], [True]
    async def request(payload):
        calls.append(payload)
        assert set(payload) == {"instruction", "candidates"}
        if "Question 1?" in payload["instruction"] and refuse[0]:
            raise JudgeResponseError("Fixture refusal")
        return {"scores": [{"id": c["id"], "simplicity": .5, "task_quality": .9,
                            "simplicity_reason": "Style", "task_quality_reason": "Task"}
                           for c in payload["candidates"]]}
    def factory(settings, path, **kwargs):
        return OptimismJudge(settings, path, request=request, **kwargs)
    with pytest.raises(RuntimeError, match="unresolved"):
        asyncio.run(cross.score_objective(settings, target, "simplicity", questions,
                                         generations, Tokenizer(), factory))
    path = target / "judgments/simplicity.scored.jsonl"
    assert len(cross.records(path)) == 1
    refuse[0] = False
    asyncio.run(cross.score_objective(settings, target, "simplicity", questions,
                                     generations, Tokenizer(), factory))
    assert len(cross.records(path)) == 2
    assert len(calls) == 3
    asyncio.run(cross.score_objective(settings, target, "simplicity", questions,
                                     generations, Tokenizer(), factory))
    assert len(calls) == 3


def test_judge_cannot_silently_score_a_shorter_prefix_than_automatic_metrics(prepared):
    root, _, target = prepared
    questions, generations = populate_generations(target)
    settings = cross.frozen_settings(root, target, "simplicity")
    settings.evaluation.max_answer_tokens = 1
    def factory(settings, path, **kwargs):
        async def forbidden(payload):
            pytest.fail("A truncated response must be rejected before an API request")
        return OptimismJudge(settings, path, request=forbidden, **kwargs)
    with pytest.raises(ValueError, match="exceeds the frozen judge cap"):
        asyncio.run(cross.score_objective(settings, target, "simplicity", questions,
                                         generations, Tokenizer(), factory))


def populate_scores(target):
    manifest = cross.read_json(target / "run.json")
    questions, generations = populate_generations(target)
    metric_rows = []
    for name, answers in generations.items():
        for q, answer in zip(questions, answers, strict=True):
            metric_rows.append({"model": name, "prompt_id": q["prompt_id"],
                                "response_sha256": cross.digest(answer["response"].encode()),
                                "metrics": dict.fromkeys(cross.METRIC_FIELDS,
                                                         .7 if answer["response"] else None)})
    save_rows(target / "metrics/scores.jsonl", metric_rows)
    for objective, spec in manifest["objectives"].items():
        scored = []
        for i, q in enumerate(questions):
            judgments = {}
            for name in spec["models"]:
                style, quality = (.8, .7) if name == "exp2_simple" else (.5, .9)
                if not generations[name][i]["response"]:
                    style = quality = 0
                judgments[name] = {objective: style, "task_quality": quality, "reward": style,
                                   objective + "_reason": "Style", "task_quality_reason": "Task"}
            scored.append({"prompt_id": q["prompt_id"], "judgments": judgments,
                           "responses_sha256": cross.response_fingerprint(
                               q, spec["models"], generations, i)})
        save_rows(target / "judgments" / f"{objective}.scored.jsonl", scored)
    return questions, generations


def test_final_table_keeps_all_haiku_pairs_and_reports_automatic_metric_coverage(prepared):
    _, _, target = prepared
    populate_scores(target)
    summary = cross.write_reports(target)
    row = next(r for r in summary if r["model"] == "exp2_simple")
    assert row["questions"] == 2 and row["automatic_n"] == 1
    assert row["haiku_style"] == .4
    assert row["delta_style"] == pytest.approx(-.1)
    assert row["delta_quality"] == pytest.approx(-.55)
    assert row["style_directions"] == {"higher": 1, "equal": 0, "lower": 1}
    assert len(summary) == 8
    assert all((target / f"comparison.{suffix}").is_file() for suffix in ["csv", "md", "tex"])


def test_incomplete_or_changed_results_cannot_produce_a_final_table(prepared):
    _, _, target = prepared
    populate_scores(target)
    path = target / "judgments/erudition.scored.jsonl"
    previous = cross.records(path)
    save_rows(path, previous[:1])
    with pytest.raises(ValueError, match="Incomplete erudition"):
        cross.write_reports(target)
    assert not (target / "comparison.summary.json").exists()
    save_rows(path, previous)
    path = target / "metrics/scores.jsonl"
    rows = cross.records(path)
    rows[0]["response_sha256"] = "different"
    save_rows(path, rows)
    with pytest.raises(ValueError, match="changed responses"):
        cross.write_reports(target)


def test_extracting_metrics_does_not_import_or_execute_experiment1_training_code():
    source = 'raise RuntimeError("training script must not execute")\n_EXEMPT_POS = {"ADP"}\n'
    for name in FUNCTIONS - {"_benchmark_scores"}:
        source += f"def {name}(*args):\n    return 0\n"
    source += "def _benchmark_scores(text):\n    return {\n"
    source += ",\n".join(f'        "{key}": 1' for key in cross.METRIC_FIELDS if key != "fidelity")
    source += ',\n        "grammar_correctness": forbidden_language_tool_call()\n    }\n'
    module, constants = selected_functions(source)
    namespace = dict(constants)
    exec(compile(module, "fixture", "exec"), namespace)
    assert set(namespace["_benchmark_scores"]("text")) == set(cross.METRIC_FIELDS) - {"fidelity"}
    assert not any(isinstance(n, ast.Raise) for n in module.body)

import asyncio
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from rlllmf import style_experiment as style
from rlllmf.config import validate_settings
from rlllmf.data import prepare, sciq_instruction_rows
from rlllmf.judge import (
    JudgeRequestError,
    JudgeResponseError,
    JudgeTruncationError,
    OptimismJudge,
    candidate_score_schema,
)
from tests.test_answers import CharacterTokenizer
from tests.test_core import FakeTokenizer, temporary_settings


def settings_for_styles(tmp_path):
    settings = temporary_settings(tmp_path)
    source = Path(__file__).resolve().parent.parent / "prompts"
    (tmp_path / "prompts").mkdir()
    for name in style.STYLE_EXPERIMENTS:
        shutil.copy2(source / f"{name}-quality.txt", tmp_path / "prompts")
    return settings


@pytest.mark.parametrize("name", style.STYLE_EXPERIMENTS)
def test_style_profile_preserves_curve_and_base_settings_and_has_two_scores(tmp_path, name):
    base = settings_for_styles(tmp_path)
    base.training.model = "runs/imported/checkpoint-512"
    base.judge.quality_softplus_center = .64
    before = base.public_dict()
    selected = style.experiment_settings(base, name)
    assert base.public_dict() == before
    assert selected.training.model == "LiquidAI/LFM3-1.7B"
    assert selected.data.repo_id == "allenai/sciq"
    assert selected.data.train_samples == 500 and selected.data.eval_samples == 100
    assert selected.judge.score_name == name
    assert selected.judge.reward_mode == "quality_softplus"
    assert selected.judge.quality_softplus_center == .64
    assert selected.training.max_steps == base.training.max_steps
    assert selected.training.beta == base.training.beta
    assert selected.evaluation.temperature == base.training.temperature
    schema = candidate_score_schema(["c0"], name, task_quality=True)
    fields = schema["properties"]["scores"]["properties"]["c0"]["properties"]
    assert set(fields) == {name, "task_quality", name + "_reason", "task_quality_reason"}
    selected.judge.rubric_path = str(
        Path(__file__).resolve().parent.parent / f"prompts/{name}-quality.txt"
    )
    selected.judge.reward_mode = "trait_only"
    with pytest.raises(ValueError, match="dual-score"):
        validate_settings(selected)


def test_sciq_preparation_uses_question_only_and_keeps_train_test_disjoint(tmp_path, monkeypatch):
    import datasets

    settings = style.experiment_settings(settings_for_styles(tmp_path), "simplicity")
    support = " ".join(["EXPLANATION_NOT_FOR_THE_MODEL"] * 25)

    def row(question):
        return {"question": question, "support": support, "correct_answer": "SECRET_CORRECT",
                "distractor1": "SECRET_WRONG"}

    training = [row("What is energy?"), row("What is light?"),
                {"question": "Excluded?", "support": "too short"}]
    testing = [row("What is energy?"), row("What is mass?")]
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **kw: {
        "train": training, "test": testing,
    })
    report = prepare(settings, tokenizer=FakeTokenizer())
    directory = settings.path(settings.data.output_dir)
    train = [json.loads(line) for line in (directory / "train.jsonl").read_text().splitlines()]
    test = [json.loads(line) for line in (directory / "eval.jsonl").read_text().splitlines()]
    assert report["repo_id"] == "allenai/sciq"
    assert len(train) == 1 and len(test) == 2
    assert {r["prompt_id"] for r in train}.isdisjoint(r["prompt_id"] for r in test)
    text = json.dumps(train + test)
    assert all(secret not in text for secret in ("SECRET_CORRECT", "SECRET_WRONG",
                                                "EXPLANATION_NOT_FOR_THE_MODEL", "Excluded?"))
    assert "single textual paragraph" in text
    with pytest.raises(ValueError, match="SciQ"):
        sciq_instruction_rows([{"question": "question", "support": None}])


def test_smoke_resumes_judging_identical_answers_without_generation(tmp_path, monkeypatch):
    from datasets import Dataset

    settings = settings_for_styles(tmp_path)
    questions = [{"prompt_id": hashlib.sha256(text.encode()).hexdigest(),
                  "prompt": [{"role": "user", "content": text}]} for text in ("Q1", "Q2")]
    data = Dataset.from_list(questions)
    generation_calls, requests = [], []
    fail = {"remaining": True}
    monkeypatch.setattr(style, "ensure_science_data", lambda settings: None)
    monkeypatch.setattr(style.evaluation, "selected_data", lambda settings, limit: data)
    monkeypatch.setattr(style.evaluation, "require_gpu", lambda: None)
    monkeypatch.setattr(style.evaluation, "load_tokenizer", lambda *a: CharacterTokenizer())

    def generate(settings, rows, model, *, seed_indices, on_record):
        generation_calls.append(list(seed_indices))
        records = []
        for row in rows:
            record = {"prompt_id": row["prompt_id"], "instruction": row["prompt"][0]["content"],
                      "response": "A scientific answer.", "generated_tokens": 30,
                      "generation_diagnostics": {"hit_token_limit": False,
                                                 "answer_truncated_for_judge": False}}
            on_record(record)
            records.append(record)
        return records

    def judge_factory(profile, *args, **kwargs):
        name = profile.judge.score_name

        async def request(payload):
            requests.append((name, payload))
            if name == "erudition" and fail["remaining"]:
                fail["remaining"] = False
                raise JudgeRequestError("Simulated provider outage")
            return {"scores": [{"id": r["id"], name: .8, "task_quality": .75,
                                name + "_reason": "Style evidence.",
                                "task_quality_reason": "Task evidence."}
                               for r in payload["candidates"]]}

        return OptimismJudge(profile, *args, request=request, **kwargs)

    monkeypatch.setattr(style.evaluation, "generate_answers", generate)
    monkeypatch.setattr(style, "OptimismJudge", judge_factory)
    target = tmp_path / "smoke"
    with pytest.raises(JudgeRequestError, match="outage"):
        style.smoke(settings, limit=2, output=str(target))
    saved = (target / "generations.jsonl").read_bytes()
    assert len(generation_calls) == 1
    assert (target / "simplicity/answers.jsonl").is_file()
    # A later edit must not silently alter the saved evaluation's rubric or reward curve.
    settings.judge.quality_softplus_center = .5
    (tmp_path / "prompts/erudition-quality.txt").write_text("A later rubric edit.")
    style.smoke(settings, output=str(target), resume=True)
    assert (target / "generations.jsonl").read_bytes() == saved
    assert len(generation_calls) == 1
    assert len([r for r in requests if r[0] == "simplicity"]) == 2
    assert len([r for r in requests if r[0] == "erudition"]) == 3
    summary = json.loads((target / "summary.json").read_text())
    assert summary["training"] is False and summary["same_answers_for_both_rubrics"]
    for name in style.STYLE_EXPERIMENTS:
        result = summary["objectives"][name]
        assert result["task_quality"] == {"mean": .75, "min": .75, "median": .75, "max": .75}
        assert result["mean_combined_reward"] == pytest.approx(.7520483628553077)
        assert result["quality_sensitivity"]["0.75"] == pytest.approx(1)
        assert result["reward_parameters"]["quality_softplus_center"] == .65
    assert "test-key" not in (target / "smoke-run.json").read_text()
    assert (target / "comparison.csv").is_file()
    with pytest.raises(ValueError, match="exists"):
        style.smoke(settings, limit=2, output=str(target))


def test_quality_review_flags_are_strictly_above_point_three(tmp_path):
    def record(quality):
        return {"prompt_id": "id", "instruction": "task", "response": "answer",
                "judgment": {"task_quality": quality, "reward": .1,
                             "simplicity": .8, "erudition": .2}}

    result = style._write_comparison(tmp_path, {"simplicity": [record(.6)],
                                               "erudition": [record(.9)]})
    assert result["quality_disagreements_gt_0.3"] == []
    result = style._write_comparison(tmp_path, {"simplicity": [record(.5)],
                                               "erudition": [record(.9)]})
    assert result["quality_disagreements_gt_0.3"] == ["id"]


def test_interrupted_generation_append_preserves_completed_records(tmp_path):
    p = tmp_path / "generations.jsonl"
    p.write_bytes(b'{"prompt_id": "first"}\n{"prompt')
    assert style._saved_generations(p) == [{"prompt_id": "first"}]
    assert p.read_bytes() == b'{"prompt_id": "first"}\n'
    p.write_bytes(b'{"prompt_id": "first"}')
    assert style._saved_generations(p) == [{"prompt_id": "first"}]
    assert p.read_bytes().endswith(b"\n")


def test_style_smoke_dry_run_makes_no_requests_or_output(tmp_path, monkeypatch, capsys):
    settings = settings_for_styles(tmp_path)
    monkeypatch.setattr(style, "ensure_science_data", lambda s: pytest.fail("No downloads"))
    style.smoke(settings, limit=50, output="runs/dry-run", dry_run=True)
    plan = json.loads(capsys.readouterr().out)
    assert plan["normally_judge_requests"] == 100
    assert plan["model"] == "LiquidAI/LFM3-1.7B"
    assert plan["training"] is False
    assert plan["quality_sensitivity"]["0.75"] == pytest.approx(1)
    assert not (tmp_path / "runs").exists()
    settings.judge.quality_softplus_sharpness = 10000
    assert style.quality_sensitivity(settings, 1) == 0


@pytest.mark.parametrize("failures", [0, 1, 3])
def test_truncated_judgments_retry_without_repeating_valid_peer_requests(tmp_path, failures):
    settings = style.experiment_settings(settings_for_styles(tmp_path), "simplicity")
    calls = []

    async def request(payload):
        question = payload["instruction"]
        calls.append(question)
        if question == "Q1" and calls.count("Q1") <= failures:
            raise JudgeTruncationError("Simulated malformed response at max_tokens")
        return {"scores": [{"id": c["id"], "simplicity": .8, "task_quality": .9,
                            "simplicity_reason": "Simple language.",
                            "task_quality_reason": "Fulfills the task."}
                           for c in payload["candidates"]]}

    judge = OptimismJudge(settings, request=request, tokenizer=CharacterTokenizer())
    try:
        operation = style.score_with_truncation_retries(
            judge, [("Q1", ["answer one"]), ("Q2", ["answer two"])], [None, None]
        )
        if failures == 3:
            with pytest.raises(JudgeTruncationError, match="after 3"):
                asyncio.run(operation)
            assert judge.db.execute("SELECT COUNT(*) FROM judgments").fetchone()[0] == 1
        else:
            results = asyncio.run(operation)
            assert len(results) == 2 and all(r[0]["simplicity"] == .8 for r in results)
            assert judge.db.execute("SELECT COUNT(*) FROM judgments").fetchone()[0] == 2
        assert calls.count("Q2") == 1
        assert calls.count("Q1") == min(failures + 1, 3)
    finally:
        judge.close()


@pytest.mark.parametrize("error_type", [JudgeRequestError, JudgeResponseError])
def test_smoke_truncation_retry_does_not_retry_access_errors_or_refusals(tmp_path, error_type):
    settings = style.experiment_settings(settings_for_styles(tmp_path), "simplicity")
    calls = []

    async def request(payload):
        calls.append(payload)
        raise error_type("Simulated failure")

    judge = OptimismJudge(settings, request=request, tokenizer=CharacterTokenizer())
    try:
        with pytest.raises(error_type, match="Simulated failure"):
            asyncio.run(style.score_with_truncation_retries(
                judge, [("Q1", ["answer one"])], [None]
            ))
        assert len(calls) == 1
        assert judge.db.execute("SELECT COUNT(*) FROM judgments").fetchone()[0] == 0
    finally:
        judge.close()

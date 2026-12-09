import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from rlllmf.config import (
    APISettings,
    DataSettings,
    EvaluationSettings,
    JudgeSettings,
    Settings,
    TrainingSettings,
)
from rlllmf.judge import OptimismJudge
from tests.test_answers import CharacterTokenizer

HERE = Path(__file__).resolve().parents[1] / "plots"
sys.path.insert(0, str(HERE))
SPEC = importlib.util.spec_from_file_location(
    "quality_backfill", HERE / "evaluate_missing_quality.py"
)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def example_model(root):
    source = root / "source"
    source.mkdir()
    row = {"instruction": "Question", "responses": ["answer A", "answer B"],
           "generation_diagnostics": [{"answer_truncated_for_judge": False}] * 2}
    group_hash = hashlib.sha256(json.dumps(
        [row["instruction"], row["responses"]], ensure_ascii=False
    ).encode()).hexdigest()
    (source / "judge.jsonl").write_text(json.dumps(row) + "\n")
    model = {"sources": [{"run": str(source)}], "points": [
        {"source_run": source.name, "source_line": 1, "source_step": 1, "step": 1,
         "group_hash": group_hash, "task_quality": None} for _ in range(2)]}
    return model


def test_collect_jobs_reuses_exact_saved_text_and_excludes_scored_answers(tmp_path):
    model = example_model(tmp_path)
    jobs = audit.collect_jobs(model, "rubric-hash", "judge-model")
    assert len(jobs) == 1
    assert jobs[0]["responses"] == ["answer A", "answer B"]
    assert jobs[0]["instruction"] == "Question"
    changed = audit.collect_jobs(model, "other-rubric", "judge-model")
    assert jobs[0]["job_id"] != changed[0]["job_id"]
    for point in model["points"]:
        point["task_quality"] = .8
    assert audit.collect_jobs(model, "rubric-hash", "judge-model") == []


def test_api_audit_saves_only_quality_and_resume_makes_no_new_requests(tmp_path):
    model = example_model(tmp_path)
    jobs = audit.collect_jobs(model, "rubric-hash", "judge-model")
    (tmp_path / "rubric.txt").write_text("Two scores.")
    settings = Settings(
        root=tmp_path, api=APISettings(anthropic_api_key="test-key"),
        judge=JudgeSettings(score_name="childishness", reward_mode="quality_softplus",
                            rubric_path="rubric.txt", cache_path="judge.sqlite3"),
        data=DataSettings(), training=TrainingSettings(), evaluation=EvaluationSettings(),
    )
    calls = []

    async def request(payload):
        calls.append(payload)
        return {"scores": [{"id": c["id"], "childishness": .99, "task_quality": .85,
                            "childishness_reason": "Unused new style score.",
                            "task_quality_reason": "Task fulfilled."}
                           for c in payload["candidates"]]}

    def factory(s, path, **kwargs):
        return OptimismJudge(s, path, request=request, **kwargs)

    output = tmp_path / "audit"
    output.mkdir()
    audit.run_jobs(settings, jobs, output, CharacterTokenizer(), judge_factory=factory)
    saved = [json.loads(line) for line in (output / "quality.jsonl").read_text().splitlines()]
    assert len(saved) == 1 and len(saved[0]["judgments"]) == 2
    assert all(j["task_quality"] == .85 for j in saved[0]["judgments"])
    assert all("childishness" not in j and "reward" not in j for j in saved[0]["judgments"])
    before = (output / "quality.jsonl").read_bytes()
    audit.run_jobs(settings, jobs, output, CharacterTokenizer(), judge_factory=factory)
    assert len(calls) == 1
    assert (output / "quality.jsonl").read_bytes() == before
    assert json.loads((output / "progress.json").read_text())["answers_scored"] == 2

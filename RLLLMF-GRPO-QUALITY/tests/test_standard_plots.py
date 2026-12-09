import importlib.util
import json
import math
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "plots/generate_plots.py"
SPEC = importlib.util.spec_from_file_location("standard_plots", SCRIPT)
plots = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plots)


def make_run(root, name, visits, *, explicit=False, quality=False):
    """Visits are (step, score, final-length); repeated steps model an interrupted replay."""
    run = root / name
    run.mkdir()
    (run / "final").mkdir()
    (run / "final/model.safetensors").touch()
    config = {"settings": {"training": {
        "micro_batch_size": 1, "gradient_accumulation_steps": 2,
        "num_generations": 2, "model": "test-model", "max_answer_tokens": 64,
    }}}
    (run / "run.json").write_text(json.dumps(config))
    (run / "judge-rubric.txt").write_text("A saved rubric.")
    groups, logs, counters = [], {}, []
    for step, score, length in visits:
        judgments = [{"childishness": score} for _ in range(2)]
        if quality:
            for j in judgments:
                j["task_quality"] = .8
        group = {"instruction": f"Question {step}", "responses": [f"Answer {score}"] * 2,
                 "judgments": judgments, "generation_diagnostics": [
            {"final_answer_tokens": length, "judge_answer_tokens": min(length, 64),
             "generated_tokens": length + 10, "answer_truncated_for_judge": length > 64,
             "hit_token_limit": False} for _ in range(2)]}
        if explicit:
            group["training_step"] = step
        groups.append(group)
        log = {"step": step, "reward": score, "entropy": step / 10,
               "completions/mean_length": length + 10}
        if quality:
            log.update({"judge/childishness": score, "judge/task_quality": .8})
        logs[step] = log
        counters.append({"step": step})
    (run / "judge.jsonl").write_text("".join(json.dumps(g) + "\n" for g in groups))
    (run / "memory.jsonl").write_text("".join(json.dumps(g) + "\n" for g in counters))
    state = {"global_step": max(logs), "max_steps": max(logs),
             "log_history": [logs[s] for s in sorted(logs)]}
    (run / "trainer_state.json").write_text(json.dumps(state))
    return run


def segment(name, first, last, offset=0, quality=False):
    return {"run": name, "state": "trainer_state.json", "first": first,
            "last": last, "offset": offset, "quality": quality}


def model_spec(segments, steps, dual=False):
    spec = {"title": "Test experiment", "objective": "childishness",
            "segments": segments, "expected_steps": steps}
    if dual:
        spec["quality_start_after"] = 2
    return spec


def test_legacy_restart_alignment_keeps_final_branch_and_checks_tokens(tmp_path):
    make_run(tmp_path, "legacy", [(1, .1, 10), (2, .2, 20), (2, .7, 40), (3, .8, 50)])
    spec = model_spec([segment("legacy", 1, 3)], 3)
    data = plots.load_model(spec, tmp_path, {})
    assert [r["step"] for r in data["history"]] == [1, 2, 3]
    assert [r["objective_mean"] for r in data["history"]] == [.1, .7, .8]
    assert len(data["points"]) == 6
    assert data["sources"][0]["excluded_replayed_or_abandoned_groups"] == 1
    assert data["history"][1]["answer_tokens_mean"] == 40


def test_continuous_lineage_has_no_invented_early_quality_or_extra_updates(tmp_path):
    make_run(tmp_path, "parent", [(1, .1, 10), (2, .2, 20), (3, .9, 90)])
    make_run(tmp_path, "quality", [(1, .95, 95), (1, .3, 30), (2, .4, 40)],
             explicit=True, quality=True)
    spec = model_spec([segment("parent", 1, 2), segment("quality", 1, 2, 2, True)], 4, True)
    data = plots.load_model(spec, tmp_path, {})
    assert [r["step"] for r in data["history"]] == [1, 2, 3, 4]
    assert [r["objective_mean"] for r in data["history"]] == [.1, .2, .3, .4]
    assert [r["quality_mean"] for r in data["history"]] == [None, None, .8, .8]
    assert len(data["points"]) == 8
    assert data["sources"][1]["excluded_replayed_or_abandoned_groups"] == 1
    assert [r["entropy"] for r in data["history"]] == [.1, .2, .1, .2]


@pytest.mark.parametrize("tamper", ["score", "tokens", "quality", "legacy_count"])
def test_bad_alignment_fails_instead_of_silently_plotting_wrong_data(tmp_path, tamper):
    run = make_run(tmp_path, "run", [(1, .2, 10)], quality=True)
    path = run / "judge.jsonl"
    row = json.loads(path.read_text())
    if tamper == "score":
        row["judgments"][0]["childishness"] = .9
    elif tamper == "tokens":
        row["generation_diagnostics"][0]["generated_tokens"] = 99
    elif tamper == "quality":
        row["judgments"][0]["task_quality"] = .1
    path.write_text(json.dumps(row) + "\n")
    if tamper == "legacy_count":
        with path.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="alignment|aligned"):
        plots.load_model(model_spec([segment("run", 1, 1, quality=True)], 1), tmp_path, {})


def test_incomplete_experiment_is_a_placeholder(tmp_path):
    with pytest.raises(plots.IncompleteRun):
        plots.load_model(model_spec([segment("future", 1, 1024)], 1024), tmp_path, {})


def test_missing_quality_is_not_smoothed_as_zero_and_equal_length_bins_work():
    np, _ = plots.plotting_modules(SCRIPT.parent.parent)
    average, low, high = plots.rolling([None, None, .5, 1], 2, np)
    assert math.isnan(average[0]) and math.isnan(average[1])
    assert average[2:] == [.5, .75]
    assert low[3] == pytest.approx(.55) and high[3] == pytest.approx(.95)
    points = [{"answer_tokens": 0, "objective_score": .5} for _ in range(16)]
    bins = plots.length_bins(points, "objective_score", 20, np)
    assert len(bins) == 1 and bins[0]["answers"] == 16
    assert bins[0]["mean_tokens"] == 0 and bins[0]["mean_score"] == .5


def test_real_render_exports_requested_plots_and_complete_csvs(tmp_path):
    make_run(tmp_path, "parent", [(1, .1, 10), (2, .2, 20)])
    make_run(tmp_path, "quality", [(1, .3, 30), (2, .4, 40)], explicit=True, quality=True)
    data = plots.load_model(model_spec([
        segment("parent", 1, 2), segment("quality", 1, 2, 2, True),
    ], 4, True), tmp_path, {})
    np, plt = plots.plotting_modules(SCRIPT.parent.parent)
    output = tmp_path / "output"
    summary = plots.render_model(data, output, 2, 2,
                                 {"entropy": 1, "length": 100, "answer_tokens": 100}, np, plt)
    assert len(summary["figures"]) == 6
    assert len(list(output.glob("*.png"))) == 6
    assert len(list(output.glob("*.svg"))) == 6
    assert len(list(output.glob("*.pdf"))) == 6
    assert all(p.stat().st_size > 1000 for p in output.glob("*.png"))
    assert summary["missing_quality_steps"] == 2
    assert summary["quality_scored_answers"] == 4
    assert len((output / "per-step.csv").read_text().splitlines()) == 5
    assert len((output / "per-answer.csv").read_text().splitlines()) == 9


def test_non_score_axes_can_show_small_changes_without_clipping_larger_runs():
    small = {"history": [{"entropy": .6, "answer_tokens_mean": 12}],
             "points": [{"answer_tokens": 20}]}
    large = {"history": [{"entropy": 8, "answer_tokens_mean": 2000}],
             "points": [{"answer_tokens": 4000}]}
    individual = plots.axis_limits([small])
    shared = plots.axis_limits([small, large])
    assert .6 < individual["entropy"] < 1
    assert shared["entropy"] > 8
    assert individual["length"] < shared["length"]
    assert shared["answer_tokens"] > 4000


def test_retrospective_quality_fills_gap_without_rewriting_objective(tmp_path):
    make_run(tmp_path, "parent", [(1, .1, 10), (2, .2, 20)])
    spec = model_spec([segment("parent", 1, 2)], 2)
    model = plots.load_model(spec, tmp_path, {})
    original = [p["objective_score"] for p in model["points"]]
    audit = tmp_path / "quality.jsonl"
    entries = []
    for step in (1, 2):
        point = next(p for p in model["points"] if p["step"] == step)
        entries.append({"source_run": point["source_run"], "source_line": point["source_line"],
                        "group_hash": point["group_hash"],
                        "judgments": [{"task_quality": .9}] * 2})
    audit.write_text("".join(json.dumps(row) + "\n" for row in entries))
    plots.apply_quality_backfill(model, audit)
    assert [r["quality_mean"] for r in model["history"]] == [.9, .9]
    assert all(p["quality_origin"] == "retrospective" for p in model["points"])
    assert [p["objective_score"] for p in model["points"]] == original
    entries[0]["group_hash"] = "wrong"
    audit.write_text(json.dumps(entries[0]) + "\n")
    with pytest.raises(ValueError, match="changed"):
        plots.apply_quality_backfill(plots.load_model(spec, tmp_path, {}), audit)


def test_step_snapshot_uses_only_requested_prefix_without_a_final_model(tmp_path):
    run = make_run(tmp_path, "live", [(1, .2, 10), (2, .3, 20), (3, .9, 2000)],
                   explicit=True, quality=True)
    (run / "final/model.safetensors").unlink()
    state = json.loads((run / "trainer_state.json").read_text())
    state["max_steps"] = 4
    (run / "trainer_state.json").write_text(json.dumps(state))
    checkpoint = run / "checkpoint-2"
    checkpoint.mkdir()
    (checkpoint / "trainer_state.json").write_text(json.dumps({
        **state, "global_step": 2, "log_history": state["log_history"][:2],
    }))
    spec = model_spec([segment("live", 1, 4, quality=True)], 4)
    model = plots.load_model(spec, tmp_path, {}, through_step=2)
    assert [r["step"] for r in model["history"]] == [1, 2]
    assert len(model["points"]) == 4
    assert max(p["answer_tokens"] for p in model["points"]) == 20
    assert model["snapshot_through_step"] == 2 and model["training_target"] == 4
    assert model["sources"][0]["state"].endswith("checkpoint-2/trainer_state.json")
    assert spec["expected_steps"] == 4 and spec["segments"][0]["last"] == 4
    with pytest.raises(plots.IncompleteRun):
        plots.load_model(spec, tmp_path, {})


def test_step_snapshot_does_not_invent_unrecorded_steps(tmp_path):
    make_run(tmp_path, "short", [(1, .2, 10)], explicit=True)
    spec = model_spec([segment("short", 1, 3)], 3)
    with pytest.raises(plots.IncompleteRun, match="reaches step 3"):
        plots.load_model(spec, tmp_path, {}, through_step=3)

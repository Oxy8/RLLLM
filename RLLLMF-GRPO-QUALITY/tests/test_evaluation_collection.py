import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'evaluations/run_evaluations.py'
SPEC = importlib.util.spec_from_file_location('evaluation_collection', SCRIPT)
collection = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(collection)


def question(i):
    return {'prompt_id': str(i), 'prompt': [{'role': 'user', 'content': f'Question {i}'}]}


def test_held_out_selection_avoids_calibration_half_and_training_overlap(tmp_path):
    path = tmp_path / 'data/lfm3/eval.jsonl'
    path.parent.mkdir(parents=True)
    collection.write_rows(path, [question(i) for i in range(100)])
    chosen, _ = collection.question_pool(tmp_path, 'alpacafarm', set())
    assert [r['prompt_id'] for r in chosen] == [str(i) for i in range(50, 100)]
    chosen, _ = collection.question_pool(tmp_path, 'alpacafarm', {'question 51'})
    assert len(chosen) == 50
    assert '51' not in {r['prompt_id'] for r in chosen}
    assert len({r['prompt_id'] for r in chosen}) == 50


def test_gpu_gate_requires_training_exit_even_when_vram_is_free(monkeypatch):
    monkeypatch.setattr(collection, 'active_training', lambda: [123])
    monkeypatch.setattr(collection.subprocess, 'run',
                        lambda *a, **k: SimpleNamespace(stdout='14000\n'))
    assert collection.gpu_state()['ready'] is False
    with pytest.raises(RuntimeError, match='busy'):
        collection.wait_gpu(False)
    monkeypatch.setattr(collection, 'active_training', lambda: [])
    assert collection.gpu_state()['ready'] is True
    monkeypatch.setattr(collection.subprocess, 'run',
                        lambda *a, **k: SimpleNamespace(stdout='900\n'))
    assert collection.gpu_state()['ready'] is False


def test_partial_trained_generations_resume_with_original_seed_indices(tmp_path, monkeypatch):
    import rlllmf.evaluation as evaluation

    data = [question(i) for i in range(3)]
    path = tmp_path / 'trained.generations.jsonl'
    collection.write_rows(path, [{'prompt_id': '0', 'instruction': 'Question 0',
                                  'response': 'Previously saved'}])
    calls = []

    def fake_generate(settings, selected, model, *, seed_indices, on_record):
        calls.append(seed_indices)
        for row in selected:
            on_record({'prompt_id': row['prompt_id'], 'instruction': collection.text_of(row),
                       'response': 'New answer'})

    monkeypatch.setattr(evaluation, 'generate_answers', fake_generate)
    output = collection.saved_trained(None, data, 'model', path)
    assert calls == [[1, 2]]
    assert output[0]['response'] == 'Previously saved'
    assert [r['prompt_id'] for r in output] == ['0', '1', '2']
    before = path.read_bytes()
    collection.saved_trained(None, data, 'model', path)
    assert len(calls) == 1
    assert path.read_bytes() == before
    assert len([json.loads(line) for line in path.read_text().splitlines()]) == 3


def test_changed_weights_cannot_reuse_saved_evaluation(tmp_path, monkeypatch):
    target = tmp_path / 'experiment'
    target.mkdir()
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'model.safetensors').write_bytes(b'changed weights')
    collection.write(target / 'comparison-run.json', {
        'trained_model': str(model), 'trained_weights_signature': {'old': [1, 2, 3]},
    })
    collection.write_rows(target / 'questions.jsonl', [question(0)])
    monkeypatch.setattr(collection, 'HERE', tmp_path)
    monkeypatch.setattr(collection, 'frozen_settings', lambda *a: None)
    with pytest.raises(ValueError, match='weights changed'):
        collection.evaluate_one(tmp_path, 'experiment', {}, False)

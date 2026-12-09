#!/usr/bin/env python3
"""Organize and resume paired held-out evaluations; wait for training before GPU use."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'plots'))


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def write_rows(path, values):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in values))


def normalized(text):
    return ' '.join(text.casefold().split())


def text_of(row):
    if 'instruction' in row:
        return row['instruction']
    return '\n\n'.join(m['content'] for m in row.get('prompt', []))


def exclusions(project):
    """Project RL questions and reserved/used SFT questions, without loading weights."""
    excluded = set()
    for base in (project, project.parent / 'RLLLMF-GRPO'):
        for name in ('data/lfm3/train.jsonl', 'data/sciq-register/train.jsonl',
                     'data/childishness-sft/pool.jsonl', 'data/childishness-sft/examples.jsonl'):
            path = base / name
            if path.exists():
                excluded.update(normalized(text_of(row)) for row in rows(path))
    # Also check actual recorded RL prompts in the selected histories, in case data was rebuilt.
    manifest = read(project / 'plots/experiments.json')
    sources = {(project / s['run']).resolve() for spec in manifest.values()
               for s in spec['segments']}
    for source in sources:
        path = source / 'judge.jsonl'
        if path.exists():
            with path.open() as stream:
                for line in stream:
                    if line.strip():
                        excluded.add(normalized(json.loads(line)['instruction']))
    return excluded


def question_pool(project, dataset, excluded):
    source = project / ('data/sciq-register/eval.jsonl' if dataset == 'sciq'
                        else 'data/lfm3/eval.jsonl')
    candidates = rows(source)
    # Prior rubric calibrations used the first 50. Use the other half of the held-out pool.
    preferred = candidates[50:] + candidates[:50]
    chosen, seen = [], set()
    for row in preferred:
        text = normalized(text_of(row))
        if text in excluded or text in seen:
            continue
        seen.add(text)
        chosen.append(row)
        if len(chosen) == 50:
            break
    if len(chosen) != 50:
        raise ValueError(f'Only {len(chosen)} uncontaminated held-out questions in {source}')
    return chosen, {'path': str(source), 'sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                    'selection': 'last 50 first; exclude normalized RL/SFT overlaps'}


def completed(source):
    path = source / 'trainer_state.json'
    if not path.exists() or not any((source / 'final').glob('*.safetensors')):
        return False
    state = read(path)
    return state['global_step'] == state['max_steps']


def canonical_model(value, project):
    value = str(value).replace('/Ambientes/rlllmf/', '/Ambientes/RLLLMF-GRPO/')
    path = Path(value)
    return str((project / path).resolve())


def inventory(project, specs):
    result = []
    targets = {canonical_model(spec['trained'], project): name for name, spec in specs.items()}
    for base in (project, project.parent / 'RLLLMF-GRPO'):
        for path in sorted((base / 'runs').rglob('comparison.summary.json')):
            summary = read(path)
            comparisons = path.parent / 'comparison.jsonl'
            pairs = rows(comparisons) if comparisons.exists() else []
            model = canonical_model(summary.get('trained_model', ''), project)
            selected = targets.get(model)
            valid = (len(pairs) == summary.get('examples')
                     and len({r.get('prompt_id') for r in pairs}) == len(pairs)
                     and all(len(r.get('responses', [])) == 2
                             and len(r.get('judgments', [])) == 2 for r in pairs))
            result.append({'source': str(path.parent), 'examples': len(pairs),
                           'score_name': (summary.get('score_name')
                                          or summary.get('judge_settings', {}).get('score_name')
                                          or summary.get('settings', {}).get('judge', {}).get(
                                              'score_name')
                                          or (pairs[0].get('score_name') if pairs else None)
                                          or 'optimism'),
                           'baseline_model': summary.get('baseline_model'),
                           'trained_model': summary.get('trained_model'),
                           'selected_model': selected, 'paired_records_valid': valid,
                           'eligible': selected is not None and valid,
                           'reason': 'eligible' if selected and valid else
                                     'different trained model/objective' if not selected else
                                     'incomplete or invalid paired records'})
    return result


def refresh_index(specs):
    lines = ['# Held-out model evaluations', '',
             'Each comparison uses the original instruction-tuned LFM3 baseline and the final',
             'trained model on the same 50 questions, with identical decoding settings and',
             "each experiment's frozen judging rubric. No style instruction is added.", '',
             '| Model | State | Paired questions |', '| --- | --- | ---: |']
    for name, spec in specs.items():
        target = HERE / name
        path = target / 'status.json'
        status = read(path) if path.exists() else {'status': 'not_prepared', 'examples': 0}
        lines.append(f"| [{spec['title']}]({name}/README.md) | {status['status']} | "
                     f"{status.get('examples', 0)} |")
    lines.extend(['', 'Run or resume after waiting for current training:', '', '```bash',
                  'scripts/container-python evaluations/run_evaluations.py --run --wait-for-gpu',
                  '```', '', 'Without `--run`, the script only inventories and prepares files.',
                  'The GPU gate checks active rlllmf training processes and requires at least',
                  '10 GiB free VRAM before loading an inference model. It never stops training.',
                  'Results and partial generations are preserved; rerunning completes missing',
                  'questions and reuses valid baseline generations and judge cache entries.', '',
                  'Each model folder contains frozen questions/settings/rubric, both generation',
                  'files, paired scores and explanations, an HTML viewer, and a summary once done.',
                  'Generated artifacts are gitignored; scripts and README files remain tracked.',
                  '',
                  'AlpacaFarm validation questions are used for the four historical models;',
                  'SciQ test questions are used for simplicity/erudition. The last 50 of each',
                  'prepared pool are preferred to avoid the first-50 rubric calibrations.',
                  'All selected questions are checked against saved project RL and SFT prompts.',
                  'Generation settings are frozen from each run; they may differ between runs.',
                  'One answer per model per question is generated; both receive the same rubric.',
                  'Thinking is excluded from judge input. Stored diagnostics report any limits.',
                  '', 'See `existing-evaluations.json` for the inventory of prior comparisons.',
                  'The two existing 100-question optimism comparisons are outside this selection.',
                  'Rubric-calibration audits and baseline-only smoke tests are not final-model',
                  'comparisons. Future, untrained erudition remains a placeholder.', ''])
    (HERE / 'README.md').write_text('\n'.join(lines))


def prepare(project, specs):
    excluded = exclusions(project)
    pools = {}
    old = inventory(project, specs)
    write(HERE / 'existing-evaluations.json', old)
    for name, spec in specs.items():
        target = HERE / name
        target.mkdir(parents=True, exist_ok=True)
        source = (project / spec['run']).resolve()
        summary = target / 'comparison.summary.json'
        if summary.exists():
            n = read(summary)['examples']
            if n >= 50 and len(rows(target / 'comparison.jsonl')) == n:
                write(target / 'status.json', {'status': 'complete', 'examples': n})
                continue
        if not (source / 'run.json').exists():
            write(target / 'status.json', {'status': 'awaiting_training', 'examples': 0})
            (target / 'README.md').write_text(
                f"# {spec['title']}\n\nAwaiting a trained final model.\n")
            continue
        if spec['dataset'] not in pools:
            pools[spec['dataset']] = question_pool(project, spec['dataset'], excluded)
        questions, origin = pools[spec['dataset']]
        qpath = target / 'questions.jsonl'
        if qpath.exists():
            if rows(qpath) != questions:
                raise ValueError(f'Frozen questions changed: {target}')
        else:
            write_rows(qpath, questions)
        rubric = (source / 'judge-rubric.txt').read_bytes()
        rpath = target / 'judge-rubric.txt'
        if rpath.exists() and rpath.read_bytes() != rubric:
            raise ValueError(f'Frozen rubric changed: {target}')
        rpath.write_bytes(rubric)
        frozen = read(source / 'run.json')['settings']
        metadata = {
            'baseline_model': str((project / spec['baseline']).resolve()),
            'trained_model': str((project / spec['trained']).resolve()),
            'examples': 50, 'settings': frozen,
            'question_source': origin,
            'rubric_sha256': hashlib.sha256(rubric).hexdigest(),
            'training': False, 'baseline_definition': 'original instruction-tuned LFM3-1.7B',
        }
        mpath = target / 'comparison-run.json'
        if mpath.exists():
            existing = read(mpath)
            if any(existing[k] != metadata[k] for k in
                   ('baseline_model', 'trained_model', 'examples', 'rubric_sha256')):
                raise ValueError(f'Frozen evaluation metadata changed: {target}')
        else:
            write(mpath, metadata)
        candidates = [r for r in old if r['eligible'] and r['selected_model'] == name]
        if candidates:
            raise ValueError('An existing matching comparison needs review before new generation')
        write(target / 'status.json', {'status': 'ready' if completed(source)
                                      else 'awaiting_training_completion', 'examples': 0,
                                      'planned_questions': 50})
        (target / 'README.md').write_text(
            f"# {spec['title']}\n\n50 held-out {spec['dataset']} questions.\n\n"
            'Baseline: original instruction-tuned LiquidAI/LFM3-1.7B.\n'
            'Trained: final model of the selected continuous history.\n'
            'Both receive identical questions, decoding settings, and the frozen rubric.\n\n'
            '- [Comparison viewer](comparison.html)\n'
            '- [Summary](comparison.summary.json)\n'
            '- [All paired answers and scores](comparison.jsonl)\n'
            '- [Current status](status.json)\n')
    refresh_index(specs)


def active_training():
    found = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit() or int(path.name) == os.getpid():
            continue
        try:
            args = (path / 'cmdline').read_bytes().decode(errors='replace').split('\0')
        except OSError:
            continue
        if 'rlllmf' in args and any(token in args for token in ('train', 'pipeline', 'sft')):
            found.append(int(path.name))
    return found


def gpu_state():
    training = active_training()
    result = subprocess.run(['nvidia-smi', '--query-gpu=memory.free',
                             '--format=csv,noheader,nounits'], capture_output=True, text=True,
                            check=True)
    free = int(result.stdout.splitlines()[0].strip())
    return {'training_pids': training, 'free_vram_mib': free,
            'ready': not training and free >= 10240}


def wait_gpu(wait):
    while True:
        state = gpu_state()
        if state['ready']:
            return
        if not wait:
            raise RuntimeError('Training/GPU is busy; use --wait-for-gpu to wait safely')
        write(HERE / 'worker.json', {'status': 'waiting_for_training_and_gpu', **state,
                                    'pid': os.getpid(),
                                    'updated_utc': datetime.now(UTC).isoformat()})
        print(f'Waiting for training/GPU: {state}', flush=True)
        time.sleep(30)


def frozen_settings(project, target):
    from rlllmf.config import load_settings
    settings = load_settings(project / '.config')
    saved = read(target / 'comparison-run.json')['settings']
    for field in ('judge', 'data', 'training', 'evaluation'):
        setattr(settings, field, type(getattr(settings, field))(**saved[field]))
    settings.judge.rubric_path = str(target / 'judge-rubric.txt')
    settings.judge.cache_path = str(target / 'judge.sqlite3')
    settings.judge.max_tokens = max(2048, settings.judge.max_tokens)
    settings.judge.concurrency = 4
    settings.evaluation.baseline_cache_path = '.cache/evaluation-baseline.sqlite3'
    return settings


def saved_trained(settings, data, model, path):
    from rlllmf.evaluation import generate_answers
    from rlllmf.style_experiment import _saved_generations
    previous = _saved_generations(path)
    by_id = {row['prompt_id']: row for row in previous}
    if len(by_id) != len(previous):
        raise ValueError('Duplicate saved trained generations')
    wanted = {row['prompt_id']: row for row in data}
    if not by_id.keys() <= wanted.keys():
        raise ValueError('Saved generations contain unexpected questions')
    if any(row['instruction'] != text_of(wanted[key]) for key, row in by_id.items()):
        raise ValueError('Saved generation prompt changed')
    missing = [i for i, row in enumerate(data) if row['prompt_id'] not in by_id]
    if missing:
        with path.open('a') as stream:
            def save(record):
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                stream.flush()
                by_id[record['prompt_id']] = record
            generate_answers(settings, [data[i] for i in missing], model,
                             seed_indices=missing, on_record=save)
    return [by_id[row['prompt_id']] for row in data]


def evaluate_one(project, name, spec, wait):
    from rlllmf.baseline_cache import baseline_answers
    from rlllmf.evaluation import compare, generate_answers
    from rlllmf.judge import JudgeRequestError
    from rlllmf.training import load_tokenizer

    target = HERE / name
    settings = frozen_settings(project, target)
    metadata = read(target / 'comparison-run.json')
    data = rows(target / 'questions.jsonl')
    weights = Path(metadata['trained_model'])
    signature = {str(p.name): [p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino]
                 for p in sorted(weights.glob('*.safetensors'))}
    if not signature:
        raise ValueError('Final model weights are missing')
    if metadata.get('trained_weights_signature', signature) != signature:
        raise ValueError('Final model weights changed; refusing to reuse saved generations')
    metadata['trained_weights_signature'] = signature
    write(target / 'comparison-run.json', metadata)
    wait_gpu(wait)
    write(target / 'status.json', {'status': 'generating_baseline', 'examples': 0})
    before, cache = baseline_answers(settings, data, metadata['baseline_model'],
                                    generate_answers, load_tokenizer)
    write_rows(target / 'baseline.generations.jsonl', before)
    metadata['baseline_cache'] = cache
    metadata['settings'] = settings.public_dict()
    write(target / 'comparison-run.json', metadata)
    wait_gpu(wait)
    write(target / 'status.json', {'status': 'generating_trained', 'examples': 0})
    after = saved_trained(settings, data, metadata['trained_model'],
                          target / 'trained.generations.jsonl')
    # Save in stable question order for the existing anonymized paired judge/report workflow.
    write_rows(target / 'trained.generations.jsonl', after)
    write(target / 'status.json', {'status': 'judging', 'examples': 0})
    for attempt in range(3):
        stamp = datetime.now(UTC).strftime('%Y%m%d-%H%M%S-%f')
        try:
            compare(settings, metadata['trained_model'], str(target), resume=True)
            break
        except JudgeRequestError:
            if attempt == 2:
                raise
            time.sleep(5)
        finally:
            usage = target / 'judge-usage.json'
            if usage.exists():
                shutil.copy2(usage, target / f'judge-usage.{stamp}.json')
    summary = read(target / 'comparison.summary.json')
    assert summary['examples'] >= 50
    write(target / 'status.json', {'status': 'complete', 'examples': summary['examples']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--wait-for-gpu', action='store_true')
    args = parser.parse_args()
    specs = read(HERE / 'experiments.json')
    prepare(ROOT, specs)
    if not args.run:
        print('Evaluation folders prepared; no inference or API calls.', flush=True)
        return
    with (HERE / '.worker.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('An evaluation worker is already running') from None
        wait_gpu(args.wait_for_gpu)
        # Training may have completed while waiting: refresh final-model availability.
        prepare(ROOT, specs)
        # Fill science-model plot folders when the currently running/future run has finished.
        science = [name for name in ('simplicity', 'erudition')
                   if completed((ROOT / specs[name]['run']).resolve())]
        if science:
            command = [sys.executable, str(ROOT / 'plots/generate_plots.py')]
            for name in science:
                command.extend(['--model', name])
            subprocess.run(command, check=True)
        for name, spec in specs.items():
            target = HERE / name
            if read(target / 'status.json')['status'] != 'ready':
                continue
            write(HERE / 'worker.json', {'status': 'evaluating', 'model': name,
                                        'pid': os.getpid()})
            try:
                evaluate_one(ROOT, name, spec, args.wait_for_gpu)
            except Exception as exc:
                write(target / 'status.json', {'status': 'failed_resumable', 'error': str(exc),
                                               'examples': 0})
                refresh_index(specs)
                raise
            refresh_index(specs)
        write(HERE / 'worker.json', {'status': 'finished_available_models', 'pid': os.getpid()})


if __name__ == '__main__':
    main()

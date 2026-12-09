#!/usr/bin/env python3
"""Re-render every saved chart in plots/ for slides, writing PNG images only."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import generate_plots as plotting

INTEGERS = {'step', 'answers', 'source_step', 'source_line', 'candidate_index'}
FLOATS = {'objective_mean', 'quality_mean', 'entropy', 'answer_tokens_mean',
          'judge_answer_tokens_mean', 'generated_tokens_mean', 'objective_score',
          'task_quality', 'answer_tokens', 'judge_answer_tokens', 'generated_tokens'}
BOOLEANS = {'judge_clipped', 'generation_limit_hit'}


def read_csv(path):
    with path.open() as stream:
        result = []
        for row in csv.DictReader(stream):
            for key, value in row.items():
                if value == '':
                    row[key] = None
                elif key in INTEGERS:
                    row[key] = int(value)
                elif key in FLOATS:
                    row[key] = plotting.finite(float(value), key)
                elif key in BOOLEANS:
                    if value not in ('True', 'False'):
                        raise ValueError(f'Invalid saved boolean in {path}')
                    row[key] = value == 'True'
            result.append(row)
    return result


def saved_model(summary_path):
    summary = plotting.read_json(summary_path)
    history = read_csv(summary_path.parent / 'per-step.csv')
    points = read_csv(summary_path.parent / 'per-answer.csv')
    if len(history) != summary['steps'] or len(points) != summary['answers']:
        raise ValueError(f'Saved data counts changed: {summary_path}')
    if [row['step'] for row in history] != list(range(1, len(history) + 1)):
        raise ValueError(f'Saved steps are not continuous: {summary_path}')
    by_step = defaultdict(list)
    for point in points:
        by_step[point['step']].append(point)
    if set(by_step) != {row['step'] for row in history}:
        raise ValueError(f'Saved answer steps do not match: {summary_path}')
    for row in history:
        values = by_step[row['step']]
        if len(values) != row['answers']:
            raise ValueError(f'Wrong answer count at {summary_path}:{row["step"]}')
        for average, field in [('objective_mean', 'objective_score'),
                               ('answer_tokens_mean', 'answer_tokens'),
                               ('generated_tokens_mean', 'generated_tokens')]:
            if abs(row[average] - statistics.mean(v[field] for v in values)) > 1e-8:
                raise ValueError(f'Saved means do not match at {summary_path}:{row["step"]}')
    model = {'spec': {'title': summary['model'], 'objective': summary['objective']},
             'history': history, 'points': points, 'sources': summary['sources']}
    return model, summary


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font-scale', type=float, default=2.0)
    parser.add_argument('--output', type=Path, default=here / 'large-font-png')
    args = parser.parse_args()
    if not math.isfinite(args.font_scale) or args.font_scale <= 1:
        parser.error('--font-scale must be larger than 1')
    output = args.output.resolve()
    if output == here:
        parser.error('Use a separate output folder')
    summaries = [p for p in sorted(here.rglob('summary.json'))
                 if not p.is_relative_to(output) and (p.parent / 'per-step.csv').is_file()]
    originals = {p.relative_to(here) for p in here.rglob('*.png')
                 if not p.is_relative_to(output)}
    expected = {p.parent.relative_to(here) / (stem + '.png') for p in summaries
                for stem in plotting.read_json(p)['figures']}
    if originals != expected:
        raise ValueError(f'Chart coverage mismatch: missing={originals - expected}, '
                         f'absent originals={expected - originals}')
    np, plt = plotting.plotting_modules(here.parent, font_scale=args.font_scale)
    for path in summaries:
        model, old = saved_model(path)
        target = output / path.parent.relative_to(here)
        result = plotting.render_model(
            model, target, old['smoothing_window'], old['requested_length_bins'],
            old['axis_limits'], np, plt,
            shared_scales=old.get('shared_non_score_scales', False),
            formats=('png',), export_data=False,
        )
        if result['figures'] != old['figures']:
            raise ValueError(f'Chart types changed: {path}')
        print(f"Saved {len(result['figures'])} PNGs: {target}", flush=True)
    files = {p.relative_to(output) for p in output.rglob('*') if p.is_file()}
    if files != expected or any(p.suffix != '.png' for p in files):
        raise ValueError('Output must contain exactly the matching PNG images')
    print(json.dumps({'png_images': len(files), 'model_sets': len(summaries),
                      'font_scale': args.font_scale, 'output': str(output)}), flush=True)


if __name__ == '__main__':
    main()

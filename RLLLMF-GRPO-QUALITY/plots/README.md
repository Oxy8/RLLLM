# Standardized experiment plots

This folder contains one shared generator and six experiment folders. It covers
the four completed experiments selected for the report, plus reserved simplicity
and erudition folders. Optimism, SFT-only models, smoke tests, and the abandoned
first quality-reward experiment are excluded.

| Folder | Selected model history |
| --- | --- |
| [childishness-quality-2560](childishness-quality-2560/README.md) | 512 inherited child-only updates + 2048 quality-penalty updates |
| [childishness-only-1536](childishness-only-1536/README.md) | Completed post-SFT child-only lineage through update 1536 |
| [conciseness](conciseness/README.md) | Completed 512-update conciseness run |
| [childishness-before-sft](childishness-before-sft/README.md) | Completed 512-update run directly from instruction-tuned LFM3 |
| [simplicity](simplicity/README.md) | SciQ simplicity + quality; generated once final training is complete |
| [erudition](erudition/README.md) | Reserved for the future SciQ erudition + quality run |

## Generate or refresh

From the project root:

```bash
scripts/container-python plots/generate_plots.py
```

Only completed final models are processed. An unfinished or absent run gets a
`status.json` placeholder; the script never generates a misleading partial final
history. Rerun the same command after simplicity or erudition finishes. The
explicit source manifest is `experiments.json`; update it if a future run uses a
different output folder. Source paths are relative to the project root. Historical
runs in the sibling `RLLLMF-GRPO` folder remain in place and are read only.

Select one folder, or choose a different smoothing window:

```bash
scripts/container-python plots/generate_plots.py --model childishness-quality-2560
scripts/container-python plots/generate_plots.py --model conciseness --window 64
```

The script uses Matplotlib and NumPy, including the existing local plotting cache
when these are not installed in the main Python environment. It performs no model
loading, GPU work, judge API requests, or training changes. It can also run with
`.venv/bin/python` in an environment that can read the same folders.

## Figures in each completed folder

Every figure is exported as PNG, SVG, and PDF:

- `objective-score-by-step`: the run's childishness, conciseness, simplicity, or
  erudition score versus optimizer updates.
- `quality-by-step`: separate task-quality curve for runs with numeric quality.
- `both-objectives-by-step`: the style and quality curves on the same axes.
- `entropy-by-step`: the recorded token-entropy metric, when available.
- `answer-length-by-step`: final-answer token length; thinking is excluded.
- `answer-length-vs-scores`: individual answers plus a binned score-versus-length
  curve. Two panels are used when both objective scores are available.

The quality and combined-objective figures are omitted for single-objective runs.
All plots share typography, colors, layouts, and export sizes. Dark time-series
lines show a trailing mean over 32 updates by default; faint lines show actual
per-update means. Shading shows the rolling 10th-90th percentile of those update
means, not a confidence interval. Entropy and length axes use limits suited to each
experiment so small changes remain visible; scores always use 0-1. To use common non-score axis limits across
all completed experiments, add `--shared-scales`.

The length-versus-score figure uses the same visual scheme with individual answer
points, a dark mean in length-quantile bins, and the within-bin 10th-90th percentile.
Bins with fewer than eight answers are omitted from the trend, while their points
remain visible. These are associations across changing prompts and training stages,
not evidence that changing length alone causes a score change.

## Continuous lineages and historical limits

The 2560-update history is plotted from step 1 through 2560 as one series. The
quality objective and rubric/reward changed after update 512. This history is kept in the data and documentation; the figures have no event markers
or phase annotations. Its first 512 updates had no numeric quality scores during
training.
The separately authorized Haiku audit evaluates those **same saved answers** with
that quality phase's frozen rubric and judge model. The generator joins its
`quality.jsonl` sidecar by source line, candidate, and a hash of the exact question
and saved answers. It never replaces the original childishness scores, quality
scores recorded during training, or rewards.

The quality curve uses one continuous visual style, including its retrospective
segment; `quality_origin` in the CSV distinguishes that segment from quality
actually used during training. Missing quality stays absent until an entire
update's answers have been scored. It is never filled with zero or copied from a different update. The first
512 updates are genuine inherited RL training, not a synthetic baseline point;
SFT steps are not added.

This audit covers only the missing quality in `childishness-quality-2560`, not the
other single-objective models. It scores 8,192 saved answers in 2,048 four-answer
groups. For 548 answers, the original logs contain only the prefix passed to the
judge; retrospective quality therefore describes that saved prefix. The missing
suffix cannot be recovered without generating a different answer.

Run or resume the audit, then refresh plots:

```bash
scripts/container-python plots/evaluate_missing_quality.py --model childishness-quality-2560
scripts/container-python plots/generate_plots.py
```

**Only the first command makes paid judge API requests.** It does no generation or
training. Successful judgments are cached and saved incrementally under
`runs/audits/plots-quality-childishness-2560/`; rerunning resumes remaining groups.
The frozen rubric, source hashes, reasons, progress, and per-invocation token usage
are preserved there. An optional `--concurrency 8` changes only audit API concurrency
without editing the training config or changing cache identities. Add `--dry-run`
to inspect its scope without API calls. The plot generator remains entirely offline. It can render completed audit updates
while the audit is running, leaving unscored updates blank.

The 1536-update child-only history uses original updates 1-1024 followed by the
successful continuation's updates 1025-1536. Failed continuation branches are
excluded. For legacy logs without explicit step numbers, the generator uses the
chronological counters in `memory.jsonl`, retaining the final branch after replay.
For modern logs it uses explicit `training_step` fields. Each plotted update's
score and generation-token means are verified against its saved trainer history.

Answer lengths use `generation_diagnostics.final_answer_tokens`, which records the
final text before the judge's token cap, without thinking. The CSV files also
retain the judge-visible length and clipping flags, and the summary counts clipped
answers. Scores for those answers describe the capped text, not the unjudged suffix.

## Data and provenance

Each generated folder also contains:

- `per-step.csv`: verified update means, entropy, token counts, and source steps.
- `per-answer.csv`: score/quality values, quality origin, token counts, source line,
  candidate, and exact saved-text hash.
- `length-score-bins.csv`: the data behind the conditional score curves.
- `summary.json`: source checkpoint paths, lineage intervals, rubric hashes,
  validation counts, excluded replayed/abandoned groups, audit coverage, and
  figure settings.
- `status.json`: whether completed plots exist or training is still awaited.

Generated figures and numeric exports are gitignored. The script, source manifest,
and folder documentation remain versionable. All scores are training-judge
measurements on changing questions; comparisons of generalization require a
separate fixed held-out evaluation.


## First 512 steps for slides

Generate step-limited science-run plots without waiting for the final model:

```bash
scripts/container-python plots/generate_plots.py --model simplicity --model erudition --through-step 512
```

This creates distinct `plots/first-512-steps/simplicity/` and
`plots/first-512-steps/erudition/` folders. The same styles and six figure types
are used, with PNG/SVG/PDF exports and CSV data. The script verifies steps 1–512
against saved trainer history and excludes every later answer from smoothing,
scatter plots, length bins, and axis-limit calculations. It does not change any
training or token limits. Full-run plots remain in their existing folders.
The optional `--through-step N` currently supports single-run experiment histories.


## Larger PNGs for slides

```bash
scripts/container-python plots/regenerate_large_fonts.py
```

Regenerates every existing chart set inside `plots/`, including the 512-step
snapshots and saved progress snapshots, under `plots/large-font-png/` with matching
subfolders. Font sizes are multiplied by 2.0, with margins and long labels adjusted for slides.
The destination contains PNG images only. Exact saved data, axis limits and
smoothing settings are reused. Older charts outside `plots/` are excluded.
Use `--font-scale` to select a different multiplier relative to the original text.

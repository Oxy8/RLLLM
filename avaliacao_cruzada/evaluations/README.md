# Held-out model evaluations

Each comparison uses the original instruction-tuned LFM3 baseline and the final
trained model on the same 50 questions, with identical decoding settings and
each experiment's frozen judging rubric. No style instruction is added.

| Model | State | Paired questions |
| --- | --- | ---: |
| [Childishness + task quality](childishness-quality-2560/README.md) | complete | 50 |
| [Childishness after SFT, without quality reward](childishness-only-1536/README.md) | complete | 50 |
| [Conciseness](conciseness/README.md) | complete | 50 |
| [Childishness before SFT](childishness-before-sft/README.md) | complete | 50 |
| [Simplicity + task quality](simplicity/README.md) | failed_resumable | 0 |
| [Erudition + task quality](erudition/README.md) | awaiting_training | 0 |

Run or resume after waiting for current training:

```bash
scripts/container-python evaluations/run_evaluations.py --run --wait-for-gpu
```

Without `--run`, the script only inventories and prepares files.
The GPU gate checks active rlllmf training processes and requires at least
10 GiB free VRAM before loading an inference model. It never stops training.
Results and partial generations are preserved; rerunning completes missing
questions and reuses valid baseline generations and judge cache entries.

Each model folder contains frozen questions/settings/rubric, both generation
files, paired scores and explanations, an HTML viewer, and a summary once done.
Generated artifacts are gitignored; scripts and README files remain tracked.

AlpacaFarm validation questions are used for the four historical models;
SciQ test questions are used for simplicity/erudition. The last 50 of each
prepared pool are preferred to avoid the first-50 rubric calibrations.
All selected questions are checked against saved project RL and SFT prompts.
Generation settings are frozen from each run; they may differ between runs.
One answer per model per question is generated; both receive the same rubric.
Thinking is excluded from judge input. Stored diagnostics report any limits.

See `existing-evaluations.json` for the inventory of prior comparisons.
The two existing 100-question optimism comparisons are outside this selection.
Rubric-calibration audits and baseline-only smoke tests are not final-model
comparisons. Future, untrained erudition remains a placeholder.

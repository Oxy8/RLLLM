# Common-question cross-evaluation

This inference-only experiment compares the two science-style experiments on the
100 questions in `benchmark_responses.csv`. Its registry is
[`cross-experiment.toml`](cross-experiment.toml). It follows the existing evaluation
worker's container command, frozen inputs, append-only generations, judge cache,
GPU gate and shared worker lock. It uses a separate run folder and leaves previous
training and evaluation results intact.

Run from the repository root:

```bash
scripts/container-python evaluations/run_cross_evaluation.py --run --wait-for-gpu
```

The same command resumes an interrupted run. It generates only missing answers,
reuses saved metric records and valid Haiku judgments, and stops on unresolved
judge errors without fabricating scores or dropping questions.

On a new installation, add `--install-metrics` once:

```bash
scripts/container-python evaluations/run_cross_evaluation.py \
  --run --wait-for-gpu --install-metrics
```

Metric dependencies are installed under `.cache/cross-experiment-metrics/`, with
read access to the shared training packages. Conflicting package versions are
installed in this separate environment. The training venv and lockfile are not
modified. The container needs `libenchant-2` and its `en_US` dictionary; both were
present when the experiment was created. No Java/LanguageTool installation is
needed for the metrics exported in the supplied CSV.

To freeze and inspect inputs without generation or paid requests:

```bash
scripts/container-python evaluations/run_cross_evaluation.py
```

Preparation copies the CSV, source metric code and both scientific training
rubrics into `runs/cross-experiment-01/inputs/`. It verifies question uniqueness,
reference availability, completed checkpoints and no overlap with the recorded
LFM scientific training questions. The manifest records hashes, checkpoint file
signatures and public settings; it never contains API credentials. Generation and
metric package versions are recorded when those stages start. Changed frozen
inputs, code, checkpoints or runtimes require a new `--output` directory.

## Protocol

1. Import the original, simple and erudite Qwen responses verbatim from the CSV.
2. Generate one new answer per question from the original, simple and erudite LFM
   checkpoints, sequentially. All three use greedy decoding, the native LFM chat
   template, thinking enabled, a 4,096-token completion budget and a 4,096-token
   final-answer cap. No style request or reference passage is supplied. The task
   wording is taken from Experiment 1's `system_prompt`; the question is unchanged.
3. Recompute the six CSV-exported metrics for all six model outputs using the same
   frozen Experiment 1 functions: vocabulary erudition, Flesch–Kincaid grade,
   Flesch reading ease, mean word length, type–token ratio and MiniLM cosine
   fidelity against the CSV's reference passage. The original CSV values remain
   available in a reproduction audit. This evaluates benchmark metrics, not the
   historically configured composite training reward.
4. Apply each saved Haiku rubric to four anonymized candidates: both original
   models and both models trained for that objective. Candidate order is shuffled
   by the existing judge. Simplicity and erudition use separate rubrics and score
   style plus task quality independently. Reference passages and model labels
   are not shown. There are normally **200 successful request groups**: 100 per
   rubric; retries may add requests. The configured key is read only at execution.
5. Export one table with original/trained rows for each experiment and objective,
   and paired changes relative to each model's own original baseline. All Haiku
   questions, including empty responses, remain in the score means. Undefined
   automatic text metrics are null for empty text; automatic metric coverage is
   reported as `n auto`, so missing outputs cannot masquerade as readability gains.

The supplied Qwen responses retain their historical decoding. Their complete
generation metadata is not present in the CSV; the supplied source documents a
different generation budget and prompt serialization from LFM. Shared questions
and evaluators improve comparability, but do not isolate reward-source effects
from model, training or historical generation differences. Quality scores remain
rubric-dependent; they are not an independent human evaluation.

## Outputs

All generated files are under `runs/cross-experiment-01/`, already ignored by Git:

- `run.json`, `questions.jsonl`, `inputs/`: frozen protocol and source material.
- `status.json`: current stage or resumable failure.
- `generations/<model>.jsonl`: imported or generated answers and diagnostics.
- `judgments/`: raw judge journals, response-to-model mapping, SQLite caches,
  unresolved errors and token/request usage for every invocation.
- `metrics/scores.jsonl`, `metrics/runtime.json`: per-answer metrics and versions.
- `metrics/legacy-reproduction.json`: differences from the supplied CSV metrics.
- `comparison.md`, `comparison.csv`, `comparison.tex`: final comparison table.
- `comparison.summary.json`: means, coverage, baseline deltas and paired outcomes.
- `paired-results.csv`: question-level scores and changes for interpretation.

The table is written only after all six sets of answers, all automatic metric
records and all 100 judgments per rubric are valid. The paper is not modified
automatically.

Stages can also be run separately; the same frozen directory is used:

```bash
scripts/container-python evaluations/run_cross_evaluation.py --run --stage generate --wait-for-gpu
scripts/container-python evaluations/run_cross_evaluation.py --run --stage metrics
scripts/container-python evaluations/run_cross_evaluation.py --run --stage judge
scripts/container-python evaluations/run_cross_evaluation.py --run --stage report
```

The worker waits for existing training to exit and at least 10 GiB free VRAM
before loading a generation model. It shares `evaluations/.worker.lock` with the
older evaluation runner, preventing concurrent evaluation workers. It never
starts, resumes, stops or edits a training run.

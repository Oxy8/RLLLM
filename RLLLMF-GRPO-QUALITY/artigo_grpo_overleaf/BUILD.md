# Compile and check the paper

Run from the repository root:

```bash
python3 scripts/build_paper.py --bootstrap
```

The first build downloads the pinned Tectonic 0.15.0 compiler on Linux x86_64,
verifies the archive's SHA-256, and fetches the required packages from a fixed
TeX Live snapshot. Everything is cached under `.cache/paper/`; no system
installation is required. On other platforms, install Tectonic on PATH.
Page counting needs Ghostscript (`gs`) or Poppler (`pdfinfo`).

Once the cache has been initialized:

```bash
python3 scripts/build_paper.py --offline
```

The build runs TeX and BibTeX automatically. Outputs are ignored by Git:

- `artigo_grpo_overleaf/build/main.pdf`: compiled paper.
- `artigo_grpo_overleaf/build/build-report.json`: page count, budget, citation
  checks, warnings, compiler version, and source hashes.
- `artigo_grpo_overleaf/build/main.log` and `build-console.log`: diagnostic logs.
- `artigo_grpo_overleaf/build/overleaf.zip`: current source and figures for Overleaf.

The command fails if compilation fails, citations/references remain unresolved,
or the main content exceeds **8 pages, excluding references**. The bibliography
starts on a separate page, marked with `\label{sec:references}`; the guard reads
its resolved page from the `.aux` file. The report records main, reference, and
total page counts separately. It does not reduce fonts or margins.
`--max-pages N` changes the main-content guard; `--output PATH` changes the build
directory. The local compiler uses XeTeX; recheck pagination if compiling with
a different engine or TeX version on Overleaf.

# Regenerate the Experiment 2 figure

The checked-in `media/exp2_training.pdf` makes the paper build independent of
training data and plotting dependencies. To regenerate it from saved runs:

```bash
python3 scripts/plot_paper_results.py
python3 scripts/build_paper.py --offline
```

The plot script requires Matplotlib and NumPy. It also recognizes the existing
plotting dependencies in this project's or the sibling GRPO project's cache.
It uses `plots/experiments.json` and validates each history against saved trainer
states, preserving lineage offsets and excluding abandoned/replayed groups.
It makes no API calls and performs no model inference or training.

The output contains complete 512/1536/2560-update childlike histories and both
1024-update science histories. Curves are trailing means of 32 updates, with
shorter windows at the beginning. The first 512 updates of the quality branch
are inherited child-only training; the penalty starts after that point.
Exact unsmoothed plotted values and source metadata are exported to
`build/figure-data.csv` and `build/figure-provenance.json`.

The plot script also writes `build/training-runtime.json`. The 2560-update
lineage consists of the inherited 512 child-only updates (9.8324 hours) and
2048 quality-penalty updates (31.1836 hours): **41.016 hours** summed from each
completed update's logged `step_time`, counted once. This is not total elapsed
wall time or GPU kernel time. It excludes SFT, pauses, loading/checkpoint
overhead, optimizer application outside `training_step`, separate evaluations,
abandoned branches, and replayed updates.
`train_runtime` from the final resumed invocation covers only that invocation,
so it must not be used as the entire lineage's duration.

The text's late child-only comparison uses updates 1153–1216 and 1473–1536;
the late simplicity comparison uses 449–512 and 961–1024. Erudition compares
the first and last 64 updates. These descriptive windows contain changing
training questions; they are separate from the held-out paired evaluations.

# Colored auxiliary review

```bash
python3 scripts/build_paper_review.py --offline
```

This compares with the original downloaded Overleaf ZIP (override its location
with `--baseline PATH`). It writes a separate, self-contained source copy,
`build/review/main.pdf`, and `build/review/overleaf-review.zip`. Green identifies
new passages/rows; orange identifies rewritten passages and changed table cells;
unchanged text stays black. The annotation is at passage level, with selected
new sentences distinguished inside revisions. Deleted text is not reproduced.
The clean paper and its PDF are preserved, and the auxiliary build has the same
eight-main-page check. New bibliography entries are green as well.

# Original drafting notes

All three highlighted notes in the original source are resolved: the introduction
states the achieved style changes and their limits; the Experiment 2 methodology
and results introduce its setup in prose rather than only a table caption; and
the conclusion synthesizes the findings, uncertainty, limitations, and next
controls. The Experiment 1 setup, reported counts, table, and figures are preserved.
Its discussion now separates the observed repetition and lower reference similarity
from untested explanations involving model size, temperature, or reward terms.

SFT initialization is contextualized with InstructGPT and the original DeepSeek-R1
report (2501.12948v1), without claiming SFT is universally required or that the
SFT-only contribution was isolated. DAPO (2503.14476v1, sections 3.3 and 4.3)
supports joint monitoring of entropy, length, and reward; its mechanisms are not
asserted as causes of the observed declines in these runs.

The Experiment 2 methodology also cites DAPO for token-normalized loss: the saved
`training_args.bin` files record `loss_type="dapo"`. This identifies the loss
formulation used by TRL's GRPOTrainer, not use of the complete DAPO algorithm.
The entropy discussion now connects the reference directly to joint monitoring
of score, response length, and entropy, without attributing a cause to the declines.

# Audit the evidence behind the discussion

```bash
python3 scripts/audit_paper_evidence.py
```

This offline audit reads saved generations, paired judgments, and validated training
histories without loading weights or making API calls. It writes
`build/evidence-audit.json`, including source hashes, score changes, counts of paired
increases/ties/decreases, final-answer diagnostics, and the training windows used in
the paper. Repeated cached simplicity judgments are excluded: 147 journal rows
contain 49 unique completed question pairs, with one of 50 generated pairs unjudged.

The discussion interprets these comparisons rather than inferring a general judge
failure from an individual answer. Simplicity's nearly unchanged mean combines 31
paired style-score increases with 16 empty final answers. Conciseness improves in 42
of 50 pairs, with no paired relevance decline. In the childlike quality run, combined
reward increases while quality decreases in 17 of 50 pairs, demonstrating the tradeoff
allowed by the reward. These remain measurements under the saved judge's rubrics;
they do not establish human quality or causal effects of individual training choices.

Experiment 1's counts remain those reported in the supplied manuscript; its raw
evaluation records are not available in the local repositories or supplied code ZIP.

# Childishness after SFT, without quality reward

The completed lineage joins original updates 1–1024 with successful continuation
updates 1025–1536. The failed continuation branches are excluded.

1,536 RL optimizer updates; SFT updates are excluded. This was a single-objective
run. No retrospective quality audit is included for this model.

- [Objective score versus step](objective-score-by-step.png)
- [Entropy versus step](entropy-by-step.png)
- [Final-answer length versus step](answer-length-by-step.png)
- [Answer length versus score](answer-length-vs-scores.png)

Each figure also has SVG and PDF exports. Numeric data and provenance accompany
the figures. See the parent README for smoothing and interpretation.

Regenerate offline:

```bash
scripts/container-python plots/generate_plots.py --model childishness-only-1536
```

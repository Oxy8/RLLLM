# Childishness + task quality

The continuous axis covers 512 inherited childishness-only updates plus 2048
quality-penalty updates, for 2560 RL optimizer updates. SFT updates are excluded.

The first 512 updates had no quality reward. Their quality is evaluated afterward
on the same 8,192 saved answers, using the quality phase's frozen Haiku rubric.
The curve is drawn continuously without event markers. The CSV quality-origin
field distinguishes retrospective measurements from scores recorded during training. The original childishness scores and
training rewards are unchanged. For 548 early answers, only the original
judge-visible prefix was saved and can be evaluated.

- [Childishness versus step](objective-score-by-step.png)
- [Task quality versus step](quality-by-step.png)
- [Both objectives versus step](both-objectives-by-step.png)
- [Entropy versus step](entropy-by-step.png)
- [Final-answer length versus step](answer-length-by-step.png)
- [Answer length versus scores](answer-length-vs-scores.png)

Each figure also has SVG and PDF exports, plus CSV data.

Regenerate figures offline:

```bash
scripts/container-python plots/generate_plots.py --model childishness-quality-2560
```

Resume the separately cached, paid quality audit if incomplete:

```bash
scripts/container-python plots/evaluate_missing_quality.py --model childishness-quality-2560
```

See the parent README for smoothing, shaded bands, exports, and provenance.

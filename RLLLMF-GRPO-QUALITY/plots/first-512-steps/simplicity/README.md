# Simplicity: first 512 training steps

Steps 1–512 only; 8,192 saved answers. The training target remains 1,024.
Same colors and 32-step smoothing as the full-run plots; no event annotations.

| Plot | PNG | SVG | PDF |
| --- | --- | --- | --- |
| Objective score | [PNG](objective-score-by-step.png) | [SVG](objective-score-by-step.svg) | [PDF](objective-score-by-step.pdf) |
| Task quality | [PNG](quality-by-step.png) | [SVG](quality-by-step.svg) | [PDF](quality-by-step.pdf) |
| Entropy | [PNG](entropy-by-step.png) | [SVG](entropy-by-step.svg) | [PDF](entropy-by-step.pdf) |
| Answer length per step | [PNG](answer-length-by-step.png) | [SVG](answer-length-by-step.svg) | [PDF](answer-length-by-step.pdf) |
| Both objectives | [PNG](both-objectives-by-step.png) | [SVG](both-objectives-by-step.svg) | [PDF](both-objectives-by-step.pdf) |
| Answer length versus scores | [PNG](answer-length-vs-scores.png) | [SVG](answer-length-vs-scores.svg) | [PDF](answer-length-vs-scores.pdf) |

CSV data: `per-step.csv`, `per-answer.csv`, and `length-score-bins.csv`.
Source checkpoint and validation details are in `summary.json`.

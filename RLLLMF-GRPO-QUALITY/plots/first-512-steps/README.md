# Slide plots: first 512 steps

- [Simplicity](simplicity/README.md)
- [Erudition](erudition/README.md)

Each model has six plots in PNG, SVG and PDF, plus the corresponding CSV data.
Only steps 1–512 are included, regardless of each run's 1,024-step target.

Regenerate from the project root:

```bash
scripts/container-python plots/generate_plots.py --model simplicity --model erudition --through-step 512
```

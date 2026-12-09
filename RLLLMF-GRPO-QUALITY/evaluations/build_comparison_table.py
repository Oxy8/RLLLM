#!/usr/bin/env python3
"""Rebuild the comparison from saved scores, without inference or API calls."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rlllmf.cross_experiment import write_reports  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=ROOT / "runs/cross-experiment-01")
    args = parser.parse_args()
    rows = write_reports(args.target)
    table = [r"\begin{tabular}{lllrrrrr}", r"\toprule",
             r"Objetivo & Exp. & Modelo & FRE & E & F & S & Q \\", r"\midrule"]
    for index, row in enumerate(rows):
        if index == 4:
            table.append(r"\midrule")
        objective = "Simplicidade" if row["objective"] == "simplicity" else "Erudição"
        values = [f"{row[field]:.{digits}f}".replace(".", ",")
                  for field, digits in [("flesch_ease", 2), ("erudition", 3),
                                        ("fidelity", 3), ("haiku_style", 3),
                                        ("haiku_quality", 3)]]
        table.append(" & ".join([objective, str(row["experiment"]), row["label"], *values])
                     + r" \\")
    table.extend([r"\bottomrule", r"\end{tabular}", ""])
    output = args.target / "comparison-paper.tex"
    output.write_text("\n".join(table))
    print(f"Relatórios e tabela do artigo: {output}")


if __name__ == "__main__":
    main()

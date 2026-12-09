#!/usr/bin/env python3
"""Make a separate colored review against the original Overleaf source archive.

Green marks new passages; orange marks rewritten passages. Unchanged text is
black. This is a passage-level review, not a word-level deletion/strikeout diff.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "artigo_grpo_overleaf"
OUTPUT = PAPER / "build/review"

# Editorial distinctions: these passages introduce evidence or methodological
# detail absent from the original draft, rather than merely revising old text.
NEW_PASSAGES = ("Além das curvas de treino,", "\\paragraph{Registros científicos.}",
                "A inicialização por demonstrações", "\\paragraph{Entropia e estabilidade.}",
                "A entropia mede a dispersão")
SENTENCE_STARTS = (
    "A perda é normalizada pelo número de tokens válidos",
    "Simplicidade e erudição foram treinadas",
    "A simplicidade e a fala infantil sem essa penalidade",
    "Simplicidade e erudição avaliam,",
    "Usamos 5.000 instruções",
    "As respostas originais são descartadas;",
    "Cada registro parte do LFM3 original",
    "A forma e os parâmetros foram definidos empiricamente",
    "A nova curva torna a recompensa",
    "$S$ representa simplicidade,",
    "Entre as janelas 1.153--1.216",
    "O teste ainda mostra estilo forte",
    "A ramificação com qualidade aprende",
)

PREAMBLE = r"""
% Auxiliary review only: the clean main.tex is never modified.
\definecolor{ReviewAdded}{RGB}{0,115,48}
\definecolor{ReviewChanged}{RGB}{190,90,0}
\DeclareRobustCommand{\reviewnew}[1]{{\color{ReviewAdded}#1}}
\DeclareRobustCommand{\reviewchange}[1]{{\color{ReviewChanged}#1}}
\newcommand{\reviewlegend}{\scriptsize\reviewnew{Novo}\enspace|\enspace\reviewchange{Alterado}}
\fancyfoot[R]{\reviewlegend}
\fancypagestyle{plain}{\fancyhf{}\fancyfoot[C]{\thepage}\fancyfoot[R]{\reviewlegend}\renewcommand{\headrulewidth}{0pt}}
"""


def bibliography_colors(original, current):
    """New bibliography entries inherit green, while existing entries stay black."""
    pattern = r"@\w+\s*\{\s*([^,\s]+)"
    added = set(re.findall(pattern, current)) - set(re.findall(pattern, original))
    flags = "\n".join(r"\expandafter\def\csname ReviewNewBib" + key +
                      r"\endcsname{1}" for key in sorted(added))
    return flags + r"""
\AddToHook{env/thebibliography/begin}{%
  \let\revieworiginalbibitem\bibitem
  \renewcommand{\bibitem}[2][]{%
    \ifcsname ReviewNewBib#2\endcsname\color{ReviewAdded}\else\color{black}\fi
    \revieworiginalbibitem[#1]{#2}}}
"""


def mark(text, category="change"):
    return "\\review" + category + "{" + text + "}"


def caption(text):
    """Color the caption argument without changing its TeX structure."""
    start = text.index("\\caption{") + len("\\caption{")
    depth, end = 1, start
    while depth:
        if text[end] in "{}" and text[end - 1] != "\\":
            depth += 1 if text[end] == "{" else -1
        end += 1
    return text[:start] + mark(text[start:end - 1]) + text[end - 1:]


def table(block, previous):
    old_lines = {line.strip() for line in previous.splitlines()}
    old_rows = [line.rstrip()[:-2].split("&") for line in previous.splitlines()
                if "&" in line and line.rstrip().endswith("\\\\")]

    def normalized(cell):
        return " ".join(cell.replace("$Q$", "qualidade").split())

    result = []
    for line in caption(block).splitlines(keepends=True):
        if "&" in line and line.rstrip().endswith("\\\\") and line.strip() not in old_lines:
            # Each alignment cell needs its own color group; a group cannot span &.
            cells = line.rstrip()[:-2].split("&")
            label = cells[0].strip()
            added = label == "Recompensa" or label.startswith(("Simplicidade", "Erudição"))
            candidates = [row for row in old_rows if normalized(row[0]) == normalized(label)]
            previous_row = max(candidates, key=lambda row: sum(
                normalized(a) == normalized(b) for a, b in zip(row, cells)), default=[])
            painted = []
            for i, cell in enumerate(cells):
                if added:
                    painted.append(mark(cell.strip(), "new"))
                elif i < len(previous_row) and cell.strip() == previous_row[i].strip():
                    painted.append(cell.strip())
                else:
                    painted.append(mark(cell.strip()))
            result.append(" & ".join(painted) + " \\\\\n")
        else:
            result.append(line)
    return "".join(result)


def prose(block):
    if block.startswith(NEW_PASSAGES):
        return mark(block, "new")
    # New sentences inside otherwise rewritten paragraphs retain their distinction.
    sentences = re.split(
        r"((?<=[.!?])\s+(?=[A-ZÀ-Ý$\\])|(?<=\\end\{equation\})\s+)", block)
    for i in range(0, len(sentences), 2):
        sentence = sentences[i]
        if sentence.startswith(SENTENCE_STARTS):
            sentences[i] = mark(sentence, "new")
    return mark("".join(sentences))


def review_source(original, current):
    prefix, body = current.split("\\maketitle", 1)
    old_blocks = re.split(r"\n\s*\n", original.split("\\maketitle", 1)[1])
    parts = re.split(r"(\n\s*\n)", body)
    counts = {"unchanged": 0, "revised": 0, "new": 0}
    for i in range(0, len(parts), 2):
        block = parts[i]
        if not block.strip() or block in old_blocks or "\\label{sec:references}" in block:
            counts["unchanged"] += 1
            continue
        counts["new" if block.startswith(NEW_PASSAGES) else "revised"] += 1
        if block.startswith("\\begin{table}"):
            label = re.search(r"\\label\{([^}]+)\}", block)[1]
            previous = next(b for b in old_blocks if f"\\label{{{label}}}" in b)
            parts[i] = table(block, previous)
        elif block.startswith("\\begin{figure}"):
            parts[i] = caption(block)
        else:
            parts[i] = prose(block)
    return prefix.replace("\\begin{document}", PREAMBLE + "\n\\begin{document}") + \
        "\\maketitle" + "".join(parts), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path,
                        default=Path("/home/estevan/Downloads/artigo_grpo_overleaf.zip"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    with ZipFile(args.baseline) as archive:
        original = archive.read("main.tex").decode()
        original_bib = archive.read("references.bib").decode()
    current = (PAPER / "main.tex").read_text()
    review, counts = review_source(original, current)
    review = review.replace("\\begin{document}", bibliography_colors(
        original_bib, (PAPER / "references.bib").read_text()) + "\n\\begin{document}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "main.tex").write_text(review)
    for name in ("PRIMEarxiv.sty", "references.bib"):
        shutil.copy2(PAPER / name, OUTPUT / name)
    shutil.copytree(PAPER / "media", OUTPUT / "media", dirs_exist_ok=True)
    command = [sys.executable, str(ROOT / "scripts/build_paper.py"),
               "--source", str(OUTPUT / "main.tex"), "--output", str(OUTPUT)]
    if args.offline:
        command.append("--offline")
    subprocess.run(command, check=True)
    (OUTPUT / "review-info.json").write_text(json.dumps({
        "baseline": str(args.baseline), "baseline_main_sha256": hashlib.sha256(
            original.encode()).hexdigest(),
        "clean_main_sha256": hashlib.sha256(current.encode()).hexdigest(),
        "granularity": "passages and table rows; selected new sentences within revisions",
        "green": "new material", "orange": "rewritten material", "blocks": counts,
    }, indent=2) + "\n")
    with ZipFile(OUTPUT / "overleaf-review.zip", "w", ZIP_DEFLATED) as archive:
        for path in (OUTPUT / "main.tex", OUTPUT / "PRIMEarxiv.sty",
                     OUTPUT / "references.bib", *sorted((OUTPUT / "media").iterdir())):
            if path.is_file():
                archive.write(path, path.relative_to(OUTPUT))
    print(f"Review PDF: {OUTPUT / 'main.pdf'}")
    print(f"Review sources: {OUTPUT / 'overleaf-review.zip'}")


if __name__ == "__main__":
    main()

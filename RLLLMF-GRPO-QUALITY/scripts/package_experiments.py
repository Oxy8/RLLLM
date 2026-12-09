#!/usr/bin/env python3
"""Copy the experimental source projects and inputs into a local code ZIP."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "codigo_experimentos"
ARCHIVE = ROOT / "codigo_experimentos.zip"
PROJECTS = {
    "RLLLMF-GRPO-QUALITY": ROOT,
    "RLLLMF-GRPO": ROOT.parent / "RLLLMF-GRPO",
    "minimal_grpo": ROOT.parent / "minimal_grpo",
}
SOURCE_DIRECTORIES = ("rlllmf", "prompts", "scripts", "tests", "docs")
SOURCE_FILES = ("README.md", "README-detalhado.md", "pyproject.toml", "uv.lock",
                ".config.example", ".gitignore", "judge-viewer.html")
RUN_FILES = {
    "run.json", "resume.json", "pipeline.json", "metrics.json", "trainer_state.json",
    "training-data.jsonl", "judge-rubric.txt", "README.md", "continuation-1024-to-2048.json",
}
SKIP_PARTS = {".git", ".venv", ".cache", "__pycache__", ".pytest_cache", ".ruff_cache",
              ".agents", ".codex", ".aws", "build"}
SECRET_PATTERN = re.compile(rb"(?:sk-ant-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,})")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    if BUNDLE.exists() or ARCHIVE.exists():
        raise SystemExit("Package output already exists; preserve or move it before rebuilding.")
    if any(not path.is_dir() for path in PROJECTS.values()):
        raise SystemExit("One of the three source projects is missing.")
    secrets = set()
    for root in PROJECTS.values():
        config = root / ".config"
        if config.is_file():
            values = tomllib.loads(config.read_text()).get("api", {})
            secrets.update(v.encode() for v in values.values()
                           if isinstance(v, str) and len(v) > 12)
    inventory = []
    BUNDLE.mkdir()

    def copy(source, relative):
        if not source.is_file():
            return
        if any(part in SKIP_PARTS for part in relative.parts):
            return
        if source.name == ".config" or source.name.startswith(".env"):
            return
        if source.is_symlink():
            raise ValueError(f"Unexpected symlink in package input: {source}")
        original = source.read_bytes()
        data = original
        for secret in sorted(secrets, key=len, reverse=True):
            data = data.replace(secret, b"REDACTED")
        data = SECRET_PATTERN.sub(b"REDACTED", data)
        destination = BUNDLE / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        shutil.copystat(source, destination)
        inventory.append({"path": relative.as_posix(), "source": str(source.resolve()),
                          "bytes": len(data), "sha256": sha256(data),
                          "source_sha256": sha256(original), "redacted": data != original})

    def tree(source, relative, accept=lambda p: True):
        if source.is_dir():
            for path in sorted(source.rglob("*")):
                child = path.relative_to(source)
                if any(part in SKIP_PARTS for part in child.parts):
                    continue
                if path.is_file() and accept(path):
                    copy(path, relative / child)

    for name, source in PROJECTS.items():
        prefix = Path(name)
        if name == "minimal_grpo":
            tree(source, prefix)
            copy(Path("/home/estevan/Downloads/benchmark_responses.csv"),
                 prefix / "benchmark_responses.csv")
            continue
        for filename in SOURCE_FILES:
            copy(source / filename, prefix / filename)
        for directory in SOURCE_DIRECTORIES:
            tree(source / directory, prefix / directory)
        # Prepared inputs are small and preserve the actual train/evaluation split.
        tree(source / "data", prefix / "data",
             lambda p: p.suffix in {".json", ".jsonl", ".txt", ".md"})
        # Include the evaluation/plot implementations and frozen experiment registries,
        # without worker state, generated comparisons, databases or rendered plots.
        for directory in ("evaluations", "plots"):
            tree(source / directory, prefix / directory,
                 lambda p: p.suffix in {".py", ".toml", ".md", ".txt"}
                 or p.name in {"experiments.json", ".gitignore"})
        # Preserve actual run settings and supervised inputs, not model weights or journals.
        runs = source / "runs"
        if runs.exists():
            for run in sorted(runs.iterdir()):
                if not run.is_dir() or not (run / "run.json").is_file():
                    continue
                for filename in sorted(RUN_FILES):
                    copy(run / filename, prefix / "runs" / run.name / filename)
                for checkpoint in ("checkpoint-512", "checkpoint-1024"):
                    copy(run / checkpoint / "trainer_state.json",
                         prefix / "runs" / run.name / checkpoint / "trainer_state.json")
                if run.name == "cross-experiment-01":
                    copy(run / "questions.jsonl", prefix / "runs" / run.name / "questions.jsonl")
                    tree(run / "inputs", prefix / "runs" / run.name / "inputs")
        # The source paper and figures are included; compiled PDFs/build folders are not.
        tree(source / "artigo_grpo_overleaf", prefix / "artigo_grpo_overleaf")

    # A self-contained fourth project joins both experiments using completed scores.
    cross = Path("avaliacao_cruzada")
    for directory in ("rlllmf", "prompts", "evaluations"):
        tree(ROOT / directory, cross / directory,
             lambda p: p.suffix in {".py", ".toml", ".md", ".txt"})
    for filename in ("pyproject.toml", "uv.lock", ".config.example"):
        copy(ROOT / filename, cross / filename)
    result = ROOT / "runs/cross-experiment-01"
    for filename in ("run.json", "questions.jsonl", "status.json", "comparison.md",
                     "comparison.csv", "comparison.tex", "comparison.summary.json",
                     "comparison-paper.tex", "comparison-analysis.md", "paired-results.csv"):
        copy(result / filename, cross / "runs/cross-experiment-01" / filename)
    for directory in ("inputs", "generations", "metrics"):
        tree(result / directory, cross / "runs/cross-experiment-01" / directory,
             lambda p: ".empty-" not in p.name)
    for objective in ("simplicity", "erudition"):
        copy(result / "judgments" / f"{objective}.scored.jsonl",
             cross / "runs/cross-experiment-01/judgments" / f"{objective}.scored.jsonl")
    (BUNDLE / cross / "README.md").write_text("""# Avaliação cruzada dos dois experimentos

Compara os modelos originais, simples e eruditos nas mesmas 100 perguntas.
Inclui o código final, respostas, métricas automáticas e julgamentos concluídos.

Para reconstruir a tabela, nesta pasta, com Python 3.11 ou superior:

```bash
python3 evaluations/build_comparison_table.py
```

Esse comando usa os resultados salvos, sem GPU, dependências externas ou chamadas
pagas. Os arquivos ficam em `runs/cross-experiment-01/`: `comparison-paper.tex`
reproduz as células da tabela do artigo, incluindo a métrica de erudição;
`comparison.csv`, `comparison.md` e `comparison.summary.json` contêm os resultados;
`paired-results.csv` contém os resultados por pergunta.

A pipeline completa de geração, métricas e Haiku está em
`evaluations/run_cross_evaluation.py`; sua documentação está em
`evaluations/CROSS_EXPERIMENT.md`. Para refazer essas etapas, são necessários os
checkpoints, as dependências e uma chave do Haiku. Ajuste os caminhos locais da
configuração e prepare uma nova saída; o registro fornecido preserva a execução original.
""")

    readme = """# Código dos experimentos GRPO

- `minimal_grpo/`: Experimento 1, com Qwen2.5-0.5B e métricas automáticas.
- `RLLLMF-GRPO/`: otimismo, concisão e fala infantil, incluindo aprendizado supervisionado.
- `RLLLMF-GRPO-QUALITY/`: qualidade explícita, registros científicos e avaliação cruzada.
- `avaliacao_cruzada/`: avaliação comum dos dois experimentos e reconstrução da tabela final.

As pastas originais foram preservadas. Incluímos código, rubricas, entradas preparadas,
configurações salvas e o CSV de respostas do Experimento 1. As versões dos projetos
são independentes e devem ser executadas a partir da respectiva pasta.

Credenciais, ambientes Python, caches e pesos dos modelos não acompanham o pacote.
A quarta pasta inclui as respostas e notas finais necessárias para reconstruir a
tabela sem novas chamadas ao Haiku. Para executar os treinos, configure `.config` a partir de
`.config.example`, disponibilize os checkpoints necessários e ajuste os caminhos
locais indicados nas configurações. Os registros históricos preservam seus caminhos
originais. As instruções detalhadas estão nos READMEs de cada projeto.
"""
    (BUNDLE / "README.md").write_text(readme)
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "description": "Source projects, prepared inputs and historical experiment settings",
        "files": inventory,
        "excluded": ["credentials", "Git metadata", "Python environments", "download caches",
                     "model and optimizer weights", "training response journals", "rendered outputs"],
        "note": "Current working copies are preserved. Historical run metadata records actual "
                "settings; it does not assert that today's code defaults equal past run settings.",
    }
    (BUNDLE / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    packaged = sorted(path for path in BUNDLE.rglob("*") if path.is_file())
    for path in packaged:
        data = path.read_bytes()
        if any(secret in data for secret in secrets) or SECRET_PATTERN.search(data):
            raise ValueError(f"Credential-like content remains in {path.relative_to(BUNDLE)}")
    with ZipFile(ARCHIVE, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for path in packaged:
            archive.write(path, Path(BUNDLE.name) / path.relative_to(BUNDLE))
    with ZipFile(ARCHIVE) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP integrity check failed")
        for entry in inventory:
            data = archive.read(f"{BUNDLE.name}/{entry['path']}")
            if sha256(data) != entry["sha256"]:
                raise ValueError("ZIP content does not match the packaged source")
    for name in PROJECTS:
        selected = [r for r in inventory if r["path"].startswith(name + "/")]
        print(f"{name}: {len(selected)} files; {sum(r['bytes'] for r in selected):,} bytes")
    print(f"Package: {ARCHIVE} ({ARCHIVE.stat().st_size / 1024**2:.2f} MiB)")
    print(f"Files with credential redactions: {sum(r['redacted'] for r in inventory)}")


if __name__ == "__main__":
    main()

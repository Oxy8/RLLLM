#!/usr/bin/env python3
"""Compile the Overleaf paper and reject PDFs exceeding the page budget."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "artigo_grpo_overleaf"
CACHE = ROOT / ".cache/paper"
VERSION = "0.15.0"
ARCHIVE = f"tectonic-{VERSION}-x86_64-unknown-linux-musl.tar.gz"
URL = f"https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%40{VERSION}/{ARCHIVE}"
SHA256 = "dfb82876f2986862996e564fa507a9e576e0c1e3bee63c2c1bd677c2543e6407"
# Fixed TeX Live snapshot, rather than a changing default-bundle alias.
BUNDLE = "https://data1b.fullyjustified.net/tlextras-2022.0r0.tar"


def compiler(bootstrap: bool) -> str:
    local = CACHE / "toolchain/tectonic"
    if local.is_file():
        return str(local)
    installed = shutil.which("tectonic")
    if installed:
        return installed
    if not bootstrap:
        raise RuntimeError("Tectonic missing. Run this script once with --bootstrap.")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("Automatic bootstrap supports Linux x86_64; install Tectonic on PATH.")
    print(f"Downloading Tectonic {VERSION} into the project cache...", flush=True)
    with urlopen(URL, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise RuntimeError("Compiler archive checksum mismatch; nothing was installed.")
    local.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile() as stream:
        stream.write(data)
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:gz") as archive:
            member = archive.extractfile("tectonic")
            if member is None:
                raise RuntimeError("Compiler executable missing from archive.")
            local.write_bytes(member.read())
    local.chmod(0o755)
    return str(local)


def page_count(pdf: Path) -> int:
    if shutil.which("pdfinfo"):
        result = subprocess.run(["pdfinfo", str(pdf)], check=True, capture_output=True, text=True)
        match = re.search(r"^Pages:\s+(\d+)", result.stdout, re.MULTILINE)
        if match:
            return int(match[1])
    if shutil.which("gs"):
        result = subprocess.run([
            "gs", "-q", "-dSAFER", "-dNODISPLAY", f"--permit-file-read={pdf}",
            f"-sPDFname={pdf}", "-c", "PDFname (r) file runpdfbegin pdfpagecount = quit",
        ], check=True, capture_output=True, text=True)
        return int(result.stdout.strip())
    raise RuntimeError("Install pdfinfo (Poppler) or Ghostscript to verify the PDF page count.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="Download the pinned compiler")
    parser.add_argument("--offline", action="store_true", help="Use only cached LaTeX packages")
    parser.add_argument("--max-pages", type=int, default=8,
                        help="Main-content budget, excluding references (default: 8)")
    parser.add_argument("--source", type=Path, default=PAPER / "main.tex")
    parser.add_argument("--output", type=Path, default=PAPER / "build")
    args = parser.parse_args()
    if args.max_pages < 1:
        parser.error("--max-pages must be positive")
    output = args.output.resolve()
    source = args.source.resolve()
    source_root = source.parent
    output.mkdir(parents=True, exist_ok=True)
    (output / "build-report.json").unlink(missing_ok=True)
    command = [compiler(args.bootstrap), "--keep-logs", "--keep-intermediates",
               "--web-bundle", BUNDLE, "--outdir", str(output)]
    if args.offline:
        command.append("--only-cached")
    command.append(source.name)
    env = os.environ.copy()
    env["XDG_CACHE_HOME"] = str(CACHE / "tex-cache")
    # Stable PDF timestamps; no changes to font size, margins, or source content.
    env["SOURCE_DATE_EPOCH"] = "1796688000"
    result = subprocess.run(command, cwd=source_root, env=env, capture_output=True, text=True)
    (output / "build-console.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        print(result.stdout + result.stderr)
        return result.returncode
    pdf = output / source.with_suffix(".pdf").name
    pages = page_count(pdf)
    aux = (output / source.with_suffix(".aux").name).read_text()
    boundary = re.search(r"\\newlabel\{sec:references\}\{\{[^}]*\}\{(\d+)\}", aux)
    if not boundary:
        raise RuntimeError("Missing references boundary: place \\label{sec:references} "
                           "after \\clearpage and before the bibliography.")
    references_start = int(boundary[1])
    main_pages = references_start - 1
    if not 1 <= main_pages < pages:
        raise RuntimeError("Invalid references boundary in the compiled document.")
    reference_pages = pages - main_pages
    log = (output / source.with_suffix(".log").name).read_text(errors="replace")
    unresolved = [line.strip() for line in log.splitlines()
                  if re.search(r"(?:Citation|Reference) .+ undefined|There were undefined", line)]
    warnings = [line.strip() for line in log.splitlines()
                if "Overfull" in line or "Warning:" in line]
    inputs = [source, source_root / "references.bib", source_root / "PRIMEarxiv.sty",
              *sorted((source_root / "media").glob("*"))]
    report = {
        "pdf": str(pdf), "pages": pages, "main_pages": main_pages,
        "reference_pages": reference_pages, "references_start_page": references_start,
        "max_pages": args.max_pages, "budget_excludes_references": True,
        "within_budget": main_pages <= args.max_pages, "unresolved_references": unresolved,
        "warnings": warnings,
        "compiler": subprocess.check_output([command[0], "--version"], text=True).strip(),
        "tex_bundle": BUNDLE,
        "source_sha256": {
            str(p.relative_to(source_root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in inputs if p.is_file()
        },
    }
    (output / "build-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"PDF: {pdf}\nMain content: {main_pages}/{args.max_pages} pages "
          f"(references excluded)\nReferences: {reference_pages} pages; total: {pages}")
    print(f"Build report: {output / 'build-report.json'}")
    if warnings:
        print(f"LaTeX warnings: {len(warnings)}; see build-report.json and main.log")
    if unresolved:
        print("FAIL: unresolved citations/references")
        return 3
    if main_pages > args.max_pages:
        print("FAIL: paper exceeds the page budget")
        return 2
    with ZipFile(output / "overleaf.zip", "w", ZIP_DEFLATED) as archive:
        for path in inputs:
            if path.is_file():
                archive.write(path, path.relative_to(source_root))
    print("PASS: paper fits the page budget")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from None

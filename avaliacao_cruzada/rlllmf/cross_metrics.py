"""Isolated worker for Experiment 1's exported automatic benchmark metrics."""

from __future__ import annotations

import argparse
import ast
import copy
import json
import re
import sys
from importlib.metadata import version
from pathlib import Path

from .cross_experiment import (
    METRIC_FIELDS,
    append_record,
    complete_generations,
    digest,
    read_json,
    resume_records,
    write_json,
)

FUNCTIONS = {"_get_nlp", "_get_sbert", "_word_erudition", "erudition_score",
             "_bertscore_fidelity", "_benchmark_scores"}
PACKAGES = ("textstat", "wordfreq", "spacy", "sentence-transformers", "pyenchant",
            "en-core-web-sm", "torch", "transformers", "numpy", "nltk", "pyphen",
            "datasets", "huggingface-hub", "tokenizers", "scipy", "scikit-learn")


def selected_functions(source):
    """Reuse source functions without importing the script or its training side effects."""
    tree = ast.parse(source)
    functions = [copy.deepcopy(n) for n in tree.body
                 if isinstance(n, ast.FunctionDef) and n.name in FUNCTIONS]
    if {n.name for n in functions} != FUNCTIONS:
        raise ValueError("Experiment 1 metric helpers are missing or have changed names")
    for function in functions:
        if function.name == "_benchmark_scores":
            returns = [n for n in ast.walk(function) if isinstance(n, ast.Return)]
            if len(returns) != 1 or not isinstance(returns[0].value, ast.Dict):
                raise ValueError("Unsupported Experiment 1 benchmark metric definition")
            result = returns[0].value
            # The source computes grammar internally, but its CSV exporter omits it.
            # Retain exactly the exported metrics, without requiring Java/LanguageTool.
            pairs = [(key, value) for key, value in zip(result.keys, result.values, strict=True)
                     if ast.literal_eval(key) != "grammar_correctness"]
            result.keys, result.values = [p[0] for p in pairs], [p[1] for p in pairs]
            if {ast.literal_eval(k) for k in result.keys} != set(METRIC_FIELDS) - {"fidelity"}:
                raise ValueError("Experiment 1 exported metric fields changed")
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_EXEMPT_POS":
                    constants[target.id] = ast.literal_eval(node.value)
    if "_EXEMPT_POS" not in constants:
        raise ValueError("Missing vocabulary POS exclusions")
    module = ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[]))
    return module, constants


def load_metrics(target):
    import enchant
    import spacy
    import textstat
    import torch
    from sentence_transformers import SentenceTransformer, util
    from wordfreq import zipf_frequency

    torch.set_num_threads(4)
    source = (target / "inputs/experiment1_metrics.py").read_bytes()
    manifest = read_json(target / "run.json")
    if digest(source) != manifest["metric_source_sha256"]:
        raise ValueError("Frozen Experiment 1 metric source changed")
    if not enchant.dict_exists("en_US"):
        raise ValueError("The metric environment needs an Enchant en_US dictionary")
    for line in (target / "inputs/metric-requirements.txt").read_text().splitlines():
        if "==" in line and not line.lstrip().startswith("#"):
            package, expected = line.strip().split("==", 1)
            if version(package) != expected:
                raise ValueError(f"Metric package {package} differs from its frozen pin; "
                                 "rerun with --install-metrics")
    module, constants = selected_functions(source.decode())
    namespace = {
        "re": re, "spacy": spacy, "textstat": textstat, "zipf_frequency": zipf_frequency,
        "util": util, "_en_dict": enchant.Dict("en_US"), "_nlp": None, "_sbert_model": None,
        **constants,
    }
    def sentence_transformer(name):
        return SentenceTransformer(name, device="cpu",
                                   revision=manifest["metrics"]["embedding_revision"])

    namespace["SentenceTransformer"] = sentence_transformer
    exec(compile(module, "frozen-experiment1-metric-helpers", "exec"), namespace)
    # Validate installation without running NLP or embedding inference.
    namespace["_get_nlp"]()
    runtime = {"python": sys.version, "packages": {p: version(p) for p in PACKAGES},
               "metric_source_sha256": digest(source),
               "selected_functions_sha256": digest(ast.dump(module).encode()),
               "embedding_revision": manifest["metrics"]["embedding_revision"],
               "dictionary_provider": {
                   key: getattr(namespace["_en_dict"].provider, key, None)
                   for key in ("name", "desc", "file")},
               "dictionary_files": {
                   str(path): digest(path.read_bytes())
                   for path in [Path("/usr/share/hunspell/en_US.dic"),
                                Path("/usr/share/hunspell/en_US.aff"),
                                *Path("/var/lib/aspell").glob("en_US*"),
                                *Path("/usr/lib/aspell").glob("en_US*")]
                   if path.is_file()},
               "excluded_metric": "grammar_correctness is not exported in benchmark_responses.csv",
               "empty_text": "null automatic metrics; included in Haiku with explicit coverage"}
    return namespace, runtime


def run_metrics(target, namespace, runtime):
    questions, generations = complete_generations(target)
    directory = target / "metrics"
    directory.mkdir(parents=True, exist_ok=True)
    runtime_path = directory / "runtime.json"
    if runtime_path.exists() and read_json(runtime_path) != runtime:
        raise ValueError("Metric runtime changed; do not mix scores from different environments")
    write_json(runtime_path, runtime)
    path = directory / "scores.jsonl"
    previous = resume_records(path)
    done = {(r["model"], r["prompt_id"]): r for r in previous}
    expected = {(model, q["prompt_id"]) for model in generations for q in questions}
    if len(done) != len(previous) or not done.keys() <= expected:
        raise ValueError("Duplicate or unexpected automatic metric record")
    with path.open("a") as stream:
        for name, answers in generations.items():
            for question, answer in zip(questions, answers, strict=True):
                key = (name, question["prompt_id"])
                response_hash = digest(answer["response"].encode())
                if key in done:
                    if done[key]["response_sha256"] != response_hash:
                        raise ValueError("Saved metrics refer to a different answer")
                    continue
                text = answer["response"]
                if not text.strip():
                    metrics = dict.fromkeys(METRIC_FIELDS)
                else:
                    metrics = namespace["_benchmark_scores"](text)
                    metrics["fidelity"] = round(
                        namespace["_bertscore_fidelity"](text, question["reference"]), 3)
                record = {"model": name, "prompt_id": question["prompt_id"],
                          "response_sha256": response_hash, "metrics": metrics}
                append_record(stream, record)
                done[key] = record
                print(f"Automatic metrics: {len(done)}/{len(expected)}", flush=True)
    differences = []
    for name, answers in generations.items():
        for answer in answers:
            current = done[name, answer["prompt_id"]]["metrics"]
            for field, legacy in answer.get("legacy_metrics", {}).items():
                if current[field] is not None:
                    differences.append({"model": name, "prompt_id": answer["prompt_id"],
                                        "metric": field, "csv_value": legacy,
                                        "recomputed": current[field],
                                        "difference": current[field] - legacy})
    write_json(directory / "legacy-reproduction.json", {
        "compared_values": len(differences),
        "max_absolute_difference": max((abs(r["difference"]) for r in differences), default=0),
        "differences": [r for r in differences if abs(r["difference"]) > 1e-9],
        "note": "All six models are recomputed with the same frozen functions and environment. "
                "CSV values are retained as an audit, not mixed with newly computed values.",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    namespace, runtime = load_metrics(args.target)
    if args.check:
        print(json.dumps({"metric_environment": "ready", **runtime}), flush=True)
        return
    run_metrics(args.target, namespace, runtime)


if __name__ == "__main__":
    main()

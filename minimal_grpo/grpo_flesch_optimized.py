"""
GRPO with target-readability reward.

Reward stack (gate runs first; scored components only reached if it passes):
  1. Length-hack gate   — zeroes reward if response is truncated mid-sentence
  2. BERTScore fidelity — semantic similarity vs. reference          (weight_fidelity)
     Uses contextual embeddings — checks meaning is preserved without
     anchoring the model to the reference's exact wording.
  3. Style score        — weighted sum of two sub-components:        (weight_style)
       • Flesch reading ease via flesch_target_reward()  (StyleWeights.flesch)
       • Zipf vocabulary rarity / simplicity             (StyleWeights.zipf)
     Both weights are explicit and flow through every call, so the
     effective vocabulary contribution to the total reward is simply
       weight_style × StyleWeights.zipf
     (e.g. 0.75 × 0.50 = 37.5 % for simple mode with zipf=0.50)

Style reward design:
  Both modes use flesch_target_reward(): reward peaks at 1.0 at a target
  Flesch ease score and falls off asymmetrically on either side.

    erudite  target=40  (academic journal territory, ~30-50)
             left_slope=40  — tolerates very hard text
             right_slope=20 — quickly penalises drifting toward popular
             zipf component rewards rare vocabulary (high Zipf score)

    simple   target=80  (plain English / popular science, ~70-90)
             left_slope=20  — quickly penalises drifting toward academic
             right_slope=40 — tolerates very simple text
             zipf component rewards common vocabulary (low Zipf score)

  This means both modes optimize toward a *region* of readability, not
  just a direction, which prevents degenerate outputs at the extremes.

StyleWeights dataclass carries all four sub-weights so they can be tuned
and compared without touching the reward functions:
  flesch  — fraction of the style score coming from Flesch reading ease
  zipf    — fraction of the style score coming from vocabulary complexity
  (flesch + zipf should sum to 1.0 for interpretable scaling)

Default configurations (also the __main__ starting points):
  StyleWeights.erudite() → flesch=0.70, zipf=0.30
  StyleWeights.simple()  → flesch=0.50, zipf=0.50   ← raised from 0.15 to give
                           vocabulary equal footing with sentence structure

All weights are explicit parameters — zero any component for ablation.

Memory optimisations (targeting 12 GB VRAM with a 3B model):
  1. FP16 weights — both trainable model and ref model loaded in torch.float16,
     halving the per-parameter memory footprint vs FP32.
  2. 8-bit Adam (bitsandbytes) — replaces the two FP32 momentum buffers with
     8-bit quantised versions, cutting optimiser memory by ~4×.
     Install:  pip install bitsandbytes
  3. Ref model CPU offload — the frozen reference model lives on CPU and is
     moved to GPU only for the KL divergence computation inside step(), then
     immediately moved back.  This frees ~2–4 GB that would otherwise be
     occupied by a model that is never updated.

Approximate VRAM budget for Qwen2.5-3B-Instruct at max_seqlen=196, G=4:
  Trainable model weights (FP16)   ~6  GB
  Activations + rollout buffer     ~2  GB
  8-bit Adam states                ~1.5 GB
  Ref model (CPU, not counted)      0  GB
  ─────────────────────────────────────────
  Total                            ~9.5 GB   (fits in 12 GB with ~2.5 GB headroom)

Benchmark:
  run_benchmark(model, tokenizer, label) scores a held-out question set and
  prints a comparison table. Call it three times — before training, after
  erudite training, and after simple training — to characterise style shift.

  Two output files are produced:
    benchmark_responses.csv  — per-question: question, base/erudite/simple answers
                                and per-answer style metrics; guaranteed N_BENCHMARK rows
    benchmark_summary.csv    — one row per model snapshot, aggregated metrics
                                + training_time_s column

Dataset: allenai/sciq
  SciQ has clean train / test splits (11 679 / 1 000 rows) covering Biology,
  Chemistry, Physics and Earth Science.  Each row pairs an open-ended science
  question with an explanatory support paragraph — the dissertative format
  needed to evaluate style transfer while preserving factual content.

Install deps:
  pip install wordfreq spacy textstat bert-score bitsandbytes
  pip install torch transformers datasets matplotlib
  python -m spacy download en_core_web_sm
"""

import csv
import os
import random
import time
import torch
import torch.nn.functional as F
from collections import defaultdict
from transformers import AutoModelForCausalLM, AutoTokenizer

import spacy
import textstat
from wordfreq import zipf_frequency  # noqa: F401 — used inside _word_erudition
from datasets import load_dataset

import re
from sentence_transformers import SentenceTransformer, util
from enchant import Dict  # pip install pyenchant
import language_tool_python
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe on headless servers
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

IMG_DIR = "img"
os.makedirs(IMG_DIR, exist_ok=True)


def strip_think_tags(text: str) -> str:
    """Remove <think>...</think> blocks from model output (e.g. Qwen3 reasoning traces)."""
    return re.sub(r"<think>[\w\W]*?</think>", "", text, flags=re.DOTALL).strip()

# ── device ────────────────────────────────────────────────────────────────────
DEVICE = (
    torch.accelerator.current_accelerator().type
    if torch.accelerator.is_available()
    else "cpu"
)

# ─────────────────────────────────────────────────────────────────────────────
# Dataset — allenai/sciq
# ─────────────────────────────────────────────────────────────────────────────

system_prompt = "Answer the following question clearly, concise, and completely. The answer should be a single textual paragraph."

_TRAIN_DATASET:     list[tuple[str, str]] | None = None
_BENCHMARK_DATASET: list[tuple[str, str]] | None = None


def _extract_pairs_sciq(
    hf_split,
    n: int,
    min_words: int = 20,
) -> list[tuple[str, str]]:
    pairs = []
    for row in hf_split:
        q       = row["question"].strip()
        support = row["support"].strip()
        if len(support.split()) < min_words:
            continue
        pairs.append((q, support))
        if len(pairs) >= n:
            break
    return pairs


def load_sciq_splits(
    n_train: int     = 500,
    n_benchmark: int = 100,
    min_words: int   = 20,
    seed: int        = 42,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    print("[data] loading allenai/sciq …")
    ds = load_dataset("allenai/sciq")

    train_pairs     = _extract_pairs_sciq(ds["train"], n_train,     min_words)
    benchmark_pairs = _extract_pairs_sciq(ds["test"],  n_benchmark, min_words)

    rng = random.Random(seed)
    rng.shuffle(train_pairs)
    rng.shuffle(benchmark_pairs)

    print(f"[data] {len(train_pairs)} train pairs, "
          f"{len(benchmark_pairs)} benchmark pairs loaded.")
    return train_pairs, benchmark_pairs


def get_train_dataset() -> list[tuple[str, str]]:
    global _TRAIN_DATASET
    if _TRAIN_DATASET is None:
        _TRAIN_DATASET, _ = load_sciq_splits()
    return _TRAIN_DATASET


def get_benchmark_dataset() -> list[tuple[str, str]]:
    global _BENCHMARK_DATASET
    if _BENCHMARK_DATASET is None:
        _, _BENCHMARK_DATASET = load_sciq_splits()
    return _BENCHMARK_DATASET


# ─────────────────────────────────────────────────────────────────────────────
# Reward helpers
# ─────────────────────────────────────────────────────────────────────────────

_EXEMPT_POS = {"CCONJ", "SCONJ", "DET", "PRON", "PART", "PUNCT", "SPACE", "ADP"}

_nlp         = None
_sbert_model = None
_lt_tool     = None

def _get_lt():
    global _lt_tool
    if _lt_tool is None:
        _lt_tool = language_tool_python.LanguageTool("en-US")
    return _lt_tool

def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp

def _get_sbert():
    global _sbert_model
    if _sbert_model is None:
        _sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _sbert_model

_en_dict = Dict("en_US")

def _word_erudition(lemma: str) -> float:
    if "\n" in lemma:
        return -1.5
    if re.fullmatch(r"\d+(st|nd|rd|th)?", lemma):
        return -1.0
    if not _en_dict.check(lemma):
        return -2.0
    zipf = zipf_frequency(lemma, "en")
    if zipf == 0.0:
        return +1.5
    elif zipf < 2.0:
        return 1.0
    elif zipf < 5.0:
        return (5.0 - zipf) / 3.0
    else:
        return -0.5 * (zipf - 5.0)


def erudition_score(text: str) -> float:
    nlp = _get_nlp()
    doc = nlp(text)
    scored = [
        tok for tok in doc
        if tok.pos_ not in _EXEMPT_POS
        and tok.is_alpha
    ]
    if not scored:
        return 0.0
    return sum(_word_erudition(tok.lemma_.lower()) for tok in scored) / len(scored)

def _word_simplicity(lemma: str) -> float:
    if "\n" in lemma:
        return -1.5 # Good using topics, but shouldn't overely on it
    if re.fullmatch(r"\d+(st|nd|rd|th)?", lemma):
        return -1.0 # Good using topics, but shouldn't overely on it
    if not _en_dict.check(lemma):
        return -2.0 # Use actual words
    zipf = zipf_frequency(lemma, "en")
    if zipf < 2.0:
        return -1.0
    elif zipf < 4.0:
        return -0.5 * (4.0 - zipf)
    else:
        return 0.33 * (zipf - 4.0)
    
def simplicity_score(text: str) -> float:
    nlp = _get_nlp()
    doc = nlp(text)
    scored = [
        tok for tok in doc
        if tok.pos_ not in _EXEMPT_POS
        and tok.is_alpha
    ]
    if not scored:
        return 0.0
    return sum(_word_simplicity(tok.lemma_.lower()) for tok in scored) / len(scored)

def flesch_target_reward(
    text: str,
    target: float,
    left_slope: float,
    right_slope: float,
) -> float:
    ease  = textstat.flesch_reading_ease(text)
    delta = ease - target
    if delta < 0:
        return max(0.0, 1.0 + delta / left_slope)
    else:
        return max(0.0, 1.0 - delta / right_slope)


def grammar_score(text: str) -> float:
    tool    = _get_lt()
    matches = tool.check(text)
    words   = len(text.split())
    if words == 0:
        return 0.0
    error_ratio = len(matches) / words
    return max(0.0, 1.0 - error_ratio)


def erudite_style_reward(
    text: str,
    weight_flesch: float = 0.7,
    weight_zipf:   float = 0.3,
) -> float:
    flesch_component = flesch_target_reward(
        text,
        target=40.0,
        left_slope=20.0,
        right_slope=20.0,
    )
    zipf_component = erudition_score(text)
    raw = weight_flesch * flesch_component + weight_zipf * zipf_component
    return raw - 0.2


def simple_style_reward(
    text: str,
    weight_flesch: float = 0.70,
    weight_zipf:   float = 0.30,
) -> float:
    flesch_component = flesch_target_reward(
        text,
        target=80.0,
        left_slope=40.0,
        right_slope=20.0,
    )
    zipf_component = simplicity_score(text)
    raw = weight_flesch * flesch_component + weight_zipf * zipf_component
    return raw - 0.2


def _length_hack_ok(response: str, max_tokens: int = 150) -> bool:
    tokens = response.split()
    if len(tokens) >= max_tokens:
        last_chunk = " ".join(tokens[-20:])
        if not any(p in last_chunk for p in (".", "!", "?")):
            return False
    return True


def _bertscore_fidelity(response: str, reference: str) -> float:
    model = _get_sbert()
    embeddings = model.encode([response, reference], convert_to_tensor=True)
    score = util.cos_sim(embeddings[0], embeddings[1]).item()
    return score


def composite_reward(
    prompt: str,
    response: str,
    reference: str,
    mode: str = "erudite",
    weight_fidelity: float = 0.3,
    weight_style: float    = 0.65,
    weight_grammar: float  = 0.05,
    fid_threshold: float = 0.35,
    style_weight_flesch: float | None = None,
    style_weight_zipf:   float | None = None,
) -> dict:
    if not _length_hack_ok(response):
        return dict(reward=0.0, fidelity=0.0, style=0.0, grammar=0.0,
                    flesch_ease=0.0, gate_pass=False,
                    style_weight_flesch=None, style_weight_zipf=None)

    fid = _bertscore_fidelity(response, reference)

    style_kwargs = {}
    if style_weight_flesch is not None:
        style_kwargs["weight_flesch"] = style_weight_flesch
    if style_weight_zipf is not None:
        style_kwargs["weight_zipf"] = style_weight_zipf

    if mode == "erudite":
        style = erudite_style_reward(response, **style_kwargs)
    else:
        style = simple_style_reward(response, **style_kwargs)

    grammar = grammar_score(response)

    final = (
        weight_fidelity * (fid if fid > fid_threshold else -1.0)
        + weight_style   * style
        + weight_grammar * grammar   # computed but not used in signal
    )
    return dict(
        reward=final,
        fidelity=fid,
        fidelity_for_scoring=fid if fid > fid_threshold else -1.0,
        style=style,
        grammar=grammar,
        flesch_ease=round(textstat.flesch_reading_ease(response), 1),
        gate_pass=True,
        style_weight_flesch=style_kwargs.get("weight_flesch"),
        style_weight_zipf=style_kwargs.get("weight_zipf"),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Training history & plots
# ─────────────────────────────────────────────────────────────────────────────

class TrainingHistory:
    """
    Accumulates per-step scalars during a GRPO training run and exposes
    smoothed-plot helpers.

    Tracked metrics
    ───────────────
    Optimiser / policy (from GRPO.step return dict):
      loss, kl, reward, ratio, clipped_frac, advantage_abs, grad_norm

    Reward breakdown (from composite_reward, averaged across rollouts):
      reward_mean  — mean total reward across the G rollouts
      reward_std   — std of total reward (spread within the rollout group)
      fidelity     — mean BERTScore fidelity
      style        — mean style score
      grammar      — mean grammar score
      flesch_ease  — mean Flesch reading ease
    """

    def __init__(self, mode: str):
        self.mode    = mode
        self.steps:  list[int] = []
        self.data:   dict[str, list[float]] = defaultdict(list)

    def record(self, step: int, opt_metrics: dict, reward_infos: list[dict]):
        self.steps.append(step)

        # — optimiser metrics from GRPO.step() —
        for k, v in opt_metrics.items():
            self.data[k].append(float(v))

        # — reward breakdown averaged over rollouts —
        gate_ok = [r for r in reward_infos if r["gate_pass"]]
        src     = gate_ok if gate_ok else reward_infos

        def _mean(key):
            vals = [r[key] for r in src if isinstance(r.get(key), (int, float))]
            return float(np.mean(vals)) if vals else 0.0

        self.data["reward_mean"].append(_mean("reward"))
        self.data["reward_std"].append(
            float(np.std([r["reward"] for r in src])) if src else 0.0
        )
        self.data["fidelity"].append(_mean("fidelity"))
        self.data["style"].append(_mean("style"))
        self.data["grammar"].append(_mean("grammar"))
        self.data["flesch_ease"].append(_mean("flesch_ease"))

    # ── plotting helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _smooth(vals: list[float], window: int = 20) -> np.ndarray:
        """Exponential moving average with the given window (half-life)."""
        alpha = 2.0 / (window + 1)
        out   = np.empty(len(vals))
        ema   = vals[0]
        for i, v in enumerate(vals):
            ema    = alpha * v + (1 - alpha) * ema
            out[i] = ema
        return out

    def _ax_plot(self, ax, key: str, label: str, color: str, smooth: int = 20):
        """Plot raw (faint) + smoothed (bold) on the given axes."""
        vals = self.data.get(key, [])
        if not vals:
            return
        xs = self.steps
        ax.plot(xs, vals, color=color, alpha=0.18, linewidth=0.8)
        ax.plot(xs, self._smooth(vals, smooth), color=color,
                linewidth=1.8, label=label)
        ax.set_xlim(xs[0], xs[-1])

    def save_training_plots(self, smooth: int = 20) -> str:
        """
        Save a 3×3 grid of training curves to img/<mode>_training.png.
        Returns the file path.
        """
        PALETTE = {
            "loss":          "#e05263",
            "kl":            "#f5a623",
            "reward_mean":   "#4caf7d",
            "fidelity":      "#5b9bd5",
            "style":         "#a97fc4",
            "grammar":       "#00b4d8",
            "flesch_ease":   "#ff9f1c",
            "clipped_frac":  "#bdbdbd",
            "grad_norm":     "#ef5350",
        }

        layout = [
            # (key,          y-label,              title)
            ("loss",         "surrogate loss",      "Policy Loss"),
            ("kl",           "KL divergence",       "KL vs Ref"),
            ("reward_mean",  "reward",              "Mean Reward (±std)"),
            ("fidelity",     "cosine sim",          "Fidelity (BERTScore proxy)"),
            ("style",        "style reward",        "Style Score"),
            ("flesch_ease",  "Flesch ease",         "Flesch Reading Ease"),
            ("grammar",      "grammar score",       "Grammar Score"),
            ("clipped_frac", "fraction",            "PPO Clipped Fraction"),
            ("grad_norm",    "‖∇‖",                 "Gradient Norm"),
        ]

        fig, axes = plt.subplots(3, 3, figsize=(15, 11))
        fig.suptitle(
            f"Training curves — {self.mode} mode  "
            f"({len(self.steps)} steps)",
            fontsize=14, fontweight="bold", y=1.01,
        )
        axes = axes.flatten()

        for ax, (key, ylabel, title) in zip(axes, layout):
            color = PALETTE.get(key, "#888888")
            self._ax_plot(ax, key, label="EMA", color=color, smooth=smooth)

            # shade ±std band for reward
            if key == "reward_mean" and "reward_std" in self.data:
                mu  = np.array(self.data["reward_mean"])
                std = np.array(self.data["reward_std"])
                ax.fill_between(
                    self.steps,
                    self._smooth((mu - std).tolist(), smooth),
                    self._smooth((mu + std).tolist(), smooth),
                    alpha=0.15, color=color, label="±1 std",
                )

            ax.set_xlabel("step", fontsize=9)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.legend(fontsize=8)
            ax.grid(True, linewidth=0.4, alpha=0.4)
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3g"))
            ax.tick_params(labelsize=8)

        fig.tight_layout()
        path = os.path.join(IMG_DIR, f"{self.mode}_training.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[plots] training curves saved → {path}")
        return path


# ─────────────────────────────────────────────────────────────────────────────
# Benchmark comparison plot
# ─────────────────────────────────────────────────────────────────────────────

def save_benchmark_comparison_plot(
    summary_csv: str = "benchmark_summary.csv",
    out_path: str | None = None,
) -> str:
    """
    Read the benchmark summary CSV and save a grouped-bar comparison chart
    to img/benchmark_comparison.png (or out_path if given).

    Metrics plotted: erudition, fidelity, fk_grade, flesch_ease,
                     avg_word_len, ttr
    Each metric gets its own subplot; bars are grouped by model snapshot
    (base, erudite, simple).
    """
    if out_path is None:
        out_path = os.path.join(IMG_DIR, "benchmark_comparison.png")

    # ── read CSV ──────────────────────────────────────────────────────────────
    rows: list[dict] = []
    with open(summary_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        print("[plots] benchmark summary CSV is empty — skipping comparison plot.")
        return ""

    models  = [r["label"] for r in rows]
    metrics = ["erudition", "fidelity", "fk_grade", "flesch_ease", "avg_word_len", "ttr"]
    metric_labels = {
        "erudition":   "Erudition\nscore",
        "fidelity":    "Fidelity\n(cosine sim)",
        "fk_grade":    "F-K Grade\nlevel",
        "flesch_ease": "Flesch\nEase",
        "avg_word_len": "Avg Word\nLength",
        "ttr":         "TTR\n(vocab richness)",
    }

    # colour palette — one colour per model snapshot
    palette = ["#5b9bd5", "#e05263", "#4caf7d",
               "#f5a623", "#a97fc4", "#00b4d8"]
    colors  = {m: palette[i % len(palette)] for i, m in enumerate(models)}

    n_metrics = len(metrics)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.suptitle(
        "Benchmark comparison — base vs erudite vs simple",
        fontsize=14, fontweight="bold",
    )
    axes = axes.flatten()

    x     = np.arange(len(models))
    width = 0.6 / max(len(models), 1)   # thin bars with breathing room

    for ax, metric in zip(axes, metrics):
        vals = []
        for r in rows:
            try:
                vals.append(float(r.get(metric, 0)))
            except (ValueError, TypeError):
                vals.append(0.0)

        bars = ax.bar(
            x,
            vals,
            width=0.55,
            color=[colors[m] for m in models],
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        # value labels above each bar
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01 * max(abs(v), 0.01),
                f"{v:.2f}",
                ha="center", va="bottom", fontsize=8,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=9)
        ax.set_ylabel(metric_labels[metric], fontsize=9)
        ax.set_title(metric_labels[metric].replace("\n", " "),
                     fontsize=10, fontweight="bold")
        ax.grid(axis="y", linewidth=0.4, alpha=0.4, zorder=0)
        ax.tick_params(labelsize=8)
        # zero baseline
        ax.axhline(0, color="black", linewidth=0.5, zorder=2)

    # shared legend
    handles = [
        plt.Rectangle((0, 0), 1, 1, fc=colors[m], ec="white", lw=0.6)
        for m in models
    ]
    fig.legend(
        handles, models,
        title="Model snapshot",
        loc="lower center",
        ncol=len(models),
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, -0.04),
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plots] benchmark comparison saved → {out_path}")
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# Benchmark
# ─────────────────────────────────────────────────────────────────────────────

def _greedy_generate(model, tokenizer, prompt: str, max_new_tokens: int = 512) -> str:
    """Single greedy decode — deterministic, no sampling."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = out[0][inputs.input_ids.shape[1]:]
    return strip_think_tags(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())


def _benchmark_scores(text: str) -> dict:
    """All style metrics used in the comparison table."""
    words = [w for w in text.lower().split() if w.isalpha()]
    return {
        "erudition":   round(erudition_score(text), 3),
        "fk_grade":    round(textstat.flesch_kincaid_grade(text), 1),
        "flesch_ease": round(textstat.flesch_reading_ease(text), 1),
        "grammar_correctness": round(grammar_score(text), 1),
        "avg_word_len": round(
            sum(len(w) for w in words) / len(words) if words else 0, 2
        ),
        "ttr": round(len(set(words)) / len(words) if words else 0, 3),
    }


def run_benchmark(
    model,
    tokenizer,
    label: str,
    max_new_tokens: int = 120,
    print_responses: bool = False,
) -> tuple[dict, list[dict]]:
    model.eval()
    all_scores    = []
    per_q_rows    = []
    benchmark_data = get_benchmark_dataset()

    print(f"\n[benchmark] running '{label}' on {len(benchmark_data)} questions …")
    for i, (q, ref) in enumerate(benchmark_data):
        prompt   = system_prompt + f"\nQuestion: {q}\nAnswer:"
        response = _greedy_generate(model, tokenizer, prompt, max_new_tokens)
        scores   = _benchmark_scores(response)
        scores["fidelity"] = round(_bertscore_fidelity(response, ref), 3)

        all_scores.append(scores)

        row = {
            "question":  q,
            "reference": ref,
            f"{label}_response":    response,
            f"{label}_erudition":   scores["erudition"],
            f"{label}_fidelity":    scores["fidelity"],
            f"{label}_fk_grade":    scores["fk_grade"],
            f"{label}_flesch_ease": scores["flesch_ease"],
            f"{label}_grammar_correctness": scores["grammar_correctness"],
            f"{label}_avg_word_len":scores["avg_word_len"],
            f"{label}_ttr":         scores["ttr"],
        }
        per_q_rows.append(row)

        if print_responses:
            print(f"\n  Q{i}: {q}")
            print(f"  A: {response[:200]}")
            print(f"     {scores}")
            print(f"-------------")

    keys = all_scores[0].keys()
    agg = {k: round(sum(s[k] for s in all_scores) / len(all_scores), 3) for k in keys}
    agg["label"] = label
    return agg, per_q_rows


def print_benchmark_table(results: list[dict]) -> None:
    """Pretty-print a comparison table from a list of run_benchmark() dicts."""
    metrics = ["erudition", "fidelity", "fk_grade", "flesch_ease", "avg_word_len", "ttr", "training_time_s"]
    headers = ["model", "erudition", "fidelity", "fk_grade", "flesch_ease", "avg_word_len", "ttr", "train_time_s"]
    col_w   = [16, 10, 10, 10, 12, 13, 8, 14]

    def row(cells):
        return "│ " + " │ ".join(
            str(c).ljust(w) for c, w in zip(cells, col_w)
        ) + " │"

    sep = "├─" + "─┼─".join("─" * w for w in col_w) + "─┤"
    top = "┌─" + "─┬─".join("─" * w for w in col_w) + "─┐"
    bot = "└─" + "─┴─".join("─" * w for w in col_w) + "─┘"

    print("\n" + top)
    print(row(headers))
    print(sep)
    for r in results:
        cells = [r["label"]] + [r.get(m, "N/A") for m in metrics]
        print(row(cells))
    print(bot)


def save_benchmark_responses_csv(
    base_rows:    list[dict],
    erudite_rows: list[dict],
    simple_rows:  list[dict],
    path: str = "benchmark_responses.csv",
) -> None:
    """Save a side-by-side per-question comparison CSV."""
    if not (len(base_rows) == len(erudite_rows) == len(simple_rows)):
        raise ValueError(
            f"Row count mismatch: base={len(base_rows)}, "
            f"erudite={len(erudite_rows)}, simple={len(simple_rows)}. "
            "All three benchmark runs must cover the same question set."
        )

    for idx, (b, e, s) in enumerate(zip(base_rows, erudite_rows, simple_rows)):
        if not (b["question"] == e["question"] == s["question"]):
            raise ValueError(
                f"Question mismatch at index {idx}:\n"
                f"  base:    {b['question']}\n"
                f"  erudite: {e['question']}\n"
                f"  simple:  {s['question']}"
            )

    fieldnames = [
        "question", "reference",
        "base_response",    "base_erudition",    "base_fidelity",
        "base_fk_grade",    "base_flesch_ease",  "base_avg_word_len",    "base_ttr",
        "erudite_response", "erudite_erudition", "erudite_fidelity",
        "erudite_fk_grade", "erudite_flesch_ease","erudite_avg_word_len", "erudite_ttr",
        "simple_response",  "simple_erudition",  "simple_fidelity",
        "simple_fk_grade",  "simple_flesch_ease", "simple_avg_word_len",  "simple_ttr",
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for b, e, s in zip(base_rows, erudite_rows, simple_rows):
            merged = {**b, **e, **s}
            writer.writerow({k: merged.get(k, "") for k in fieldnames})

    print(f"[benchmark] per-question responses saved to {path}  ({len(base_rows)} rows)")


def save_benchmark_summary_csv(
    results: list[dict],
    path: str = "benchmark_summary.csv",
) -> None:
    """Save aggregated benchmark metrics to a CSV — one row per model snapshot."""
    metrics    = ["erudition", "fidelity", "fk_grade", "flesch_ease", "avg_word_len", "ttr", "training_time_s"]
    fieldnames = ["label"] + metrics

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, "N/A") for k in fieldnames})

    print(f"[benchmark] summary saved to {path}")


# ─────────────────────────────────────────────────────────────────────────────
# GRPO trainer
# ─────────────────────────────────────────────────────────────────────────────

class GRPO:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        mode: str = "erudite",
        style_weight_flesch: float | None = None,
        style_weight_zipf:   float | None = None,
    ):
        assert mode in ("erudite", "simple"), "mode must be 'erudite' or 'simple'"
        self.mode                = mode
        self.style_weight_flesch = style_weight_flesch
        self.style_weight_zipf   = style_weight_zipf
        self.num_rollouts        = 4
        self.max_new_tokens      = 80
        self.max_seqlen          = 196
        self.epsilon             = 0.2
        self.beta                = 0.04
        self.minibatch           = 2

        # Training history for this run
        self.history = TrainingHistory(mode=mode)

        flesch_str = f"{style_weight_flesch:.2f}" if style_weight_flesch is not None else "default"
        zipf_str   = f"{style_weight_zipf:.2f}"   if style_weight_zipf   is not None else "default"
        print(f"[GRPO] mode={mode} | style_weight_flesch={flesch_str} | "
              f"style_weight_zipf={zipf_str} | device={DEVICE}")

        print("[GRPO] loading trainable model in FP16 …")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float16,
        ).to(DEVICE)

        print("[GRPO] loading ref model in FP16 on CPU (offloaded) …")
        self.ref_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float16,
        )   # intentionally no .to(DEVICE) — stays on CPU
        for p in self.ref_model.parameters():
            p.requires_grad_(False)
        self.ref_model.eval()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        try:
            import bitsandbytes as bnb
            self.optimizer = bnb.optim.AdamW8bit(
                self.model.parameters(), lr=5e-6,
            )
            print("[GRPO] using 8-bit AdamW (bitsandbytes)")
        except ImportError:
            print("[GRPO] bitsandbytes not found — falling back to FP32 AdamW.")
            print("       Install with:  pip install bitsandbytes")
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=5e-6,
            )

    # ── generation ───────────────────────────────────────────────────────────

    @torch.no_grad()
    def _generate(self, prompts: list[str]):
        outputs, masks = [], []
        B = len(prompts)
        eos_ids = self.model.generation_config.eos_token_id
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]
        for p in prompts:
            for _ in range(self.num_rollouts):
                inputs     = self.tokenizer(p, return_tensors="pt").to(DEVICE)
                prompt_len = inputs.input_ids.shape[1]
                output     = inputs.input_ids
                past       = None

                for _ in range(self.max_new_tokens):
                    ids  = output if past is None else output[:, -1:]
                    out  = self.model(ids, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    probs   = torch.softmax(out.logits[:, -1], dim=-1)
                    next_id = torch.multinomial(probs, 1)
                    output  = torch.cat([output, next_id], dim=1)
                    if next_id.item() in eos_ids:
                        break

                output = output[0][: self.max_seqlen]
                seqlen = len(output)
                pad_len = self.max_seqlen - seqlen
                output = F.pad(output, (0, pad_len), value=self.tokenizer.pad_token_id)

                mask = torch.zeros(self.max_seqlen, dtype=torch.long, device=DEVICE)
                mask[prompt_len:seqlen] = 1

                outputs.append(output)
                masks.append(mask)

        outputs = torch.stack(outputs).view(B, self.num_rollouts, self.max_seqlen)
        masks   = torch.stack(masks).view(B, self.num_rollouts, self.max_seqlen)
        return outputs, masks

    # ── reward ───────────────────────────────────────────────────────────────

    def compute_rewards(
        self,
        outputs: torch.Tensor,
        prompts: list[str],
        references: list[str],
    ) -> tuple[torch.Tensor, list[dict]]:
        B, G, _ = outputs.shape
        all_rewards, all_info = [], []

        for i in range(B):
            prompt_text = prompts[i]
            reference   = references[i]
            for j in range(G):
                text = self.tokenizer.decode(outputs[i][j], skip_special_tokens=True)
                if text.startswith(prompt_text):
                    text = text[len(prompt_text):].strip()
                text = strip_think_tags(text)
                info = composite_reward(
                    prompt_text, text, reference,
                    mode=self.mode,
                    style_weight_flesch=self.style_weight_flesch,
                    style_weight_zipf=self.style_weight_zipf,
                )
                all_rewards.append(info["reward"])
                all_info.append(info)

        rewards = torch.tensor(all_rewards, device=DEVICE).view(B, G)
        return rewards, all_info

    # ── GRPO update step ─────────────────────────────────────────────────────

    def step(
        self,
        outputs: torch.Tensor,
        masks: torch.Tensor,
        rewards: torch.Tensor,
    ) -> dict:
        advantage = (rewards - rewards.mean(-1, keepdim=True)) / (
            rewards.std(-1, keepdim=True, correction=0) + 1e-8
        )

        B, G, T = outputs.shape
        mask = masks[..., 1:]

        def _logprob_from(m):
            logits    = m(outputs.view(B * G, T)).logits.view(B, G, T, -1)
            log_probs = F.log_softmax(logits, dim=-1)
            shift_logp    = log_probs[:, :, :-1, :]
            shift_targets = outputs[:, :, 1:, None]
            return shift_logp.gather(-1, shift_targets).squeeze(-1)

        with torch.no_grad():
            old_log_probs = _logprob_from(self.model)

            self.ref_model.to(DEVICE)
            ref_log_probs = _logprob_from(self.ref_model)
            self.ref_model.to("cpu")
            torch.cuda.empty_cache()

        for _ in range(self.minibatch):
            log_probs = _logprob_from(self.model)
            ratio     = torch.exp(log_probs - old_log_probs)

            loss1 = ratio * advantage.view(B, G, 1)
            loss2 = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon) * advantage.view(B, G, 1)
            surrogate_loss = -torch.minimum(loss1, loss2)

            kl         = log_probs - ref_log_probs
            total_loss = surrogate_loss + kl * self.beta
            total_loss = (total_loss * mask).sum() / self.max_seqlen / B / G

            self.optimizer.zero_grad()
            total_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=10.0
            )
            self.optimizer.step()

        clipped = (
            ((ratio.detach() < 1 - self.epsilon) | (ratio.detach() > 1 + self.epsilon))
            * mask
        ).sum() / mask.sum().clamp(min=1.0)

        return dict(
            loss=surrogate_loss.detach().mean().item(),
            kl=kl.detach().mean().item(),
            reward=rewards.detach().mean().item(),
            ratio=ratio.detach().mean().item(),
            clipped_frac=clipped.item(),
            advantage_abs=advantage.detach().abs().mean().item(),
            grad_norm=grad_norm.item(),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

def train(
    mode: str = "erudite",
    steps: int = 200,
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    output_dir: str | None = None,
    style_weight_flesch: float | None = None,
    style_weight_zipf:   float | None = None,
    plot_every: int = 50,
) -> tuple[GRPO, float]:
    """
    Train and return (grpo, training_time_s).

    training_time_s is the wall-clock seconds spent inside the training loop
    (excludes model loading and dataset initialisation).  It is added to the
    aggregated benchmark dict under the key 'training_time_s' so it appears
    in both the printed table and the summary CSV.

    Parameters
    ----------
    mode       : "erudite" or "simple"
    steps      : number of GRPO update steps.
                 Recommended values:
                   30  — quick smoke-test, confirms reward signal is working
                   200 — production run, style shift clearly visible in benchmark
                   500 — extended run, diminishing returns expected past this point
    model_name : HuggingFace model id to fine-tune
    output_dir : saves the trained model and tokenizer here after training.
                 Defaults to "./<mode>_model" when None.
    style_weight_flesch : passed to GRPO and from there to composite_reward on
                 every rollout.  None → use the mode's default.
    style_weight_zipf   : likewise.  None → mode default.
    plot_every  : save an intermediate training plot every this many steps.
                 Set to 0 to skip intermediate saves (final plot is always saved).
    """
    if output_dir is None:
        output_dir = f"./{mode}_model"

    grpo = GRPO(
        model_name=model_name,
        mode=mode,
        style_weight_flesch=style_weight_flesch,
        style_weight_zipf=style_weight_zipf,
    )

    train_data = get_train_dataset()

    t0 = time.perf_counter()

    for step_idx in range(steps):
        question, reference = random.choice(train_data)
        prompts    = [system_prompt + f"\nQuestion: {question}\nAnswer:"]
        references = [reference]

        outputs, masks = grpo._generate(prompts)
        rewards, info  = grpo.compute_rewards(outputs, prompts, references)
        metrics        = grpo.step(outputs, masks, rewards)

        # ── record history ────────────────────────────────────────────────────
        grpo.history.record(step=step_idx, opt_metrics=metrics, reward_infos=info)

        print(f"\n{'─'*12} step {step_idx:03d}/{steps} {'─'*12}")
        last_text = grpo.tokenizer.decode(outputs[-1][-1], skip_special_tokens=True)
        if last_text.startswith(prompts[-1]):
            last_text = last_text[len(prompts[-1]):].strip()
        last_text = strip_think_tags(last_text)
        print(f"[response]  {last_text[:200]}")

        last_info = info[-1]
        print(
            f"[reward]    total={last_info['reward']:.3f}  "
            f"fidelity={last_info['fidelity']:.3f}  "
            f"fid_used={last_info['fidelity_for_scoring']:.3f}  "
            f"style={last_info['style']:.3f}  "
            f"flesch={last_info['flesch_ease']:.1f}  "
            f"grammar={last_info['grammar']:.1f}  "
            f"gate={'✓' if last_info['gate_pass'] else '✗'}"
        )
        print("  ".join(f"{k}={v:.3f}" for k, v in metrics.items()))

        # ── intermediate plot ─────────────────────────────────────────────────
        if plot_every > 0 and (step_idx + 1) % plot_every == 0:
            grpo.history.save_training_plots()

    training_time_s = round(time.perf_counter() - t0, 1)
    print(f"\n[train] {mode} training finished in {training_time_s}s")

    # ── final training curves plot ────────────────────────────────────────────
    grpo.history.save_training_plots()

    print(f"[train] saving {mode} model to '{output_dir}' …")
    grpo.model.save_pretrained(output_dir)
    grpo.tokenizer.save_pretrained(output_dir)
    print(f"[train] saved. Load later with:")
    print(f"        AutoModelForCausalLM.from_pretrained('{output_dir}')")
    print(f"        AutoTokenizer.from_pretrained('{output_dir}')")

    return grpo, training_time_s


# ─────────────────────────────────────────────────────────────────────────────
# Entry point — full experiment
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    MODEL_NAME    = "Qwen/Qwen2.5-0.5B-Instruct"
    STEPS         = 20
    RESPONSES_CSV = "benchmark_responses.csv"
    SUMMARY_CSV   = "benchmark_summary.csv"
    N_TRAIN       = 500
    N_BENCHMARK   = 10

    # Load SciQ once upfront so both training runs share the same split.
    _TRAIN_DATASET, _BENCHMARK_DATASET = load_sciq_splits(
        n_train=N_TRAIN, n_benchmark=N_BENCHMARK
    )

    # ── 1. Benchmark base model ───────────────────────────────────────────────
    print("[main] loading base model for benchmark …")
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
    ).to(DEVICE)
    base_tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    base_agg, base_rows = run_benchmark(base_model, base_tok, label="base",
                                        print_responses=True)
    base_agg["training_time_s"] = "N/A"

    del base_model
    torch.cuda.empty_cache()

    # ── 2. Train erudite model ────────────────────────────────────────────────
    grpo_erudite, erudite_time = train(
        mode="erudite",
        steps=STEPS,
        model_name=MODEL_NAME,
        output_dir="./erudite_model",
        style_weight_flesch=None,   # None → erudite default (0.70)
        style_weight_zipf=None,     # None → erudite default (0.30)
        plot_every=50,
    )
    erudite_agg, erudite_rows = run_benchmark(grpo_erudite.model,
                                              grpo_erudite.tokenizer,
                                              label="erudite",
                                              print_responses=True)
    erudite_agg["training_time_s"] = erudite_time
    del grpo_erudite
    torch.cuda.empty_cache()

    # ── 3. Train simple model ─────────────────────────────────────────────────
    grpo_simple, simple_time = train(
        mode="simple",
        steps=STEPS,
        model_name=MODEL_NAME,
        output_dir="./simple_model",
        style_weight_flesch=None,   # None → simple default (0.50)
        style_weight_zipf=None,     # None → simple default (0.50)
        plot_every=50,
    )
    simple_agg, simple_rows = run_benchmark(grpo_simple.model,
                                            grpo_simple.tokenizer,
                                            label="simple",
                                            print_responses=True)
    simple_agg["training_time_s"] = simple_time
    del grpo_simple
    torch.cuda.empty_cache()

    # ── 4. Print and save results ─────────────────────────────────────────────
    all_agg = [base_agg, erudite_agg, simple_agg]
    print_benchmark_table(all_agg)

    save_benchmark_responses_csv(base_rows, erudite_rows, simple_rows,
                                 path=RESPONSES_CSV)
    save_benchmark_summary_csv(all_agg, path=SUMMARY_CSV)

    # ── 5. Benchmark comparison plot ─────────────────────────────────────────
    # Reads SUMMARY_CSV immediately after writing it.
    save_benchmark_comparison_plot(summary_csv=SUMMARY_CSV)
# GRPO Readability Fine-Tuning

Fine-tune a small language model to answer science questions in two distinct registers — **academic/erudite** and **plain/simple** — using Group Relative Policy Optimisation (GRPO) with a composite readability reward.

---

## Table of Contents

1. [Motivation](#motivation)
2. [Background: GRPO](#background-grpo)
3. [Reward Design](#reward-design)
   - [Length-Hack Gate](#1-length-hack-gate)
   - [Fidelity (BERTScore proxy)](#2-fidelity-bertscore-proxy)
   - [Style Score](#3-style-score)
     - [Flesch Reading Ease component](#31-flesch-reading-ease-component)
     - [Vocabulary component](#32-vocabulary-component-erudition--simplicity)
   - [Grammar Score](#4-grammar-score)
   - [Composite Reward](#5-composite-reward)
4. [Erudite vs. Simple: How they differ](#erudite-vs-simple-how-they-differ)
5. [Code Walkthrough](#code-walkthrough)
   - [Project structure](#project-structure)
   - [Key classes and functions](#key-classes-and-functions)
6. [Dataset: allenai/sciq](#dataset-allenaisciq)
7. [Memory Optimisations](#memory-optimisations)
8. [Installation](#installation)
9. [Usage](#usage)
10. [Outputs and Benchmarks](#outputs-and-benchmarks)

---

## Motivation

The same factual content can be communicated in very different ways depending on the audience. A science paragraph aimed at a university student should use precise, domain-specific vocabulary and complex sentence structure; one aimed at a child should use short sentences and everyday words.

This project trains **two fine-tuned variants of Qwen2.5-0.5B-Instruct** on the SciQ science-question dataset:

| Variant | Target audience | Flesch ease target | Vocabulary goal |
|---|---|---|---|
| **Erudite** | Academic / university | ~30–50 | Rare, domain-specific words |
| **Simple** | Children / general public | ~70–90 | Common, high-frequency words |

Both models are trained with **GRPO**, a reinforcement-learning algorithm that shapes the model's output distribution using a reward signal — in this case, a carefully engineered readability reward — without requiring human annotations.

---

## Background: GRPO

GRPO (Group Relative Policy Optimisation) is a policy-gradient algorithm adapted for language model fine-tuning. At each training step it:

1. **Rolls out** G responses to the same prompt from the current policy π_θ.
2. **Scores** each response with the reward function R(·).
3. **Normalises** the rewards within the group to form advantages:

$$\hat{A}_{i} = \frac{R_i - \mu_G}{\sigma_G + \varepsilon}, \quad \mu_G = \frac{1}{G}\sum_{j=1}^G R_j, \quad \sigma_G = \sqrt{\frac{1}{G}\sum_{j=1}^G (R_j - \mu_G)^2}$$

4. **Updates** the policy with a clipped PPO-style surrogate loss plus a KL penalty against a frozen reference policy π_ref:

$$\mathcal{L}(\theta) = -\mathbb{E}\left[\min\!\left(\rho_t \hat{A}_t,\; \mathrm{clip}(\rho_t, 1-\varepsilon, 1+\varepsilon)\hat{A}_t\right)\right] + \beta \cdot \mathrm{KL}(\pi_\theta \| \pi_{\mathrm{ref}})$$

where $\rho_t = \frac{\pi_\theta(a_t|s_t)}{\pi_{\mathrm{old}}(a_t|s_t)}$ is the probability ratio, $\varepsilon = 0.2$ is the clip threshold, and $\beta = 0.04$ controls the strength of the KL penalty that prevents the model drifting too far from its initialisation.

The advantage normalisation is what makes GRPO efficient: it only requires reward *differences* within a rollout group, not absolute scores, so the reward function does not need to be calibrated to any particular scale.

In this implementation: G = 4, max new tokens = 80, context window = 196 tokens.

---

## Reward Design

The total reward for a generated response is a weighted sum of three components, preceded by a hard gate:

$$R_{\mathrm{total}} = \mathbf{1}_{\mathrm{gate}} \cdot \left( w_f \cdot R_{\mathrm{fidelity}} + w_s \cdot R_{\mathrm{style}} + w_g \cdot R_{\mathrm{grammar}} \right)$$

Default weights: $w_f = 0.30$, $w_s = 0.65$, $w_g = 0.05$.

### 1. Length-Hack Gate

Before computing any scored component, the response passes through a binary gate:

$$\mathbf{1}_{\mathrm{gate}} = \begin{cases} 0 & \text{if } |w| \geq T_{\max} \text{ and no sentence-ending punctuation in the last 20 tokens} \\ 1 & \text{otherwise} \end{cases}$$

If the gate fires (returns 0), the entire reward is zeroed. This prevents the model learning a **length hack**: generating very long sequences that pad readability metrics without actually completing a coherent answer.

```python
def _length_hack_ok(response: str, max_tokens: int = 150) -> bool:
    tokens = response.split()
    if len(tokens) >= max_tokens:
        last_chunk = " ".join(tokens[-20:])
        if not any(p in last_chunk for p in (".", "!", "?")):
            return False
    return True
```

### 2. Fidelity (BERTScore proxy)

The fidelity signal measures how semantically close the generated response is to the reference answer in the dataset. It uses a **sentence-transformer cosine similarity** as a lightweight BERTScore proxy:

$$R_{\mathrm{fidelity}}(y, r) = \cos\!\left(\mathbf{e}(y),\, \mathbf{e}(r)\right) \in [-1, 1]$$

where $\mathbf{e}(\cdot)$ is the embedding from `all-MiniLM-L6-v2`.

A threshold $\tau = 0.35$ is applied before multiplying by the weight:

$$\tilde{R}_{\mathrm{fidelity}} = \begin{cases} R_{\mathrm{fidelity}} & \text{if } R_{\mathrm{fidelity}} > \tau \\ -1.0 & \text{otherwise} \end{cases}$$

This means: if the response is semantically too far from the reference (cosine similarity ≤ 0.35), it receives a **hard penalty of −1.0** instead of a small positive score. The model is therefore forced to preserve meaning even as it reshapes style. Without this, style optimisation could trivially improve by producing beautiful-but-vacuous prose.

```python
def _bertscore_fidelity(response: str, reference: str) -> float:
    model = _get_sbert()
    embeddings = model.encode([response, reference], convert_to_tensor=True)
    return util.cos_sim(embeddings[0], embeddings[1]).item()
```

### 3. Style Score

The style reward is a weighted combination of a **readability component** (Flesch reading ease) and a **vocabulary component** (word frequency analysis):

$$R_{\mathrm{style}} = w_{\mathrm{flesch}} \cdot R_{\mathrm{flesch}} + w_{\mathrm{zipf}} \cdot R_{\mathrm{vocab}} - 0.2$$

The constant offset of −0.2 acts as a **style baseline penalty**: a response must actively achieve a target readability to earn a positive style score, preventing the model from coasting on neutral prose.

#### 3.1 Flesch Reading Ease component

The [Flesch Reading Ease](https://en.wikipedia.org/wiki/Flesch%E2%80%93Kincaid_readability_tests) formula scores text on a 0–100 scale where higher = easier (100 = very easy, 0 = very hard). Both modes use an asymmetric triangular reward that peaks at 1.0 at a target score and decays linearly on either side:

$$R_{\mathrm{flesch}}(e) = \begin{cases} \max\!\left(0,\; 1 + \frac{e - T}{L}\right) & \text{if } e < T \quad \text{(too hard)} \\ \max\!\left(0,\; 1 - \frac{e - T}{R}\right) & \text{if } e \geq T \quad \text{(too easy)} \end{cases}$$

where $e$ is the computed Flesch ease score, $T$ is the target, and $L$, $R$ are the left and right slopes respectively. The asymmetry allows the model to be **tolerant in one direction** (e.g. the erudite model tolerates very hard text) while being **quickly penalised** for drifting the other way.

| Mode | Target $T$ | Left slope $L$ | Right slope $R$ |
|---|---|---|---|
| **Erudite** | 30 | 40 | 20 |
| **Simple** | 80 | 40 | 20 |

For the **erudite** model, the reward reaches zero at Flesch = 30 − 40 = −10 (almost impossible to trigger) on the hard side, but reaches zero at Flesch = 30 + 20 = 50 on the easy side — meaning the model is quickly penalised for drifting into popular-science territory.

For the **simple** model, the reward reaches zero at Flesch = 80 − 40 = 40 on the hard side (some tolerance for academic-ish prose before penalising) but reaches zero at Flesch = 80 + 20 = 100 on the easy side — meaning the model is quickly penalised for drifting into trivially simple territory. This is a tighter right-side constraint than the previous configuration, nudging the model toward the target ease score rather than allowing unlimited simplicity.

```python
def flesch_target_reward(text, target, left_slope, right_slope):
    ease  = textstat.flesch_reading_ease(text)
    delta = ease - target
    if delta < 0:
        return max(0.0, 1.0 + delta / left_slope)
    else:
        return max(0.0, 1.0 - delta / right_slope)
```

#### 3.2 Vocabulary component: Erudition & Simplicity

Each content word (non-function, non-punctuation token) in the response is scored individually using its **Zipf frequency** — a log-scale measure of how common a word is in English. A Zipf score of 6+ means very common ("the", "is"); below 2 means extremely rare.

The model only scores words that are alphabetic, non-exempt POS (excludes conjunctions, determiners, pronouns, particles, punctuation, adpositions), and valid English dictionary entries — misspellings and nonsense words receive a fixed penalty.

**Erudition score** (rewards rare words, penalises common words):

$$\delta_{\mathrm{erudite}}(w) = \begin{cases} -2.0 & \text{if } w \notin \text{dictionary} \\ +1.5 & \text{if } \mathrm{zipf}(w) = 0 \quad \text{(unknown/specialist)} \\ +1.0 & \text{if } \mathrm{zipf}(w) < 2 \quad \text{(very rare)} \\ \frac{5 - \mathrm{zipf}(w)}{3} & \text{if } 2 \leq \mathrm{zipf}(w) < 5 \quad \text{(moderately rare, linear decay)} \\ -0.5 \cdot (\mathrm{zipf}(w) - 5) & \text{if } \mathrm{zipf}(w) \geq 5 \quad \text{(common, increasing penalty)} \end{cases}$$

$$R_{\mathrm{vocab}}^{\mathrm{erudite}}(y) = \frac{1}{|W|} \sum_{w \in W} \delta_{\mathrm{erudite}}(w)$$

**Simplicity score** (rewards common words, penalises rare words):

$$\delta_{\mathrm{simple}}(w) = \begin{cases} -1.5 & \text{if } w \text{ contains a newline} \\ -1.0 & \text{if } w \text{ is an ordinal number (1st, 2nd, …)} \\ -2.0 & \text{if } w \notin \text{dictionary} \\ -1.0 & \text{if } \mathrm{zipf}(w) < 2 \quad \text{(very rare, penalised)} \\ -0.5 \cdot (4 - \mathrm{zipf}(w)) & \text{if } 2 \leq \mathrm{zipf}(w) < 4 \quad \text{(moderately rare, partial penalty)} \\ +0.33 \cdot (\mathrm{zipf}(w) - 4) & \text{if } \mathrm{zipf}(w) \geq 4 \quad \text{(common, linear reward)} \end{cases}$$

Note that in the previous version, newlines and ordinal numbers returned small *positive* values (+0.2 and +0.1 respectively) in `_word_simplicity`, reflecting a mild tolerance for structured formatting. They are now **penalised** at −1.5 and −1.0 to bring the simplicity score in line with the erudition score, which has always penalised these tokens.

$$R_{\mathrm{vocab}}^{\mathrm{simple}}(y) = \frac{1}{|W|} \sum_{w \in W} \delta_{\mathrm{simple}}(w)$$

Both scores average over the full set of scored words $W$, making the signal length-invariant.

### 4. Grammar Score

A LanguageTool grammar check counts the number of grammatical errors in the response. The score is:

$$R_{\mathrm{grammar}}(y) = \max\!\left(0,\; 1 - \frac{|\mathrm{errors}|}{|words|}\right)$$

This component carries a low weight ($w_g = 0.05$) and acts as a **soft guardrail**: it ensures the model is not rewarded for producing ungrammatical but superficially high-scoring text. It does not drive the training signal — it just prevents degeneracy.

### 5. Composite Reward

Putting it all together:

$$R_{\mathrm{total}}(y) = \mathbf{1}_{\mathrm{gate}}(y) \cdot \Big[ 0.30 \cdot \tilde{R}_{\mathrm{fidelity}}(y) + 0.65 \cdot R_{\mathrm{style}}(y) + 0.05 \cdot R_{\mathrm{grammar}}(y) \Big]$$

The **effective contribution of the vocabulary signal to the total reward** is therefore:

$$w_{\mathrm{total}}^{\mathrm{vocab}} = w_s \times w_{\mathrm{zipf}}$$

For the erudite model (default $w_{\mathrm{zipf}} = 0.30$): $0.65 \times 0.30 = 0.195$ (19.5% of total reward)  
For the simple model (default $w_{\mathrm{zipf}} = 0.30$): $0.65 \times 0.30 = 0.195$ (19.5% of total reward)

Both models now share the same vocabulary weight, with Flesch carrying the larger share ($w_{\mathrm{flesch}} = 0.70$) in both. The earlier simple configuration gave vocabulary equal footing (0.50/0.50) on the premise that lexical familiarity gates children's comprehension; the current configuration prioritises sentence-level structure — shorter sentences, fewer syllables — as the primary simplification lever, with vocabulary as a supporting signal.

---

## Erudite vs. Simple: How they differ

| Dimension | Erudite model | Simple model |
|---|---|---|
| Flesch target | 30 (academic journal) | 80 (plain English) |
| Flesch left slope | 40 (tolerates very hard text) | 40 (tolerates somewhat academic text) |
| Flesch right slope | 20 (quickly penalises popular drift) | 20 (quickly penalises overly simple text) |
| Vocabulary signal | `erudition_score` — rewards rare words | `simplicity_score` — rewards common words |
| Flesch weight $w_{\mathrm{flesch}}$ | 0.70 | 0.70 |
| Zipf weight $w_{\mathrm{zipf}}$ | 0.30 | 0.30 |
| Newline / ordinal tokens | penalised (−1.5 / −1.0) | penalised (−1.5 / −1.0) |
| Vocabulary emphasis | Sentence structure > word choice | Sentence structure > word choice |

The two models now share the same internal weight balance (70/30 Flesch/Zipf) and symmetric slope shape — the only differences are the **direction** of the Flesch target (30 vs 80) and the **direction** of the vocabulary signal (`erudition_score` vs `simplicity_score`). The simple model's asymmetric slopes ($L=40, R=20$) mean it tolerates drifting toward academic prose more than it tolerates drifting toward trivially simple text, steering outputs toward the Flesch 80 target rather than allowing the model to collapse into the easiest possible prose.

---

## Code Walkthrough

### Project structure

The entire project lives in a single file. The main logical sections are:

```
grpo_readability.py
│
├── strip_think_tags()          — remove <think>…</think> from Qwen3 outputs
│
├── Dataset (sciq)
│   ├── load_sciq_splits()      — load train / benchmark splits
│   ├── get_train_dataset()     — lazy singleton for training pairs
│   └── get_benchmark_dataset() — lazy singleton for benchmark pairs
│
├── Reward helpers
│   ├── _word_erudition()       — per-word erudition score (Zipf-based)
│   ├── erudition_score()       — mean erudition over scored tokens
│   ├── _word_simplicity()      — per-word simplicity score
│   ├── simplicity_score()      — mean simplicity over scored tokens
│   ├── flesch_target_reward()  — asymmetric triangular Flesch reward
│   ├── grammar_score()         — LanguageTool error rate
│   ├── erudite_style_reward()  — flesch + erudition composite
│   ├── simple_style_reward()   — flesch + simplicity composite
│   ├── _length_hack_ok()       — gate: no truncated mid-sentence
│   ├── _bertscore_fidelity()   — sentence-transformer cosine similarity
│   └── composite_reward()      — full reward with all components
│
├── Training history & plots
│   ├── TrainingHistory         — accumulates per-step scalars
│   └── save_benchmark_comparison_plot() — grouped-bar comparison chart
│
├── Benchmark
│   ├── _greedy_generate()      — deterministic single decode
│   ├── _benchmark_scores()     — all style metrics for one response
│   ├── run_benchmark()         — score all benchmark questions
│   ├── print_benchmark_table() — pretty console table
│   ├── save_benchmark_responses_csv() — per-question side-by-side CSV
│   └── save_benchmark_summary_csv()   — aggregated metrics CSV
│
├── GRPO trainer
│   └── GRPO
│       ├── __init__()          — load model, ref model (CPU), tokeniser, optimiser
│       ├── _generate()         — rollout G responses per prompt
│       ├── compute_rewards()   — decode outputs, call composite_reward
│       └── step()              — advantage norm, PPO loss, KL penalty, update
│
├── train()                     — full training loop, saves model + plots
│
└── __main__                    — baseline → erudite train → simple train → compare
```

### Key classes and functions

#### `GRPO` class

The core trainer. Instantiate with a mode:

```python
grpo = GRPO(model_name="Qwen/Qwen2.5-0.5B-Instruct", mode="erudite")
```

Internally it loads:
- **Trainable model** in `torch.float16` on GPU.
- **Reference model** in `torch.float16` on **CPU**, moved to GPU only during the KL computation in `step()`, then moved back. This saves ~2–4 GB VRAM.
- **8-bit AdamW** (bitsandbytes) if available; falls back to standard AdamW.

The `step()` method implements the GRPO update described above. It runs `self.minibatch = 2` gradient steps per rollout batch before discarding the rollout buffer (a lightweight form of PPO's mini-batch update).

#### `composite_reward()`

The reward function called on every decoded response. Returns a dict with all component scores so they can be logged separately:

```python
{
    "reward":                 float,  # total weighted reward
    "fidelity":               float,  # raw cosine similarity
    "fidelity_for_scoring":   float,  # -1.0 if below threshold, else fidelity
    "style":                  float,  # style sub-score
    "grammar":                float,  # grammar sub-score
    "flesch_ease":            float,  # raw Flesch score (for logging)
    "gate_pass":              bool,   # False if truncated mid-sentence
}
```

#### `TrainingHistory`

Accumulates per-step scalars and exposes `save_training_plots()`, which writes a 3×3 grid of smoothed training curves (loss, KL, reward, fidelity, style, Flesch ease, grammar, clipped fraction, gradient norm) to `img/<mode>_training.png`.

#### `train()`

The top-level training function:

```python
grpo, training_time_s = train(
    mode="erudite",
    steps=200,
    model_name="Qwen/Qwen2.5-0.5B-Instruct",
    output_dir="./erudite_model",
    style_weight_flesch=None,   # None → use mode default
    style_weight_zipf=None,
    plot_every=50,
)
```

After training, the model and tokeniser are saved to `output_dir` in HuggingFace format and can be reloaded with `AutoModelForCausalLM.from_pretrained(output_dir)`.

---

## Dataset: allenai/sciq

[SciQ](https://huggingface.co/datasets/allenai/sciq) is a multiple-choice science QA dataset covering Biology, Chemistry, Physics and Earth Science. Each row contains:
- `question` — an open-ended science question
- `support` — a full explanatory paragraph (the reference answer used for fidelity scoring)
- `correct_answer` and three distractors (not used here)

The dataset has 11,679 training examples and 1,000 test examples. This project uses the `support` field as the gold reference — it provides the richest signal for fidelity scoring since it is a full explanatory paragraph rather than a brief answer.

Rows with fewer than 20 words in the support are filtered out. By default:
- 500 pairs are sampled for training (shuffled, random seed 42)
- 100 pairs are sampled for benchmarking (held-out test split)

---

## Memory Optimisations

Targeting a **12 GB VRAM** budget with a 3B-parameter model (the 0.5B default fits with considerable headroom):

| Technique | Saving | Detail |
|---|---|---|
| FP16 weights | ~50% vs FP32 | Both trainable and ref model loaded with `dtype=torch.float16` |
| 8-bit AdamW | ~75% vs FP32 Adam | Quantised momentum buffers via `bitsandbytes` |
| Ref model CPU offload | ~2–4 GB | Ref model lives on CPU, moved to GPU only for KL computation in `step()` |

Approximate VRAM budget for Qwen2.5-3B-Instruct at `max_seqlen=196`, G=4:

```
Trainable model weights (FP16)    ~6.0 GB
Activations + rollout buffer      ~2.0 GB
8-bit Adam states                 ~1.5 GB
Ref model (CPU, not counted)       0.0 GB
─────────────────────────────────────────
Total                             ~9.5 GB   (fits in 12 GB)
```

---

## Installation

```bash
pip install torch transformers datasets
pip install sentence-transformers
pip install wordfreq spacy textstat
pip install language-tool-python pyenchant
pip install bitsandbytes          # optional: 8-bit Adam, recommended
pip install matplotlib numpy
python -m spacy download en_core_web_sm
```

> **Note on pyenchant:** On macOS/Linux, you may need to install the system `enchant` library first (`brew install enchant` or `apt install libenchant-2-dev`).

---

## Usage

### Quick smoke-test (20 steps, 0.5B model)

```bash
python grpo_readability.py
```

The `__main__` block runs the full experiment at small scale: baseline benchmark → erudite training (20 steps) → simple training (20 steps) → comparison table and CSVs.

### Production run

Edit the constants at the top of `__main__` or call `train()` directly:

```python
# Erudite model
grpo_e, t = train(
    mode="erudite",
    steps=200,
    model_name="Qwen/Qwen2.5-3B-Instruct",   # scale up for better results
    output_dir="./erudite_model",
)

# Simple model (from the same base, not from the erudite model)
grpo_s, t = train(
    mode="simple",
    steps=200,
    model_name="Qwen/Qwen2.5-3B-Instruct",
    output_dir="./simple_model",
)
```

### Ablations

Override any reward weight by passing it to `train()`:

```python
# Ablate the vocabulary component entirely
train(mode="erudite", style_weight_zipf=0.0, style_weight_flesch=1.0)

# Raise vocabulary weight to study its isolated effect
train(mode="simple", style_weight_zipf=0.80, style_weight_flesch=0.20)
```

Recommended step counts:
- **30** — quick smoke-test, confirms the reward signal is working
- **200** — production run, style shift clearly visible in benchmark
- **500** — extended run; diminishing returns expected past this point

### Loading a trained model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("./erudite_model")
tok   = AutoTokenizer.from_pretrained("./erudite_model")
```

---

## Outputs and Benchmarks

After a full run, the following files are written:

| File | Contents |
|---|---|
| `benchmark_responses.csv` | Per-question: question, base/erudite/simple responses, and per-response style metrics (N_BENCHMARK rows) |
| `benchmark_summary.csv` | One row per model snapshot, aggregated metrics + training time |
| `img/<mode>_training.png` | 3×3 grid of smoothed training curves |
| `img/benchmark_comparison.png` | Grouped-bar chart comparing all three model snapshots across six style metrics |
| `./erudite_model/` | Saved HuggingFace model + tokeniser |
| `./simple_model/` | Saved HuggingFace model + tokeniser |

### Benchmark metrics

| Metric | Description |
|---|---|
| `erudition` | Mean per-word erudition score (higher = rarer vocabulary) |
| `fidelity` | Mean cosine similarity to reference (higher = more faithful) |
| `fk_grade` | Flesch-Kincaid grade level (higher = harder) |
| `flesch_ease` | Flesch reading ease (lower = harder) |
| `avg_word_len` | Mean word length in characters |
| `ttr` | Type-token ratio — vocabulary richness (higher = more varied) |
| `training_time_s` | Wall-clock training time in seconds |

A successful run should show the erudite model shifting toward **lower** `flesch_ease`, **higher** `fk_grade`, **higher** `erudition`, and **higher** `avg_word_len` relative to the base model; the simple model should show the opposite pattern.
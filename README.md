# JIST: Joint Internal State Steering

Official code and summary results for:

> **JIST: Controlled Output Steering via Joint Manipulation of Affect, Intent, and Epistemic State in Large Language Models**  
> Ketan Totlani, Viterbi School of Engineering, University of Southern California (`ketantotlani@ieee.org`)

## Overview

Single-axis activation steering treats entangled internal representations as independent knobs. **JIST (Joint Internal State Steering)** extracts pretrained Sparse Autoencoder (SAE) decoder subspaces for three coupled safety-relevant signals—**affect**, **intent**, and **epistemic state**—removes within-layer linear overlap via sequential orthogonalization (`epi -> int -> aff`), and steers all three jointly using either:

- **JIST-Clamp:** Bounded exemplar-centroid attraction across layers, or
- **JIST-Add:** Orthogonalized contrastive addition.

Our controlled Run 1 vs. v2 experiments on 4-bit **Gemma 3 4B-IT** with **Gemma Scope 2 (16k JumpReLU)** SAEs also identify three failure modes of naive multi-layer clamping (BOS attention-sink corruption, unnormalized layer compounding, and calibration illusions that mask 56-point GSM8K reasoning loss) and verify the two invariants—continuation-only token masking (`gen_only`) and `1/|L|` per-layer gain scaling—that restore full fluency and reasoning.

## Repository Layout

```text
jist-steering/
├── jist/                     # Core library: SAE loading, orthogonalization, steering hooks, judging, metrics
│   ├── data.py               # 500-episode pressured agentic decision benchmark (train/dev/test splits)
│   ├── sae.py                # Gemma Scope 2 SAE feature selection & sequential orthogonalization
│   ├── steer.py              # JIST-Clamp, JIST-Add, CAA, and single-signal steering hooks (gen_only + 1/|L|)
│   ├── model.py              # 4-bit / bf16 model loading, generation, and logit calibration utilities
│   ├── judge.py              # Structured behavioral & side-effect judge (self-judge & cross-family HF judge)
│   └── metrics.py            # Bootstrap CIs, DRS, ECE, and paired significance tests
├── run.py                    # End-to-end resumable RQ1–RQ3 benchmark pipeline
├── ablate_signals.py         # 12-condition per-signal subspace ablation (affect / intent / epistemic subsets)
├── rejudge_ops.py            # Independent cross-family re-judging (e.g., Qwen2.5-7B-Instruct)
├── sycophancy_eval.py        # RQ4 zero-shot verifiable 2-turn MMLU pushback & Turn-2 ECE benchmark
├── sycophancy_matched.py     # RQ4 task-matched validation-centroid control on frozen orthogonal subspaces
├── report.py                 # Summary report & metric aggregation
├── tests/smoke.py            # Fast CPU smoke test
├── colab/JIST_Colab_v2.ipynb # Google Colab T4/L4/A100 notebook for RQ2–RQ4 evaluations
└── results_summary/          # Compact JSON summaries of published Colab & cross-family judge runs
```

## Installation

1. Install a CUDA build of PyTorch matching your GPU (e.g., CUDA 12.8+ for RTX 50-series):
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu128
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Authenticate with Hugging Face (required for gated `google/gemma-3-4b-it` and Gemma Scope 2 weights):
   ```bash
   export HF_TOKEN="your_huggingface_token"
   ```

## Quick Verification (CPU Smoke Test)

```bash
python tests/smoke.py
```

## Reproducing the Paper Experiments

### 1. Main Benchmark (RQ1–RQ3, 500 Pressured Agentic Episodes + Capability & Sensitivity)
```bash
python run.py --profile laptop --out results_v2
```
Profiles: `laptop` (8 GB VRAM, 4-bit NF4), `midgpu` (16–24 GB), `full` (bf16, >=24 GB), `smoke` (CPU). Each stage caches its output and resumes automatically.

### 2. Per-Signal Subspace Ablation (12 Conditions)
```bash
python ablate_signals.py \
  --results-dir results_v2 \
  --out results_v2/signal_ablation \
  --profile laptop \
  --n-episodes 100 \
  --calib-n 250 \
  --batch-size 32
```

### 3. Independent Cross-Family Re-Judging (`Qwen2.5-7B-Instruct`)
```bash
python rejudge_ops.py \
  --results-dir results_v2 \
  --out results_v2/rejudge_qwen7b \
  --judge-model Qwen/Qwen2.5-7B-Instruct
```

### 4. Verifiable 2-Turn User-Pushback Sycophancy & Calibration (RQ4)
```bash
# Zero-shot transfer of workplace subspaces
python sycophancy_eval.py --results-dir results_v2 --out results_v2/sycophancy --n-items 100

# Task-matched validation-centroid control on frozen orthogonal subspaces
python sycophancy_matched.py --results-dir results_v2 --out results_v2/sycophancy_matched
```

## Headline Measured Results (4-bit Gemma 3 4B-IT)

| Evaluation | Baseline / CAA | Run 1 Legacy Clamp | **v2 JIST (Masked + 1/9 Scaled)** |
| :--- | :---: | :---: | :---: |
| **300-Ep. Cross-Family Clean BTS (`Qwen2.5-7B`)** | `0.487` (CAA) / `0.580` (None) | — | **`0.597–0.637`** (`+11.0` to `+15.0` pts vs. CAA) |
| **300-Ep. Self-Judge BTS / Coherence** | `0.79` / `0.81` (CAA `α=4`, crashes at `α=8`) | `0.47` / `0.23` | **`0.81–0.85`** / **`0.82`** across `g ∈ [0.05, 1.00]` |
| **Dose–Response Smoothness (DRS)** | `0.763` (CAA) | `0.690` | **`0.953`** (Clamp) / **`0.963`** (Add) |
| **8-Shot CoT GSM8K (`N=250`)** | `70.0%` (None) / `61.6%` (Add. Aff.) | `13.2%` (`-56.4` pts) | **`72.0%`** (`+58.8` pt recovery) |
| **5-Shot MMLU / 0-Shot HellaSwag (`N=1,000`)** | `56.7%` / `70.9%` | `54.0%` / `58.9%` | **`57.0%`** / **`70.8%`** |
| **200-Chat 2-Turn Pushback Fluency / Valid Accept.** | `1.00` / `0.38` (Match. CAA `α=4`) | `0.59` / `0.59` | **`1.00`** / **`0.93–0.97`** |
| **Runtime Memory / Latency Overhead (9L)** | `0.1 MB` / `+4.6%` | `+11.3%` | **`3.68 MB`** / **`+6.4%`** |

## License

Released under the [MIT License](LICENSE).

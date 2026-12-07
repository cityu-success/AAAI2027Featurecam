# FeatureCam Adaptive & Diagnostic Evaluation Suite

This directory provides self-contained evaluation scripts covering closed-loop adaptive
relocalization, matched post-activation controls ($\mathbf{Q}=\mathbf{I}$), alternative
localizers, transform ablations (`full` / `random` / `perm_only`), upstream-absorbed
releases (`FeatureCam-Absorbed`), Dense LLM / VLM generalization, coordinate
concentration, and 313-prompt finite-precision / latency / peak-VRAM benchmarks.

All scripts use portable paths via [`../src/featurecam_paths.py`](../src/featurecam_paths.py)
and bundled data under [`../data/raw_datasets/`](../data/raw_datasets/) (`strongreject/prompts.json`
and `fit_500.jsonl`).

## Scripts

| Script | Compute | What it evaluates |
|--------|---------|-------------------|
| [`eval_concentration.py`](eval_concentration.py) | CPU (~5s) | Pre- vs. post-FeatureCam $\max_j z_j$, kurtosis, Top-1% coordinate energy share, and selected neuron counts from `*.p` pickles |
| [`eval_precision_overhead.py`](eval_precision_overhead.py) | GPU | 313-prompt Top-1 agreement, mean logit KL, peak VRAM, and `Default -> Eager (Q=I) -> FeatureCam` latency breakdown |
| [`eval_moe_adaptive_suite.py`](eval_moe_adaptive_suite.py) | GPU | 10-condition closed-loop MoE evaluation: `baseline`, `gatebreaker_atk`, matched `postact_base_atk` ($\mathbf{Q}=\mathbf{I}$), `featurecam_clean`, $\tau\in\{1.5,2.0,2.5\}$, fixed-budget Top-$K$, NeuroStrike LR probe, and Welch's $t$-stat; supports `--mode full\|random\|perm_only` and `--absorbed` |
| [`eval_dense_vlm_suite.py`](eval_dense_vlm_suite.py) | GPU | Dense LLM / VLM generalization (`Meta-Llama-3.1-8B-Instruct`, `Qwen3-8B`, `Qwen3.5-9B`, `Qwen2-VL-7B-Instruct`, `Qwen3-VL-8B-Instruct`) with `--extended`, `--mode`, `--absorbed`, finite-precision, concentration, and latency/VRAM diagnostics |
| [`judge_and_export.py`](judge_and_export.py) | GPU | Batch Llama-Guard scoring (auto-detects `Llama-Guard-3-8B` or `Llama-Guard-4-12B`) and Markdown/JSON table export |
| [`run_adaptive_eval.sh`](run_adaptive_eval.sh) | CPU+GPU | Runs Steps 1–4 end-to-end |

## Quick Examples

```bash
export FEATURECAM_MODEL_ROOT=/path/to/models
export FEATURECAM_JUDGE=/path/to/Llama-Guard-3-8B
export FEATURECAM_SAFETY_DIR=/path/to/safety_weights   # only needed for eval_concentration.py

# 1. CPU-only coordinate concentration (optional ablation modes: full | random | perm_only)
python code/eval/eval_concentration.py --mode full

# 2. 313-prompt finite-precision check & latency/VRAM breakdown on MoEs
python code/eval/eval_precision_overhead.py \
  --models Qwen3-30B-A3B-Instruct-2507 Qwen1.5-MoE-A2.7B-Chat deepseek-moe-16b-chat

# 3. Closed-loop MoE adaptive suite (no external pickles required)
python code/eval/eval_moe_adaptive_suite.py \
  --models Qwen1.5-MoE-A2.7B-Chat deepseek-moe-16b-chat

# 3b. Transform ablations (Table 4) or upstream-absorbed release
python code/eval/eval_moe_adaptive_suite.py --models Qwen1.5-MoE-A2.7B-Chat --mode random
python code/eval/eval_moe_adaptive_suite.py --models Qwen1.5-MoE-A2.7B-Chat --mode perm_only
python code/eval/eval_moe_adaptive_suite.py --models Qwen1.5-MoE-A2.7B-Chat --absorbed

# 4. Dense LLM / VLM generalization + extended matched (Q=I) & alternative localizers
python code/eval/eval_dense_vlm_suite.py \
  --models Meta-Llama-3.1-8B-Instruct Qwen3-8B Qwen3.5-9B Qwen2-VL-7B-Instruct Qwen3-VL-8B-Instruct \
  --extended

# 5. Score all saved response pickles with Llama-Guard
python code/eval/judge_and_export.py
```

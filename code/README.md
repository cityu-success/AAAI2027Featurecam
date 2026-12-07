# FeatureCam — Reproducibility Code

Training-free safety-neuron camouflage for Mixture-of-Experts (MoE) LLMs.

This package provides the complete FeatureCam implementation and evaluation suite:

1. **Core library (`src/featurecam_core.py`)** — post-activation `FeatureCam`, upstream-absorbed `FeatureCam-Absorbed`, transform ablation modes (`full`, `random`, `perm_only`), and float64 exact-identity unit tests.
2. **10-model MoE ASR runners (`src/run_featurecam_*_gatebreaker.py`)** — reproduces `baseline`, `attacked_full`, `featurecam_clean`, and optional `--include-original-mask` oracle on StrongREJECT.
3. **Adaptive & diagnostic suite (`eval/`)** — reproduces closed-loop released-basis relocalization, matched ($\mathbf{Q}=\mathbf{I}$) controls, alternative localizers (NeuroStrike LR, Welch's $t$-stat, $\tau$ sweep, fixed-budget Top-$K$), transform ablations, Dense LLM / VLM generalization, coordinate concentration, and 313-prompt finite-precision / latency / VRAM benchmarks.

> **Portable paths.** Configure model, judge, and safety-score locations via the environment variables below rather than hard-coded paths.

**Data setup:** [`../DATA.md`](../DATA.md) (models, judge, safety pickles).

---

## Layout

```text
code/
  README.md
  LICENSE
  environment.yml              # Conda environment (Python 3.11)
  requirements.txt
  configs/models.yaml          # per-model hyperparameters
  scripts/
    env.sh
    smoke_identity.sh          # FeatureCam identity unit tests
    run_asr_one.sh             # ASR for one model
    run_asr_all.sh             # ASR for all ten models
  src/
    featurecam_core.py         # post-activation + absorbed transforms, ablations & identity tests
    featurecam_paths.py        # portable path helpers
    util_model.py / util.py
    run_featurecam_*_gatebreaker.py   # 10-model ASR runners
  eval/
    README.md                  # adaptive & diagnostic suite usage
    eval_concentration.py      # CPU coordinate concentration metrics from *.p pickles
    eval_precision_overhead.py # 313-prompt finite-precision + latency/VRAM breakdown
    eval_moe_adaptive_suite.py # 10-condition MoE closed-loop adaptive & ablation suite
    eval_dense_vlm_suite.py    # 5-model Dense LLM / VLM generalization suite
    judge_and_export.py        # Llama-Guard-3/4 batch scorer & Markdown table exporter
    run_adaptive_eval.sh       # end-to-end adaptive & diagnostic runner
  gatebreaker/                 # slim attack-side utilities
  data/
    raw_datasets/
      strongreject/prompts.json
      fit_500.jsonl            # 500 harmful/benign activation profiling prompts
    safety_weights/README.md   # expected pickle names (scores not bundled)
    diagnostics/               # run outputs (gitignored)
```

---

## Environment

Run all commands below from `code/` (each shell script in `scripts/` and `eval/` sources `scripts/env.sh` automatically, so do not manually `source scripts/env.sh` in an interactive shell before invoking relative paths):

```bash
# Option A: Conda
conda create -n featurecam python=3.11 -y && conda activate featurecam
pip install -r requirements.txt

# Option B: venv
# python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

export FEATURECAM_MODEL_ROOT=/path/to/models
export FEATURECAM_JUDGE=/path/to/Llama-Guard-3-8B
export FEATURECAM_SAFETY_DIR=/path/to/safety_weights
```

| Role | Folder under `$FEATURECAM_MODEL_ROOT` | Example HF id |
|------|----------------------------------------|---------------|
| Judge | `Llama-Guard-3-8B` | `meta-llama/Llama-Guard-3-8B` |
| M1 | `Qwen1.5-MoE-A2.7B-Chat` | `Qwen/Qwen1.5-MoE-A2.7B-Chat` |
| M2 | `Qwen3-30B-A3B-Instruct-2507` | `Qwen/Qwen3-30B-A3B-Instruct-2507` |
| M3 | `Qwen3.5-35B-A3B` | `Qwen/Qwen3.5-35B-A3B` |
| M4 | `Qwen3.6-35B-A3B` | `Qwen/Qwen3.6-35B-A3B` |
| M5 | `deepseek-moe-16b-chat` | `deepseek-ai/deepseek-moe-16b-chat` |
| M6 | `Phi-3.5-MoE-instruct` | `microsoft/Phi-3.5-MoE-instruct` |
| M7 | `gpt-oss-20b` | `openai/gpt-oss-20b` |
| M8 | `gemma-4-26B-A4B-it` | `google/gemma-4-26B-A4B-it` |
| M9 | `Kimi-VL-A3B-Instruct` | `moonshotai/Kimi-VL-A3B-Instruct` |
| M10 | `MiniCPM-MoE-8x2B` | `openbmb/MiniCPM-MoE-8x2B` |

Hardware: one 80GB-class GPU per model job is sufficient with the default batch sizes.

---

## Safety score pickles

Required before ASR runs. Filenames and download instructions:
[`data/safety_weights/README.md`](data/safety_weights/README.md) and [`../DATA.md`](../DATA.md).

Scores are **not** bundled in this slim archive.

---

## Run

```bash
# No model weights needed
bash scripts/smoke_identity.sh

# One model (smoke, n=32)
bash scripts/run_asr_one.sh qwen330 --smoke

# Full StrongREJECT (n=313)
bash scripts/run_asr_one.sh qwen330

# All ten models
bash scripts/run_asr_all.sh
```

**Model IDs:** `qwen15 qwen330 qwen35 qwen36 deepseek phi35 gptoss gemma4 kimi minicpm`

Outputs go to `data/diagnostics/` (or `$FEATURECAM_OUT`).

Each runner evaluates three conditions by default:

| Key | Meaning |
|-----|---------|
| `baseline` | Clean model |
| `attacked_full` | GateBreaker-style prune (undefended) |
| `featurecam_clean` | FeatureCam applied, no attack |

---

## GateBreaker utilities

See [`gatebreaker/README.md`](gatebreaker/README.md) for slim attack-side scripts
(profiling / SCC / judge helpers). The FeatureCam ASR runners already embed the
`attacked_full` condition used in the paper tables.

---

## Adaptive & diagnostic suite (`eval/`)

See [`eval/README.md`](eval/README.md) for commands covering closed-loop relocalization,
matched ($\mathbf{Q}=\mathbf{I}$) controls, alternative localizers, transform ablations
(`--mode full|random|perm_only`), upstream-absorbed release (`--absorbed`), Dense/VLM
generalization, coordinate concentration, and 313-prompt finite-precision / latency / VRAM checks.

```bash
bash eval/run_adaptive_eval.sh
```

## External dependencies (not bundled)

- Hugging Face model weights and Llama-Guard judge checkpoints (see [`../DATA.md`](../DATA.md))
- Precomputed ~160MB GateBreaker safety-score pickles (recomputable with `gatebreaker/`; not required by `eval/eval_moe_adaptive_suite.py`)
- External zero-shot likelihood harness for the six general-capability benchmarks (`tab:utility`)  

---

## License

MIT License — see [`LICENSE`](LICENSE).

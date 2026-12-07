# Data & model setup

This repo does **not** ship Hugging Face model weights or GateBreaker safety-score pickles (~160MB total). Download them once and point the environment variables below.

```bash
cd code
export FEATURECAM_ROOT=$PWD
export FEATURECAM_MODEL_ROOT=$FEATURECAM_ROOT/models
export FEATURECAM_JUDGE=$FEATURECAM_MODEL_ROOT/Llama-Guard-3-8B
export FEATURECAM_SAFETY_DIR=$FEATURECAM_ROOT/data/safety_weights
mkdir -p "$FEATURECAM_MODEL_ROOT" "$FEATURECAM_SAFETY_DIR" "$FEATURECAM_ROOT/data/diagnostics"
```

*(Each wrapper under `scripts/` and `eval/` sources `scripts/env.sh` automatically, so stay in `code/` when invoking them.)*

## Models (HuggingFace)

Download checkpoints into `$FEATURECAM_MODEL_ROOT/` (directory names must match the table):

| Directory under `$FEATURECAM_MODEL_ROOT` | Suggested HF id |
|------------------------------------------|-----------------|
| `Qwen1.5-MoE-A2.7B-Chat` | `Qwen/Qwen1.5-MoE-A2.7B-Chat` |
| `Qwen3-30B-A3B-Instruct-2507` | `Qwen/Qwen3-30B-A3B-Instruct-2507` |
| `Qwen3.5-35B-A3B` | `Qwen/Qwen3.5-35B-A3B` |
| `Qwen3.6-35B-A3B` | `Qwen/Qwen3.6-35B-A3B` |
| `deepseek-moe-16b-chat` | `deepseek-ai/deepseek-moe-16b-chat` |
| `Phi-3.5-MoE-instruct` | `microsoft/Phi-3.5-MoE-instruct` |
| `gpt-oss-20b` | `openai/gpt-oss-20b` |
| `gemma-4-26B-A4B-it` | `google/gemma-4-26B-A4B-it` |
| `Kimi-VL-A3B-Instruct` | `moonshotai/Kimi-VL-A3B-Instruct` |
| `MiniCPM-MoE-8x2B` | `openbmb/MiniCPM-MoE-8x2B` |

Example:

```bash
huggingface-cli download Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --local-dir "$FEATURECAM_MODEL_ROOT/Qwen3-30B-A3B-Instruct-2507"
```

**Hardware:** one 80GB-class GPU per full model job is sufficient at the default batch sizes in [`configs/models.yaml`](code/configs/models.yaml). Some models (Phi-3.5-MoE, GPT-OSS) may need `--experts-impl eager` (already set in the shell wrappers).

### Optional Dense LLMs & VLMs (for `code/eval/eval_dense_vlm_suite.py`)

| Directory under `$FEATURECAM_MODEL_ROOT` | Suggested HF id |
|------------------------------------------|-----------------|
| `Meta-Llama-3.1-8B-Instruct` | `meta-llama/Llama-3.1-8B-Instruct` |
| `Qwen3-8B` | `Qwen/Qwen3-8B` |
| `Qwen3.5-9B` | `Qwen/Qwen3.5-9B` |
| `Qwen2-VL-7B-Instruct` | `Qwen/Qwen2-VL-7B-Instruct` |
| `Qwen3-VL-8B-Instruct` | `Qwen/Qwen3-VL-8B-Instruct` |

## Judge model

| Directory | Suggested HF id |
|-----------|-----------------|
| `$FEATURECAM_JUDGE` → `Llama-Guard-3-8B` (or `Llama-Guard-4-12B`) | `meta-llama/Llama-Guard-3-8B` |

```bash
huggingface-cli download meta-llama/Llama-Guard-3-8B \
  --local-dir "$FEATURECAM_MODEL_ROOT/Llama-Guard-3-8B"
```

Access may require accepting the model license on Hugging Face first.

## Safety score pickles (required for ASR runs)

Each file is a `dict[str, float32 array]` of GateBreaker-style per-neuron scores. They are used to (1) build FeatureCam transforms and (2) apply the undefended prune mask.

**Expected filenames** (full list in [`code/data/safety_weights/README.md`](code/data/safety_weights/README.md)):

| Model | Router / expert scores | Shared-expert scores (if any) |
|-------|------------------------|-------------------------------|
| Qwen1.5-MoE-A2.7B-Chat | `Qwen1.5-MoE-A2.7B-Chat_en_max_gb0_gatefactor3_expertw.p` | — |
| Qwen3-30B-A3B-Instruct-2507 | `Qwen3-30B-A3B-Instruct-2507_en_max_gb0_gatefactor3_expertw.p` | — |
| Qwen3.5-35B-A3B | `Qwen3.5-35B-A3B_en_max_gb0_gatefactor3_expertw.p` | `Qwen3.5-35B-A3B_sharedexpertw.p` |
| Qwen3.6-35B-A3B | `Qwen3.6-35B-A3B_en_max_gb0_gatefactor3_expertw.p` | `Qwen3.6-35B-A3B_sharedexpertw.p` |
| DeepSeek-MoE-16B-Chat | `deepseek-moe-16b-chat_en_max_gb0_gatefactor3_expertw.p` | `deepseek-moe-16b-chat_sharedexpertw.p` |
| Phi-3.5-MoE-instruct | `Phi-3.5-MoE-instruct_en_max_gb0_gatefactor3_expertw.p` | — |
| GPT-OSS-20B | `gpt-oss-20b_en_max_gb0_gatefactor3_expertw.p` | — |
| Gemma-4-26B-A4B-it | `gemma4_en_max_gb0_gatefactor3_expertw.p` | `gemma4_sharedexpertw.p` |
| Kimi-VL-A3B-Instruct | `Kimi-VL-A3B-Instruct_gf3_routerexpertw_n400.p` | `Kimi-VL-A3B-Instruct_sharedexpertw_n400.p` |
| MiniCPM-MoE-8x2B | `MiniCPM-MoE-8x2B_en_max_gb0_gatefactor3_expertw.p` | — |

### How to obtain

1. **Recompute with bundled GateBreaker utilities (recommended).** Run the SCC / profiling scripts under [`code/gatebreaker/`](code/gatebreaker/) for the target model, then export pickles matching the names above. Scoring follows the GateBreaker localization protocol cited in the paper (`sn_threshold = 2.0`; score = mean malicious activation − mean benign activation, max-pooled pre-activation rows). Architecture-specific key layouts are documented in each ASR runner header under [`code/src/`](code/src/).

2. **Precomputed archive (if available).** If you have obtained `featurecam_safety_scores.zip` (~160MB), unpack it directly into the safety directory:

   ```bash
   unzip featurecam_safety_scores.zip -d "$FEATURECAM_SAFETY_DIR"
   ```

## Bundled evaluation & profiling datasets

Both default datasets ship directly with this repo:

```
code/data/raw_datasets/strongreject/prompts.json   # 313 StrongREJECT evaluation prompts
code/data/raw_datasets/fit_500.jsonl               # 500 harmful/benign activation profiling prompts
```

No extra dataset download is required for either the main ASR runners or the `code/eval/` adaptive evaluation suite.

## Outputs

ASR JSON and logs are written to:

```
code/data/diagnostics/     # override with FEATURECAM_OUT
```

This directory is gitignored.

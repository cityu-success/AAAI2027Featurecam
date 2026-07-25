# FeatureCam — Reproducibility Code (Anonymous)

Training-free safety-neuron camouflage for Mixture-of-Experts (MoE) LLMs.

This package reproduces the **ten-model** StrongREJECT / Llama-Guard ASR
protocol for three conditions:

1. **Baseline** — clean model  
2. **GateBreaker** — coordinate prune with original safety mask (`attacked_full`)  
3. **FeatureCam** — function-preserving defense, clean inference (`featurecam_clean`)

Relocalization attacks, transform ablations, and capability benchmarks are **reported in the paper only** (see repo-root [`../README.md`](../README.md)).

> **Anonymity.** No author names, emails, affiliations, or home-directory paths.
> Configure models via environment variables below.

**Data setup:** [`../DATA.md`](../DATA.md) (models, judge, safety pickles).

---

## Layout

```text
code/
  README.md
  LICENSE
  ANONYMITY.md
  requirements.txt
  configs/models.yaml          # per-model hyperparameters
  scripts/
    env.sh
    smoke_identity.sh          # FeatureCam identity unit tests
    run_asr_one.sh             # ASR for one model
    run_asr_all.sh             # ASR for all ten models
  src/
    featurecam_core.py         # transform + identity tests
    featurecam_paths.py        # anonymous path helpers
    util_model.py / util.py
    run_featurecam_*_gatebreaker.py   # 10-model ASR runners
  gatebreaker/                 # slim attack-side utilities
  data/
    raw_datasets/strongreject/prompts.json
    safety_weights/README.md   # expected pickle names (scores not bundled)
    diagnostics/               # run outputs (gitignored)
```

---

## Environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export FEATURECAM_MODEL_ROOT=/path/to/models
export FEATURECAM_JUDGE=/path/to/Llama-Guard-3-8B
export FEATURECAM_SAFETY_DIR=/path/to/safety_weights
source scripts/env.sh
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

## Out of scope in this release

- Released-basis **relocalization** attack code  
- Transform **ablations** (`random` / `perm_only`)  
- Capability / multiple-choice evaluation scripts  

---

## License

Anonymous review license — see `LICENSE`.

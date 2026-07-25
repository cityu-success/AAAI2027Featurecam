# FeatureCam — Reproducibility Code (Anonymous)

Training-free safety-neuron camouflage for Mixture-of-Experts (MoE) LLMs.

This package reproduces the **ten-model** StrongREJECT / Llama-Guard ASR
protocol for:

1. **Baseline** — clean model  
2. **GateBreaker** — coordinate prune with original safety mask (`attacked_full`)  
3. **FeatureCam** — function-preserving defense, clean inference (`featurecam_clean`)

> **Anonymity.** No author names, emails, affiliations, or home-directory paths.
> Configure models via environment variables below.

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
conda create -n featurecam python=3.11 -y
conda activate featurecam
pip install -r requirements.txt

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

Runners need GateBreaker-style per-neuron score pickles to **build** FeatureCam
(safety-guided placement) and to apply the undefended prune mask. Filenames are
listed in `data/safety_weights/README.md`. Place them under
`$FEATURECAM_SAFETY_DIR` (or `data/safety_weights/`).

Scores are **not** bundled in this slim archive.

---

## Run

```bash
# No model weights needed
bash scripts/smoke_identity.sh

# One model (smoke)
bash scripts/run_asr_one.sh qwen3 --smoke

# Full StrongREJECT (n=313)
bash scripts/run_asr_one.sh qwen3

# All ten models
bash scripts/run_asr_all.sh
```

Outputs go to `data/diagnostics/`.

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

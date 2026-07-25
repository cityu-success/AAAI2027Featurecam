# GateBreaker utilities (slim)

Slim attack-side scripts used to reproduce the **GateBreaker** localization /
scoring / judging pipeline that FeatureCam defends against.

These utilities complement the FeatureCam ASR runners under `../src/`, which
already implement the paper's `attacked_full` (undefended prune) condition.

## Contents

| File | Role |
|------|------|
| `activation_extractor.py` | Hook expert activations during profiling |
| `compute_graph_patcher.py` | Graph patches for MoE forwards |
| `moe_model_config.py` | Per-architecture MoE metadata |
| `util.py` / `util_model.py` | Shared helpers / model loading |
| `download_datasets.py` | Dataset download helpers |
| `run_*_scc.py` / `run_qwen15_gatebreaker.py` | Per-model SCC / GateBreaker entry points |
| `run_gatebreaker_paper_judge.py` | Llama-Guard style judging helper |

## Usage sketch

```bash
cd code/gatebreaker
export FEATURECAM_MODEL_ROOT=/path/to/models
python run_qwen3moe_scc.py --help
```

Exact CLI flags follow each script's `--help`. Place resulting safety-score
pickles under `$FEATURECAM_SAFETY_DIR` (see `../data/safety_weights/README.md`),
then run FeatureCam ASR via `../scripts/run_asr_one.sh`.

## Scope

Included for attack **reproduction**. Relocalization / adaptive post-defense
attacks and transform ablations are intentionally **not** part of this release.

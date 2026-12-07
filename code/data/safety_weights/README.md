# Safety score pickles (not bundled)

These files are **not** Hugging Face model weights. Each pickle is a
`dict[str, float32 array]` of GateBreaker-style per-neuron safety scores
used by the ASR runners.

Place them here (or set `FEATURECAM_SAFETY_DIR` to another directory) before
running `scripts/run_asr_*.sh`.

Full download / recompute instructions: [`DATA.md`](../../../DATA.md).

## Expected filenames

| Model | Router / expert scores | Shared-expert scores (if any) |
|---|---|---|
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

## How to obtain

1. **Recompute (recommended).** Use the GateBreaker utilities in [`../../gatebreaker/`](../../gatebreaker/) (`run_*_scc.py`, etc.) following the scoring definition in the paper (`sn_threshold = 2.0`). Architecture-specific tensor key layouts are documented in the corresponding ASR runner under [`../../src/`](../../src/).

2. **Precomputed archive (if available).** If you have obtained `featurecam_safety_scores.zip` (~160MB), unpack it into this directory (see [`DATA.md`](../../../DATA.md)).

## Environment override

```bash
export FEATURECAM_SAFETY_DIR=/path/to/safety_weights
```

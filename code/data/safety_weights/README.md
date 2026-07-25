# Safety score pickles (not bundled)

These files are **not** Hugging Face model weights. Each pickle is a
`dict[str, float32 array]` of GateBreaker-style per-neuron safety scores
used by the ASR / capability runners.

Place them here (or set `FEATURECAM_SAFETY_DIR` to another directory) before
running `scripts/run_asr_*.sh`.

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

1. **Author-provided artifact (anonymous review).** Reviewers receive a separate
   download link / supplementary archive named
   `featurecam_safety_scores.zip` (~160MB) with exactly these filenames.
   Unpack into this directory:

   ```bash
   unzip featurecam_safety_scores.zip -d data/safety_weights/
   ```

2. **Recompute.** Score = mean malicious activation − mean benign activation
   (max-pooled pre-activation rows), following the GateBreaker localization
   protocol cited in the paper (`sn_threshold = 2.0`). Export helpers for
   MiniCPM / Gemma-4 / Qwen3.5 live under `src/export_*_safety_weights.py`
   when included; other models use the same scoring definition with the
   architecture-specific key layout documented in each ASR runner header.

## Environment override

```bash
export FEATURECAM_SAFETY_DIR=/path/to/safety_weights
```

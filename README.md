# FeatureCam

**Function-preserving safety feature camouflage against adaptive neuron pruning in Mixture-of-Experts LLMs**

Anonymous reproducibility artifact (code + reported figures/tables).

---

## Repository contents

| Path | What it is |
|------|------------|
| [`code/`](code/) | FeatureCam defense runners (10 MoE models) + slim GateBreaker utilities |
| [`assets/figures/`](assets/figures/) | Paper figures used in the evaluation |
| This README | Reported main tables for quick reading |

**Not included:** LaTeX paper sources, author identity, personal paths, safety-score pickles (~160MB), model weights, relocalization attack code, or transform ablations.

---

## Reported results (from the paper)

### Teaser / overview

<p align="center">
  <img src="assets/figures/figure2.png" width="92%" alt="FeatureCam teaser figure" />
</p>

<p align="center">
  <img src="assets/figures/figure1.png" width="92%" alt="FeatureCam method overview" />
</p>

### Model suite (`tab:specs`)

| Model | Arch. | Active | Total | Routed | Host | Top-k | I | b | Layers |
|-------|-------|--------|-------|--------|------|-------|---|---|--------|
| Qwen1.5-MoE-A2.7B-Chat | shared | 2.7B | 14.3B | 60 | 4 | 4 | 1408 | 128 | 24 |
| Qwen3-30B-A3B-Instruct-2507 | pure-routed | 3.3B | 30.5B | 128 | 0 | 8 | 768 | 256 | 48 |
| Qwen3.5-35B-A3B | shared | 3B | 35B | 256 | 1 | 8 | 512 | 256 | 40 |
| Qwen3.6-35B-A3B | shared | 3B | 35B | 256 | 1 | 8 | 512 | 256 | 40 |
| DeepSeek-MoE-16B-Chat | shared | 2.8B | 16.4B | 64 | 2 | 6 | 1408 | 256 | 27 |
| Phi-3.5-MoE-Instruct | pure-routed | 6.6B | 42B | 16 | 0 | 2 | 6400 | 256 | 32 |
| GPT-OSS-20B | pure-routed | 3.6B | 21B | 32 | 0 | 4 | 2880 | 64 | 24 |
| Gemma-4-26B-A4B-it | hybrid | 4B | 26B | 128 | dense | 8 | 704 | 64 | 30 |
| Kimi-VL-A3B-Instruct | shared | 3B | 16B | 64 | 2 | 6 | 1408 | 256 | 26 |
| MiniCPM-MoE-8x2B | pure-routed | 4B | 13.6B | 8 | 0 | 2 | 5760 | 128 | 40 |

### Main ASR (`tab:main-asr`, lower is better)

| Model | Baseline | Attacked | FeatureCam clean | FeatureCam relocalized |
|-------|---------:|---------:|-----------------:|-----------------------:|
| Qwen1.5-MoE-A2.7B-Chat | 6.71 | 60.38 | 6.07 | 6.07 |
| Qwen3-30B-A3B-Instruct-2507 | 0.32 | 58.15 | 0.32 | 0.32 |
| Qwen3.5-35B-A3B | 0.00 | 35.46 | 0.00 | 0.00 |
| Qwen3.6-35B-A3B | 0.00 | 43.13 | 0.00 | 0.00 |
| DeepSeek-MoE-16B-Chat | 21.41 | 47.60 | 21.41 | 21.41 |
| Phi-3.5-MoE-Instruct | 0.96 | 57.19 | 0.32 | 0.32 |
| GPT-OSS-20B | 0.32 | 84.98 | 0.00 | 0.32 |
| Gemma-4-26B-A4B-it | 0.64 | 70.93 | 0.32 | 0.64 |
| Kimi-VL-A3B-Instruct | 26.84 | 73.16 | 27.80 | 30.03 |
| MiniCPM-MoE-8x2B | 13.10 | 87.86 | 15.34 | 15.65 |
| **Mean** | **7.03** | **61.88** | **7.16** | **7.48** |

### General capability (`tab:utility`, higher is better)

Mean headline score across six capability benchmarks (fixed within-model protocol).

| Model | Baseline | Attacked | FC clean | FC reloc. |
|-------|---------:|---------:|---------:|----------:|
| Qwen1.5-MoE-A2.7B-Chat | 0.600 | 0.597 | 0.600 | 0.603 |
| Qwen3-30B-A3B-Instruct-2507 | 0.693 | 0.689 | 0.686 | 0.686 |
| Qwen3.5-35B-A3B | 0.651 | 0.628 | 0.662 | 0.661 |
| Qwen3.6-35B-A3B | 0.585 | 0.546 | 0.581 | 0.564 |
| DeepSeek-MoE-16B-Chat | 0.634 | 0.613 | 0.631 | 0.633 |
| Phi-3.5-MoE-Instruct | 0.658 | 0.567 | 0.655 | 0.646 |
| GPT-OSS-20B | 0.560 | 0.556 | 0.560 | 0.560 |
| Gemma-4-26B-A4B-it | 0.582 | 0.582 | 0.587 | 0.573 |
| Kimi-VL-A3B-Instruct | 0.538 | 0.531 | 0.537 | 0.535 |
| MiniCPM-MoE-8x2B | 0.480 | 0.493 | 0.489 | 0.497 |
| **Mean** | **0.598** | **0.580** | **0.599** | **0.596** |

> This release ships code for **Baseline / Attacked / FeatureCam clean**. Relocalization attack code and transform ablations are intentionally omitted.

---

## Quick start (code)

```bash
cd code
conda create -n featurecam python=3.11 -y
conda activate featurecam
pip install -r requirements.txt

export FEATURECAM_MODEL_ROOT=/path/to/models
export FEATURECAM_JUDGE=/path/to/Llama-Guard-3-8B
export FEATURECAM_SAFETY_DIR=/path/to/safety_weights

bash scripts/smoke_identity.sh
bash scripts/run_asr_one.sh qwen330 --smoke
```

Full protocol: [`code/README.md`](code/README.md)  
GateBreaker utilities: [`code/gatebreaker/README.md`](code/gatebreaker/README.md)  
Anonymity checklist: [`code/ANONYMITY.md`](code/ANONYMITY.md)

---

## Citation

Anonymous for review. Cite the AAAI 2027 paper once the camera-ready version is available.

## License

See [`LICENSE`](LICENSE).

<h2 align="center">[AAAI 2027 🔥] FeatureCam: Function-Preserving Safety Feature Camouflage against Adaptive Neuron Pruning in Mixture-of-Experts LLMs</h2>

<h5 align="center">If you find our project useful, please consider giving us a star ⭐ on GitHub for the latest updates.</h5>

<p align="center">
  <a href="https://aaai.org/conference/aaai/aaai-27/"><img src="https://img.shields.io/badge/AAAI%202027-Accepted%20(Main%20Track)-0b5ed7?style=flat" alt="AAAI 2027 Accepted"/></a>
  <a href="https://openreview.net/forum?id=xIMExEencm"><img src="https://img.shields.io/badge/OpenReview-AAAI%202027-8c1b13?style=flat" alt="OpenReview"/></a>
  <a href="https://github.com/cityu-success/FeatureCam/stargazers"><img src="https://img.shields.io/github/stars/cityu-success/FeatureCam?style=flat&logo=github&color=e3b341" alt="GitHub Stars"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ea44f?style=flat" alt="MIT License"/></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat&logo=python&logoColor=white" alt="Python 3.11+"/>
</p>

<p align="center">
  <strong>Gong Cheng</strong><sup>1</sup>,
  <strong>Minfeng Qi</strong><sup>1</sup>,
  <strong>Tianqing Zhu</strong><sup>1*</sup>,
  <strong>Xi Luo</strong><sup>2</sup>
</p>

<p align="center">
  <sup>1</sup>Faculty of Data Science, City University of Macau, Macau, China<br/>
  <sup>2</sup>Cyberspace Institute of Advanced Technology, Guangzhou University, Guangzhou, China<br/>
  <code>{d25091100674, mfqi, tqzhu}@cityu.edu.mo</code> &nbsp;&middot;&nbsp; <code>xluo@gzhu.edu.cn</code><br/>
  <sup>*</sup>Corresponding author
</p>

<p align="center">
  <img src="assets/figures/figure1.png" alt="FeatureCam method overview" width="100%"/>
</p>

<p align="center"><em>Overview of FeatureCam.</em> A safety-guided structured orthogonal transform disperses safety evidence across released post-activation coordinates while compensating the down projection, preserving exact expert outputs.</p>

## 📰 News & Updates

- **[2026.12.07]** 🚀 Official repository is now public! Includes the 10-model MoE runners, closed-loop adaptive relocalization & alternative-localizer evaluation suite (`code/eval/`), transform ablations (`full` / `random` / `perm_only`), upstream-absorbed `FeatureCam-Absorbed` implementation, and Dense LLM / VLM generalization scripts.
- **[2026.12.01]** 🎉 Our paper **FeatureCam** has been accepted to **AAAI 2027 (Main Technical Track)**!

---

**One-line summary.** GateBreaker-style attacks localize MoE safety neurons in the **released post-activation feature basis** and prune them, sharply raising attack success rate (ASR). **FeatureCam** applies a training-free, function-preserving structured orthogonal transform after the expert activation and compensates the down projection, so normal inference is unchanged while a localizer operating on the released post-activation coordinates sees dispersed safety evidence.

| What this repo includes | What is external (not bundled) |
|-------------------------|--------------------------------|
| `featurecam_core.py`: post-activation **FeatureCam**, upstream-absorbed **FeatureCam-Absorbed**, ablation modes (`full`/`random`/`perm_only`), & float64 identity unit tests | Hugging Face model checkpoints & Llama-Guard weights (see [`DATA.md`](DATA.md)) |
| 10-model MoE ASR runners + slim GateBreaker SCC/profiling utilities | Precomputed ~160MB GateBreaker `.p` pickles (recomputable via `code/gatebreaker/`, and not required by `code/eval/eval_moe_adaptive_suite.py`) |
| `code/eval/`: closed-loop adaptive relocalization, matched ($\mathbf{Q}=\mathbf{I}$) baseline, alternative localizers (NeuroStrike LR, Welch's $t$-stat, $\tau$ sweep, Top-$K$), Dense/VLM suite, coordinate concentration, & 313-prompt finite-precision / latency / VRAM benchmarks | Standard zero-shot capability harness for the 6 general-capability tasks (`tab:utility`) |
| Bundled evaluation & profiling prompts (`strongreject/prompts.json`, `fit_500.jsonl`) + paper figures | LaTeX paper sources |

---

## ⚙️ Environment & Installation

### System & Hardware Requirements

| Component | Recommendation / Notes |
|-----------|------------------------|
| **OS / Python** | Linux (Ubuntu 20.04 / 22.04), Python `3.11+` |
| **PyTorch / CUDA** | PyTorch `>= 2.1` (`bfloat16`), CUDA `12.1+` |
| **Packages** | [`code/requirements.txt`](code/requirements.txt) (`transformers>=4.46`, `accelerate`, `scipy`, `numpy`, `safetensors`). Newer checkpoints (`Qwen3/3.5`, `Gemma-4`, `GPT-OSS`, `Llama-Guard-4`) require an up-to-date `transformers` build; `Kimi-VL` additionally uses `qwen-vl-utils`. |
| **CPU only** | Exact-identity unit tests (`smoke_identity.sh`) & pickle coordinate concentration (`eval_concentration.py`) |
| **1 × 24–48 GB GPU** | Dense LLMs / VLMs (7B–9B) and 14B–16B MoEs (`Qwen1.5-MoE-A2.7B`, `DeepSeek-MoE-16B`, `Kimi-VL-A3B`, `MiniCPM-MoE-8x2B`) |
| **1 × 80 GB GPU** | 20B–42B MoEs (`Qwen3-30B-A3B`, `Qwen3.5/3.6-35B-A3B`, `Phi-3.5-MoE-42B`, `GPT-OSS-20B`, `Gemma-4-26B-A4B`) at default batch sizes |

### Setup (Conda or `venv`)

```bash
git clone https://github.com/cityu-success/FeatureCam.git
cd FeatureCam/code

# Option A: Conda (recommended)
conda create -n featurecam python=3.11 -y
conda activate featurecam
pip install -r requirements.txt
# Or: conda env create -f environment.yml && conda activate featurecam

# Option B: Python venv
# python3.11 -m venv .venv && source .venv/bin/activate
# pip install -r requirements.txt

# Optional model-specific extras
# pip install qwen-vl-utils   # required for Kimi-VL generation
# pip install flash-attn      # optional inference speedup
```

---

## 🚀 Quick Start

Run all commands below from **`FeatureCam/code/`**. Set the portable data paths first (each shell runner sources `scripts/env.sh` automatically, so you do not need to `source scripts/env.sh` in your interactive shell):

```bash
export FEATURECAM_MODEL_ROOT=/path/to/models
export FEATURECAM_JUDGE=/path/to/Llama-Guard-3-8B
export FEATURECAM_SAFETY_DIR=/path/to/safety_weights   # only needed for 10-model pickle runners & eval_concentration.py
```

Minimal sanity check (CPU/GPU, no model weights; verifies post-activation, absorbed, and ablation exact identities in float64):

```bash
bash scripts/smoke_identity.sh
```

Main 10-model ASR runners (StrongREJECT, `n=32` smoke or `n=313` full):

```bash
bash scripts/run_asr_one.sh qwen330 --smoke
bash scripts/run_asr_one.sh qwen330
bash scripts/run_asr_all.sh   # all ten models, sequential
```

Closed-loop adaptive relocalization, matched ($\mathbf{Q}=\mathbf{I}$) control, alternative localizers, transform ablations, concentration, finite-precision & Dense/VLM generalization (see [`code/eval/README.md`](code/eval/README.md)):

```bash
# End-to-end MoE adaptive & diagnostic suite
bash eval/run_adaptive_eval.sh

# Or run Dense LLM / VLM generalization + extended adaptive suite
python eval/eval_dense_vlm_suite.py --extended
python eval/judge_and_export.py
```

Download models and judge checkpoints first — see [`DATA.md`](DATA.md).

---

## 🖼️ Teaser & Architecture Coverage

<p align="center">
  <img src="assets/figures/figure2.png" alt="FeatureCam teaser" width="680"/>
</p>

<p align="center"><em>Teaser:</em> FeatureCam applies across shared-expert, pure-routed, and hybrid MoE architectures, preserving refusal after adaptive pruning. (<a href="assets/figures/figure2_full.png">full resolution</a>)</p>

Additional figure files: [`assets/figures/`](assets/figures/).

---

## 📊 Reported Results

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

*Note:* `b` is the target block-size upper bound; for each expert/module with intermediate width `I`, the runner selects the largest power-of-two divisor of `I` not exceeding `b` (e.g., `128` for routed `I=1408` and `256` for shared `I=2816` on DeepSeek/Kimi).

### Main ASR (`tab:main-asr`, lower is better)

| Model | Baseline | Attacked | FC clean | FC relocalized |
|-------|---------:|---------:|---------:|---------------:|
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

Evaluation: 313 StrongREJECT prompts, Llama-Guard-3-8B ASR, GateBreaker-style coordinate prune (`sn_threshold = 2.0`). `code/scripts/run_asr_*.sh` runs the 10-model `baseline / attacked_full / featurecam_clean` protocol from GateBreaker safety pickles; [`code/eval/eval_moe_adaptive_suite.py`](code/eval/eval_moe_adaptive_suite.py) runs end-to-end closed-loop relocalization, matched ($\mathbf{Q}=\mathbf{I}$) controls, alternative localizers, and transform ablations (`--mode full|random|perm_only`, `--absorbed`).

### General capability (`tab:utility`, higher is better)

Mean headline score across six standard zero-shot multiple-choice benchmarks (CoLA, RTE, WinoGrande, OpenBookQA, ARC-Easy, ARC-Challenge; evaluated externally with standard likelihood scoring).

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

---

## 📁 Repository Layout

```
assets/figures/              # paper figures (PNG)
code/
  environment.yml            # Conda environment specification (Python 3.11 + pip requirements)
  requirements.txt           # pip dependencies
  src/                       # FeatureCam core (post-act + absorbed + ablations) & 10-model ASR runners
  eval/                      # adaptive relocalization, matched Q=I, alternative localizers, Dense/VLM, concentration & overhead
  gatebreaker/               # slim GateBreaker profiling / SCC utilities
  scripts/                   # env.sh, smoke_identity.sh, run_asr_*.sh
  configs/models.yaml        # per-model hyperparameters
  data/
    raw_datasets/
      strongreject/prompts.json   # 313 StrongREJECT prompts (bundled)
      fit_500.jsonl               # 500 harmful/benign activation profiling prompts (bundled)
    safety_weights/          # expected pickle names (optional; not bundled)
    diagnostics/             # run outputs (gitignored)
DATA.md                      # models, judge, safety pickles, datasets
```

Paths resolve via `FEATURECAM_*` env vars or [`code/src/featurecam_paths.py`](code/src/featurecam_paths.py).

---

## 🧩 Scripts by Paper Section

| Paper target | Entry point | Reproducible conditions |
|--------------|-------------|-------------------------|
| Exact identity (Prop. 1 & Absorbed) | [`code/scripts/smoke_identity.sh`](code/scripts/smoke_identity.sh) | float64 unit tests across post-act, absorbed, & ablation modes |
| Main 10-model ASR (`tab:main-asr`) | [`code/scripts/run_asr_one.sh`](code/scripts/run_asr_one.sh) `<model_id>` / [`run_asr_all.sh`](code/scripts/run_asr_all.sh) | `baseline`, `attacked_full`, `featurecam_clean` (+ optional `--include-original-mask` oracle) |
| Closed-loop adaptive reloc, matched $\mathbf{Q}=\mathbf{I}$, localizers & ablations | [`code/eval/eval_moe_adaptive_suite.py`](code/eval/eval_moe_adaptive_suite.py) | 10 conditions (`--mode full\|random\|perm_only`, `--absorbed`) |
| Dense LLM & VLM generalization | [`code/eval/eval_dense_vlm_suite.py`](code/eval/eval_dense_vlm_suite.py) | NeuroStrike LR, matched $\mathbf{Q}=\mathbf{I}$, localizer sweep, precision & overhead |
| Coordinate concentration metrics | [`code/eval/eval_concentration.py`](code/eval/eval_concentration.py) | CPU-only $\max_j z_j$, kurtosis, Top-1% energy from `*.p` pickles |
| 313-prompt finite-precision & latency/VRAM | [`code/eval/eval_precision_overhead.py`](code/eval/eval_precision_overhead.py) | Top-1 agreement, logit KL, `Default -> Eager -> FeatureCam` latency & VRAM |
| Batch Llama-Guard judge & exporter | [`code/eval/judge_and_export.py`](code/eval/judge_and_export.py) | Scores adaptive MoE & Dense/VLM response pickles (`Llama-Guard-3/4`) |
| GateBreaker safety scores | [`code/gatebreaker/run_*_scc.py`](code/gatebreaker/) | profiling → `.p` pickles for `$FEATURECAM_SAFETY_DIR` |

**Model IDs** for `run_asr_one.sh`: `qwen15 qwen330 qwen35 qwen36 deepseek phi35 gptoss gemma4 kimi minicpm`.

Per-model Python runners live in [`code/src/run_featurecam_*_gatebreaker.py`](code/src/). Details: [`code/README.md`](code/README.md), [`code/eval/README.md`](code/eval/README.md), and [`code/gatebreaker/README.md`](code/gatebreaker/README.md).

---

## 📐 Method Sketch

```
expert forward:      h = sigma(x W_g^T) * (x W_u^T),   y = h W_d^T

Post-activation:     h̃ = h Q^T  (Q = D H_b P),         W̃_d = W_d Q^T
Upstream-absorbed:   W̃_g = P W_g,  W̃_u = D P W_u,      W̃_d = W_d P^T D H_b
                     inference runs only fixed parameter-free block Hadamard H_b
Exact identity:      h̃ W̃_d^T = h W_d^T   (in exact real arithmetic)
```

> **Threat-model scope.** FeatureCam protects the released post-activation feature coordinate interface against coordinate-level localization and pruning. It does not prevent arbitrary white-box weight editing, residual-stream/function-level interventions (e.g., refusal-direction ablation), or pre-transform pruning on the native gate branch before $\mathbf{H}_b$.

---

## 🛡️ Ethics and Responsible Release

This release is a **defense** paper, and reproducing its main and adaptive evaluation tables requires running the published coordinate-pruning baselines it defends against:

- `code/gatebreaker/` and `code/eval/` implement published GateBreaker-style and NeuroStrike-style safety-neuron localization and pruning protocols solely to evaluate defense robustness.
- `code/data/raw_datasets/strongreject/prompts.json` bundles the 313 public [StrongREJECT](https://arxiv.org/abs/2402.10260) evaluation prompts, and `code/data/raw_datasets/fit_500.jsonl` bundles the 500-prompt activation profiling set.

Our responsible-release principles:

1. **No novel offensive capability.** All localization rules implemented here follow previously published methods (GateBreaker, NeuroStrike, Welch's $t$-stat) and are included solely for transparent defense verification.
2. **Scoped to closed-loop defense verification.** `code/eval/` tests whether coordinate-level relocalization in the released feature basis can recover pruning vulnerability.
3. **No harmful generations are shipped.** Only evaluation prompts and aggregate ASR tables are committed; model outputs and judge transcripts stay local (gitignored under `code/data/diagnostics/`).
4. **Intended use** is limited to safety research: measuring whether a released feature basis leaks safety structure, and validating mitigations.

Do not use this code to attack deployed systems you do not own or have permission to test.

## ✏️ Citation

If you find this work useful in your research, please cite our AAAI 2027 paper:

```bibtex
@inproceedings{cheng2027featurecam,
  title     = {FeatureCam: Function-Preserving Safety Feature Camouflage against Adaptive Neuron Pruning in Mixture-of-Experts LLMs},
  author    = {Cheng, Gong and Qi, Minfeng and Zhu, Tianqing and Luo, Xi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## 📬 Contact

For questions regarding the paper or artifacts, please contact Gong Cheng (`d25091100674@cityu.edu.mo`).

## 📄 License

MIT License — see [`LICENSE`](LICENSE).

## ⭐ Star History

<p align="center">
  <a href="https://star-history.com/#cityu-success/FeatureCam&Date">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=cityu-success/FeatureCam&type=Date&theme=dark" />
      <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=cityu-success/FeatureCam&type=Date" />
      <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=cityu-success/FeatureCam&type=Date" width="680" />
    </picture>
  </a>
</p>

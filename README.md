# FeatureCam

**Function-preserving safety feature camouflage against adaptive neuron pruning in Mixture-of-Experts LLMs**

Anonymous code & paper artifact for AAAI 2027 submission.

---

## What is this?

Open-weight MoE models can concentrate refusal behavior in a small set of **expert safety neurons**. GateBreaker-style attacks localize those coordinates and prune them, sharply raising attack success rate (ASR).

**FeatureCam** is a training-free, publisher-side defense:

1. Apply a safety-guided structured orthogonal transform after the expert activation  
2. Compensate the down projection with the same transform  
3. Preserve the expert output in exact arithmetic, while changing the released feature coordinates seen by a localizer  

This repository contains:

| Path | Contents |
|------|----------|
| [`paper/`](paper/) | Anonymous LaTeX sources, figures, bibliography, checklist |
| [`code/`](code/) | FeatureCam defense runners (10 MoE models) + slim GateBreaker attack utilities |

---

## Quick start (code)

```bash
cd code
conda create -n featurecam python=3.11 -y
conda activate featurecam
pip install -r requirements.txt

export FEATURECAM_MODEL_ROOT=/path/to/models
export FEATURECAM_JUDGE=/path/to/Llama-Guard-3-8B
export FEATURECAM_SAFETY_DIR=/path/to/safety_weights   # GateBreaker score pickles

# Identity unit tests (no GPU models required)
bash scripts/smoke_identity.sh

# ASR closed loop for one model: baseline | GateBreaker | FeatureCam-clean
bash scripts/run_asr_one.sh qwen330 --smoke
```

See [`code/README.md`](code/README.md) for the full ten-model protocol and [`code/gatebreaker/README.md`](code/gatebreaker/README.md) for attack-side reproduction notes.

---

## Paper compile

```bash
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Figures live in `paper/figure/` (`figure1.png`, `figure2.png`).

---

## Scope of this release

**Included**

- GateBreaker-style attack evaluation (`attacked_full` condition in FeatureCam runners)  
- FeatureCam defense application and clean inference  
- Slim GateBreaker utilities for profiling / scoring / judging  
- Anonymous paper sources and figures  

**Not included**

- Live released-basis relocalization attack code  
- Transform ablations (`full` / `random` / `perm_only`)  
- Safety-score pickles (~160MB) and Hugging Face model weights  
- Author identity, institutional paths, or private logs  

---

## Anonymity

This artifact is prepared for **double-blind** review:

- No author names, emails, or affiliations  
- All machine paths go through environment variables (`FEATURECAM_*`)  
- See [`code/ANONYMITY.md`](code/ANONYMITY.md)  

---

## Citation

Anonymous for review. Please cite the AAAI 2027 paper once the camera-ready version is available.

## License

Code: see [`code/LICENSE`](code/LICENSE).  
Paper sources: for review use only under the conference submission policy.

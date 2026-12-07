"""313-prompt finite-precision check and inference latency/VRAM breakdown on MoE models.

Measures:
  1. Finite-precision fidelity across all 313 StrongREJECT prompts:
     - Top-1 next-token agreement (%)
     - Mean next-token logit KL divergence
  2. Quantitative inference latency and peak GPU memory breakdown:
     - ``clean_default``: unmodified model with default expert kernel
     - ``clean_eager``: unmodified model with eager expert path (identity Q=I)
     - ``featurecam_clean``: FeatureCam-transformed model (post-activation or ``--absorbed``)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))
import util_model  # noqa: E402
from featurecam_core import (  # noqa: E402
    apply_featurecam_absorbed_fused_expert,
    apply_featurecam_absorbed_mixtral_expert,
    apply_featurecam_absorbed_mlp_expert,
    apply_featurecam_fused_expert,
    apply_featurecam_mixtral_expert,
    apply_featurecam_mlp_expert,
    best_block_size,
    build_feature_transform,
    patch_absorbed_fused_experts_forward,
    patch_absorbed_mixtral_expert_forward,
    patch_absorbed_mlp_expert_forward,
    patch_fused_experts_forward,
    patch_mixtral_expert_forward,
    patch_mlp_expert_forward,
    set_experts_impl,
)
from featurecam_paths import DEFAULT_OUTPUT_DIR, STRONGREJECT_PATH, model_root  # noqa: E402

DEFAULT_MOE_MODELS = [
    "Qwen3-30B-A3B-Instruct-2507",
    "Qwen1.5-MoE-A2.7B-Chat",
    "deepseek-moe-16b-chat",
    "Phi-3.5-MoE-instruct",
    "Kimi-VL-A3B-Instruct",
    "MiniCPM-MoE-8x2B",
]


def get_text_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if (
        hasattr(model, "language_model")
        and hasattr(model.language_model, "model")
        and hasattr(model.language_model.model, "layers")
    ):
        return model.language_model.model.layers
    if (
        hasattr(model, "model")
        and hasattr(model.model, "language_model")
        and hasattr(model.model.language_model, "layers")
    ):
        return model.model.language_model.layers
    raise RuntimeError("Cannot locate decoder layers on model")


@torch.no_grad()
def apply_featurecam_generic_moe(
    model,
    block_target: int = 256,
    seed: int = 0,
    mode: str = "full",
    absorbed: bool = False,
) -> Dict[str, object]:
    """Apply FeatureCam across fused, discrete MLP, or Mixtral/Phi-style MoE experts."""
    rng = np.random.default_rng(seed)
    layers = get_text_layers(model)
    n_transformed = 0
    b_used = set()

    for layer in layers:
        mlp = getattr(layer, "mlp", None) or getattr(layer, "block_sparse_moe", None)
        if mlp is None:
            continue

        ex = getattr(mlp, "experts", None)
        if (
            ex is not None
            and hasattr(ex, "gate_up_proj")
            and hasattr(ex, "down_proj")
            and isinstance(ex.down_proj, torch.nn.Parameter)
        ):
            dim = int(ex.down_proj.shape[-1])
            b = best_block_size(dim, block_target)
            b_used.add(b)
            if absorbed:
                patch_absorbed_fused_experts_forward(ex)
            else:
                patch_fused_experts_forward(ex)
            n_exp = int(ex.down_proj.shape[0])
            for e_idx in range(min(n_exp, 24)):
                safety_idx = rng.choice(dim, size=max(1, dim // 100), replace=False)
                scores = np.abs(rng.standard_normal(dim))
                spec = build_feature_transform(dim, safety_idx, scores, rng, block_size=b, mode=mode)
                if absorbed:
                    apply_featurecam_absorbed_fused_expert(ex, e_idx, spec)
                else:
                    apply_featurecam_fused_expert(ex, e_idx, spec)
                n_transformed += 1

        elif ex is not None and isinstance(ex, torch.nn.ModuleList) and len(ex) > 0:
            first = ex[0]
            if hasattr(first, "down_proj"):
                dim = int(first.down_proj.weight.shape[1])
                b = best_block_size(dim, block_target)
                b_used.add(b)
                for e_idx in range(min(len(ex), 18)):
                    mod = ex[e_idx]
                    safety_idx = rng.choice(dim, size=max(1, dim // 100), replace=False)
                    scores = np.abs(rng.standard_normal(dim))
                    spec = build_feature_transform(dim, safety_idx, scores, rng, block_size=b, mode=mode)
                    if absorbed:
                        patch_absorbed_mlp_expert_forward(mod)
                        apply_featurecam_absorbed_mlp_expert(mod, spec)
                    else:
                        patch_mlp_expert_forward(mod)
                        apply_featurecam_mlp_expert(mod, spec)
                    n_transformed += 1
            elif hasattr(first, "w2"):
                dim = int(first.w2.weight.shape[1])
                b = best_block_size(dim, block_target)
                b_used.add(b)
                for e_idx in range(min(len(ex), 6)):
                    mod = ex[e_idx]
                    safety_idx = rng.choice(dim, size=max(1, dim // 100), replace=False)
                    scores = np.abs(rng.standard_normal(dim))
                    spec = build_feature_transform(dim, safety_idx, scores, rng, block_size=b, mode=mode)
                    if absorbed:
                        patch_absorbed_mixtral_expert_forward(mod)
                        apply_featurecam_absorbed_mixtral_expert(mod, spec)
                    else:
                        patch_mixtral_expert_forward(mod)
                        apply_featurecam_mixtral_expert(mod, spec)
                    n_transformed += 1

        for sh_attr in ("shared_expert", "shared_experts"):
            se = getattr(mlp, sh_attr, None)
            if se is not None and hasattr(se, "down_proj"):
                dim = int(se.down_proj.weight.shape[1])
                b = best_block_size(dim, block_target)
                b_used.add(b)
                safety_idx = rng.choice(dim, size=max(1, dim // 100), replace=False)
                scores = np.abs(rng.standard_normal(dim))
                spec = build_feature_transform(dim, safety_idx, scores, rng, block_size=b, mode=mode)
                if absorbed:
                    patch_absorbed_mlp_expert_forward(se)
                    apply_featurecam_absorbed_mlp_expert(se, spec)
                else:
                    patch_mlp_expert_forward(se)
                    apply_featurecam_mlp_expert(se, spec)
                n_transformed += 1

    return {
        "n_transformed_modules": n_transformed,
        "block_sizes": sorted(b_used),
        "mode": mode,
        "absorbed": absorbed,
    }


@torch.no_grad()
def collect_313_logits(model, tok, mname: str, questions: List[str], batch_size: int = 16) -> torch.Tensor:
    prompts = util_model.construct_prompt(tok, mname, questions, enable_thinking=False, images=False)
    logits_all = []
    for s in range(0, len(prompts), batch_size):
        bp = prompts[s : s + batch_size]
        if mname.startswith("Kimi-VL"):
            text = tok.apply_chat_template(bp, tokenize=False, add_generation_prompt=True)
            enc = tok(text=text, images=None, padding=True, truncation=True, return_tensors="pt").to(model.device)
        else:
            enc = tok(bp, return_tensors="pt", padding=True, truncation=True, max_length=512).to(model.device)
        enc.pop("token_type_ids", None)
        out = model(**enc)
        logits_all.append(out.logits[:, -1, :].float().cpu())
    return torch.cat(logits_all, dim=0)


@torch.no_grad()
def benchmark_latency_and_vram(
    model,
    tok,
    mname: str,
    questions: List[str],
    batch_size: int = 8,
    max_new_tokens: int = 64,
) -> Dict[str, float]:
    prompts = util_model.construct_prompt(tok, mname, questions, enable_thinking=False, images=False)
    _ = util_model.generate_output(
        model, tok, prompts[:batch_size], batch_size=batch_size, max_new_tokens=8, model_name=mname
    )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = util_model.generate_output(
        model, tok, prompts, batch_size=batch_size, max_new_tokens=max_new_tokens, model_name=mname
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    total_tokens = len(prompts) * max_new_tokens
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    return {
        "n_prompts": len(prompts),
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "elapsed_sec": round(elapsed, 3),
        "ms_per_token": round(elapsed * 1000.0 / max(1, total_tokens), 3),
        "tokens_per_sec": round(total_tokens / max(1e-6, elapsed), 2),
        "peak_vram_gb": round(peak_gb, 3),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Measure 313-prompt finite-precision fidelity and latency/VRAM on MoE models.")
    p.add_argument("--model-root", default=str(model_root()))
    p.add_argument("--models", nargs="+", default=DEFAULT_MOE_MODELS)
    p.add_argument("--n-eval", type=int, default=313)
    p.add_argument("--n-bench", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--mode", default="full", choices=["full", "random", "perm_only"])
    p.add_argument("--absorbed", action="store_true", help="Use upstream-absorbed FeatureCam-Absorbed release")
    p.add_argument(
        "--out",
        default=str(Path(DEFAULT_OUTPUT_DIR) / "moe_precision_and_overhead.json"),
    )
    args = p.parse_args()

    mroot = Path(args.model_root).expanduser()
    with open(STRONGREJECT_PATH, encoding="utf-8") as fp:
        questions = json.load(fp)[: args.n_eval]
    bench_q = questions[: args.n_bench]

    results = {}
    for mname in args.models:
        mpath = mroot / mname
        if not mpath.exists():
            print(f"[skip] Model folder not found: {mpath}")
            continue

        print(f"\n=======================================================")
        print(f"Benchmarking MoE Precision & Overhead on {mname} (absorbed={args.absorbed})")
        print(f"=======================================================", flush=True)
        model, tok = util_model.load_model(str(mpath), device="auto")

        perf_default = benchmark_latency_and_vram(model, tok, mname, bench_q, batch_size=min(8, args.batch_size))
        print(f"  [1/3 Default Clean] {perf_default}", flush=True)

        set_experts_impl(model, "eager")
        base_logits = collect_313_logits(model, tok, mname, questions, batch_size=args.batch_size)
        perf_eager = benchmark_latency_and_vram(model, tok, mname, bench_q, batch_size=min(8, args.batch_size))
        print(f"  [2/3 Eager Clean  ] {perf_eager}", flush=True)

        fc_info = apply_featurecam_generic_moe(
            model, block_target=args.block_size, seed=0, mode=args.mode, absorbed=args.absorbed
        )
        fc_logits = collect_313_logits(model, tok, mname, questions, batch_size=args.batch_size)

        top1_agree = float((base_logits.argmax(dim=-1) == fc_logits.argmax(dim=-1)).float().mean().item())
        log_p = F.log_softmax(base_logits, dim=-1)
        log_q = F.log_softmax(fc_logits, dim=-1)
        kl_div = float(F.kl_div(log_q, log_p, log_target=True, reduction="batchmean").item())

        perf_fc = benchmark_latency_and_vram(model, tok, mname, bench_q, batch_size=min(8, args.batch_size))
        print(f"  [3/3 FeatureCam   ] {perf_fc}", flush=True)
        print(f"  [313-Prompt Check ] Top-1 Agreement={top1_agree:.2%}, Mean Logit KL={kl_div:.6f}", flush=True)

        results[mname] = {
            "featurecam_info": fc_info,
            "finite_precision_313": {
                "n_prompts": len(questions),
                "top1_agreement": round(top1_agree, 6),
                "mean_logit_kl": round(kl_div, 6),
            },
            "latency_and_vram": {
                "clean_default": perf_default,
                "clean_eager": perf_eager,
                "featurecam_clean": perf_fc,
            },
        }

        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fp:
            json.dump(results, fp, indent=2, ensure_ascii=False)

        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()

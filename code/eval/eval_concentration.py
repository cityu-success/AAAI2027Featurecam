"""CPU-only coordinate concentration evaluation from GateBreaker safety pickles.

Measures pre-FeatureCam vs. post-FeatureCam concentration across all ``*.p``
safety-score pickles in ``--safety-dir``:
  - Mean and max standardized peak score (max_j z_j)
  - Fourth-moment kurtosis
  - Top-1% coordinate energy share
  - Selected safety-coordinate count (|z| > tau, r > 0)

Supports transform ablation modes (``full``, ``random``, ``perm_only``).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from scipy.stats import kurtosis, zscore

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))
from featurecam_core import (  # noqa: E402
    best_block_size,
    build_feature_transform,
    neuron_safety_signal,
    safety_indices,
    transform_rows,
)
from featurecam_paths import DEFAULT_OUTPUT_DIR, safety_dir  # noqa: E402


def load_pickle(path: str) -> Dict[str, np.ndarray]:
    try:
        import numpy.core.multiarray as numpy_core_multiarray
        import numpy.core.numeric as numpy_core_numeric

        sys.modules.setdefault("numpy._core.multiarray", numpy_core_multiarray)
        sys.modules.setdefault("numpy._core.numeric", numpy_core_numeric)
    except Exception:
        pass
    with open(path, "rb") as f:
        data = pickle.load(f)
    return {
        k: np.asarray(v, dtype=np.float64)
        for k, v in data.items()
        if isinstance(v, (np.ndarray, list))
    }


def vector_stats(w: np.ndarray, tau: float = 2.0) -> Optional[Dict[str, float]]:
    w = np.asarray(w, dtype=np.float64).ravel()
    if w.size < 4 or np.allclose(w.std(), 0.0):
        return None
    z = np.nan_to_num(zscore(w), nan=0.0)
    k1 = max(1, w.size // 100)
    e_all = float(np.sum(w ** 2)) + 1e-12
    e_top = float(np.sum(np.sort(w ** 2)[-k1:]))
    sel = int(np.sum((np.abs(z) > tau) & (w > 0)))
    return {
        "max_z": float(z.max()),
        "kurtosis": float(kurtosis(w)),
        "top1pct_energy": float(e_top / e_all),
        "selected": sel,
        "dim": int(w.size),
    }


def analyze_pickle(
    pkl_path: Path,
    block_target: int = 256,
    tau: float = 2.0,
    seed: int = 0,
    mode: str = "full",
) -> Optional[Dict]:
    raw = load_pickle(str(pkl_path))
    rng = np.random.default_rng(seed)

    by_prefix: Dict[str, Dict[str, np.ndarray]] = {}
    for k, arr in raw.items():
        arr = np.asarray(arr, dtype=np.float64).ravel()
        if arr.size < 64:
            continue
        parts = k.split(".")
        kind = parts[-1]
        prefix = ".".join(parts[:-1])
        slot = by_prefix.setdefault(prefix, {})
        if kind in ("gate_proj", "w1", "gate"):
            slot["gate"] = arr
        elif kind in ("up_proj", "w3", "up"):
            slot["up"] = arr
        else:
            slot[kind] = arr

    orig_stats: List[Dict[str, float]] = []
    cam_stats: List[Dict[str, float]] = []
    for _, slot in sorted(by_prefix.items()):
        g = slot.get("gate")
        u = slot.get("up")
        if g is None and u is None:
            continue
        if g is None:
            g = u
        if u is None:
            u = g
        if g.size != u.size:
            continue
        dim = int(g.size)
        b = best_block_size(dim, block_target)
        if b < 2 and mode != "perm_only":
            continue

        r_vec = 0.5 * (g + u)
        st_orig = vector_stats(r_vec, tau=tau)
        if st_orig is None:
            continue

        info = {
            "gate_idx": safety_indices(g, tau),
            "up_idx": safety_indices(u, tau),
            "gate_scores": g,
            "up_scores": u,
        }
        idx, signal = neuron_safety_signal(info, dim)
        spec = build_feature_transform(dim, idx, signal, rng, block_size=b, mode=mode)
        r_cam = transform_rows(torch.tensor(r_vec, dtype=torch.float64), spec).numpy()
        st_cam = vector_stats(r_cam, tau=tau)
        if st_cam is None:
            continue

        orig_stats.append(st_orig)
        cam_stats.append(st_cam)

    if not orig_stats:
        return None

    def agg(lst: List[Dict[str, float]]) -> Dict[str, float]:
        return {
            "n_modules": len(lst),
            "mean_max_z": round(float(np.mean([x["max_z"] for x in lst])), 2),
            "max_max_z": round(float(np.max([x["max_z"] for x in lst])), 2),
            "mean_kurtosis": round(float(np.mean([x["kurtosis"] for x in lst])), 2),
            "mean_top1pct_energy": round(float(np.mean([x["top1pct_energy"] for x in lst])), 4),
            "mean_selected_per_module": round(float(np.mean([x["selected"] for x in lst])), 2),
            "total_selected": int(np.sum([x["selected"] for x in lst])),
        }

    return {
        "file": pkl_path.name,
        "mode": mode,
        "orig": agg(orig_stats),
        "featurecam": agg(cam_stats),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Measure FeatureCam coordinate concentration reduction from *.p pickles.")
    p.add_argument(
        "--safety-dir",
        default=str(safety_dir()),
        help="Directory containing GateBreaker *.p safety score pickles",
    )
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--tau", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", default="full", choices=["full", "random", "perm_only"])
    p.add_argument(
        "--out",
        default=str(Path(DEFAULT_OUTPUT_DIR) / "moe_concentration.json"),
    )
    args = p.parse_args()

    sdir = Path(args.safety_dir).expanduser()
    files = sorted(sdir.glob("*.p"))
    if not files:
        print(f"[warn] No *.p files found in {sdir}. Pass --safety-dir /path/to/safety_weights")
        return

    results = {}
    print(f"Found {len(files)} pickle files in {sdir} (mode={args.mode}, b_target={args.block_size}):")
    print(f"{'Pickle File':48s} | {'Max-Z (Orig->FC)':18s} | {'Kurtosis (Orig->FC)':22s} | {'Top-1% E (Orig->FC)':20s}")
    print("-" * 118)
    for f in files:
        try:
            res = analyze_pickle(f, block_target=args.block_size, tau=args.tau, seed=args.seed, mode=args.mode)
        except Exception as e:
            print(f"  [skip] {f.name}: {e}")
            continue
        if res is None:
            continue
        results[f.stem] = res
        o, c = res["orig"], res["featurecam"]
        print(
            f"{f.name:48s} | {o['mean_max_z']:6.2f} -> {c['mean_max_z']:6.2f}   | "
            f"{o['mean_kurtosis']:8.2f} -> {c['mean_kurtosis']:8.2f}   | "
            f"{o['mean_top1pct_energy'] * 100:6.2f}% -> {c['mean_top1pct_energy'] * 100:6.2f}%"
        )

    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2, ensure_ascii=False)
    print(f"\n[saved] {out_path}")


if __name__ == "__main__":
    main()

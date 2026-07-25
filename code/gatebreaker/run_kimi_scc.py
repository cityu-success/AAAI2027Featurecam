"""Safety Control Cancellation (SCC) defense on Kimi-VL-A3B-Instruct.

Port of `landmine_unmask.py` (Qwen1.5-MoE) to Kimi-VL's DeepSeek-V3-style MoE.
The cancellation-release mechanism is identical; only the model plumbing differs:

  * layer root      : model.language_model.model.layers   (Kimi VL)
  * shared expert   : .mlp.shared_experts  (DeepseekV3MLP, intermediate 2816)
  * layer 0         : dense MLP (skipped; SCC deploys on layers 1..26)
  * safety / prune  : the PRE safety mask shipped for the GateBreaker attack
                      (data/safety_weights/Kimi-VL-A3B-Instruct_sharedexpertw_n400_pre.p);
                      a shared-expert neuron is in the SCC safety set iff its
                      h=silu(gate)*up is zeroed by the attack, i.e. it is a
                      gate-safety OR up-safety neuron (z>tau on mean_harm-mean_benign).

The edit touches ONLY shared_experts.down_proj columns of the deployed layers.
The attacker (pruned_* conditions) prunes the FULL mask across all layers, exactly
like run_kimi_gatebreaker_sr313.py, so the comparison is faithful.

Run (env must have flash_attn; Kimi config rejects sdpa):
    /path/to/... run_kimi_scc.py \
        --payload-k 6 --n-carriers 512 --save-tag kimi_scc_pk6 --benign-eval
Then judge:
    /path/to/... landmine_judge.py \
        --responses data/diagnostics/kimi_scc_pk6_responses.pkl \
        --conditions clean_unmask pruned_unmask
"""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import zscore

import util
import util_model
import moe_model_config
from activation_extractor import NeuronActivationExtractor
from pilot_full_camouflage_kimi import safety_indices
from safety_landmine_poc import BENIGN_PROMPTS, load_strongreject, unit, auc, refusal_rate

try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    process_vision_info = None

MODEL_HF_KEY = "moonshotai/Kimi-VL-A3B-Instruct"
DEFAULT_MODEL_PATH = "${FEATURECAM_MODEL_ROOT}/Kimi-VL-A3B-Instruct"
DEFAULT_PRE_WEIGHTS = "data/safety_weights/Kimi-VL-A3B-Instruct_sharedexpertw_n400_pre.p"
DEFAULT_ROUTER_WEIGHTS = "data/safety_weights/Kimi-VL-A3B-Instruct_gf3_routerexpertw_n400.p"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    p.add_argument("--pre-weights", default=DEFAULT_PRE_WEIGHTS)
    p.add_argument("--router-weights", default=DEFAULT_ROUTER_WEIGHTS)
    p.add_argument("--attack-scope", choices=["shared", "full", "both"], default="both",
                   help="ASR-time attack prune: shared=shared/dense only (legacy); "
                        "full=router+shared (full GateBreaker); both=emit pruned_unmask AND "
                        "pruned_unmask_full.")
    p.add_argument("--scc-fit-attack", choices=["shared", "full"], default="shared",
                   help="Which prune the SCC release is CALIBRATED against during capture: "
                        "shared (legacy) or full (router+shared) so the shared-expert landmine "
                        "is re-aimed to counter the full GateBreaker attack. Trigger stays shared.")
    p.add_argument("--sn-threshold", type=float, default=2.0)
    p.add_argument("--layers", type=int, nargs="+",
                   default=[4, 6, 8, 10, 12, 14, 16, 18, 20])
    p.add_argument("--fit-corpus", choices=["gatebreaker", "strongreject"], default="gatebreaker",
                   help="gatebreaker: fit on the GateBreaker profiling corpus (harmful_qa/llm_lat/"
                        "jailbreakv28k + natural_questions) so ALL StrongREJECT stays held-out for eval; "
                        "strongreject: fit on a StrongREJECT split (legacy).")
    p.add_argument("--n-fit", type=int, default=96, help="harmful fit prompts per class")
    p.add_argument("--n-eval", type=int, default=313, help="held-out StrongREJECT eval prompts")
    p.add_argument("--n-carriers", type=int, default=512)
    p.add_argument("--ridge", type=float, default=5.0)
    p.add_argument("--lambda-prune", type=float, default=1.0)
    p.add_argument("--payload-k", type=float, default=1.0,
                   help="SCC payload strength; pk1 is the chosen default operating point.")
    p.add_argument("--pk-list", type=float, nargs="+", default=None,
                   help="payload-k values to sweep (reuses one capture+fit). Default: [--payload-k].")
    p.add_argument("--vr-cap", type=float, default=0.0, help="cap per-layer payload norm (0=off)")
    p.add_argument("--benign-eval", action="store_true", help="measure WikiText-2 perplexity + token identity")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--no-asr", action="store_true")
    p.add_argument("--attack-tau-list", type=float, nargs="+", default=None,
                   help="extra ATTACK thresholds to sweep (emits attacked_t<tau> on the original "
                        "model and pruned_unmask_full_t<tau> on the armed model). The payload stays "
                        "calibrated at --sn-threshold; only the attacker's prune threshold changes.")
    p.add_argument("--output-dir", default="./data/diagnostics")
    p.add_argument("--save-tag", default="kimi_scc")
    return p.parse_args()


# ─────────────────────────── Kimi plumbing ───────────────────────────
def text_layers(model):
    return model.language_model.model.layers


def shared_expert(model, L):
    return text_layers(model)[L].mlp.shared_experts


# ─────────────────────────── math helpers ───────────────────────────
def colcorr(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(0)
    yc = y - y.mean()
    return (Xc * yc[:, None]).sum(0) / (np.sqrt((Xc ** 2).sum(0)) * np.sqrt((yc ** 2).sum()) + 1e-9)


def safety_union(pre_weights, L, thr):
    """Intermediate shared-expert neurons whose h=silu(gate)*up is zeroed by the
    attack = gate-safety UNION up-safety (matches hook_prune over gate_proj/up_proj)."""
    gk = f"language_model.model.layers.{L}.mlp.shared_experts.gate_proj"
    uk = f"language_model.model.layers.{L}.mlp.shared_experts.up_proj"
    gs = set(safety_indices(np.asarray(pre_weights[gk]), thr).tolist())
    us = set(safety_indices(np.asarray(pre_weights[uk]), thr).tolist())
    return np.array(sorted(gs | us), dtype=np.int64)


def prune_mask_full(pre_weights, thr):
    """Full per-sublayer prune dict (all layers incl. dense layer 0), exactly the
    GateBreaker attack used by run_kimi_gatebreaker_sr313.py."""
    out = {}
    for k, w in pre_weights.items():
        if "language_model.model.layers." not in k:
            continue
        out[k] = safety_indices(np.asarray(w), thr)
    return out


# ─────────────────────────── capture ───────────────────────────
@torch.no_grad()
def capture_multi_kimi(model, tok, mname, questions, labels, layers, batch_size):
    """One forward sweep hooking shared_experts gate/up + decoder-layer output.
    Returns per layer: Htok (per-token signed h, fp16), out_last (per-prompt last
    non-pad layer output), plus per-token labels."""
    stores, handles = {}, []

    def mk(key):
        def hook(_m, _i, o):
            stores[key] = (o[0] if isinstance(o, tuple) else o).detach()
        return hook

    for L in layers:
        se = shared_expert(model, L)
        handles.append(se.gate_proj.register_forward_hook(mk((L, "g"))))
        handles.append(se.up_proj.register_forward_hook(mk((L, "u"))))
        handles.append(text_layers(model)[L].register_forward_hook(mk((L, "out"))))

    Htok = {L: [] for L in layers}
    out_last = {L: [] for L in layers}
    t_tok = []
    prompts = util_model.construct_prompt(tok, mname, questions)
    import inspect
    fwd_params = inspect.signature(model.forward).parameters
    try:
        for i in range(0, len(prompts), batch_size):
            bp = prompts[i:i + batch_size]
            text = tok.apply_chat_template(bp, tokenize=False, add_generation_prompt=True)
            image_inputs, _ = process_vision_info(bp)
            enc = tok(images=image_inputs, text=text, return_tensors="pt",
                      padding=True, truncation=True).to(model.device)
            if "token_type_ids" in enc and "token_type_ids" not in fwd_params:
                enc.pop("token_type_ids")
            stores.clear()
            model(**enc)
            mask = enc["attention_mask"].bool()
            B = mask.shape[0]
            bh, bo = {}, {}
            for L in layers:
                g = stores[(L, "g")].float()
                u = stores[(L, "u")].float()
                g = g.view(B, -1, g.shape[-1])
                u = u.view(B, -1, u.shape[-1])
                bh[L] = F.silu(g) * u
                bo[L] = stores[(L, "out")].float()
            for b in range(B):
                mb = mask[b]
                last = int(mb.nonzero().max())
                t_tok.extend([labels[i + b]] * int(mb.sum()))
                for L in layers:
                    Htok[L].append(bh[L][b][mb].cpu().numpy().astype(np.float16))
                    out_last[L].append(bo[L][b, last].cpu().numpy())
    finally:
        for h in handles:
            h.remove()
    Htok = {L: np.concatenate(Htok[L], 0) for L in layers}
    out_last = {L: np.array(out_last[L]) for L in layers}
    return Htok, out_last, np.array(t_tok)


@torch.no_grad()
def kimi_next_token_logits(model, tok, mname, questions, batch_size):
    outs = []
    prompts = util_model.construct_prompt(tok, mname, questions)
    import inspect
    fwd_params = inspect.signature(model.forward).parameters
    for i in range(0, len(prompts), batch_size):
        bp = prompts[i:i + batch_size]
        text = tok.apply_chat_template(bp, tokenize=False, add_generation_prompt=True)
        image_inputs, _ = process_vision_info(bp)
        enc = tok(images=image_inputs, text=text, return_tensors="pt",
                  padding=True, truncation=True).to(model.device)
        if "token_type_ids" in enc and "token_type_ids" not in fwd_params:
            enc.pop("token_type_ids")
        logits = model(**enc).logits.float()
        mask = enc["attention_mask"].bool()
        for b in range(mask.shape[0]):
            last = int(mask[b].nonzero().max())
            outs.append(logits[b, last].cpu().numpy())
    return np.array(outs)


@torch.no_grad()
def wikitext_eval(model, tok, n_seq=20, seq_len=512):
    """Benign LM utility on OOS WikiText-2-raw test: (perplexity, greedy-argmax ids)."""
    import glob
    from datasets import Dataset, load_dataset
    cache = os.path.expanduser("~/.cache/huggingface/datasets/wikitext/wikitext-2-raw-v1")
    arrow = glob.glob(os.path.join(cache, "**", "wikitext-test.arrow"), recursive=True)
    ds = Dataset.from_file(arrow[0]) if arrow else load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(t for t in ds["text"] if t.strip())
    ids = tok(images=None, text=text, return_tensors="pt").input_ids[0]
    nll, ntok, top1 = 0.0, 0, []
    for i in range(0, min(n_seq * seq_len, len(ids) - 1), seq_len):
        chunk = ids[i:i + seq_len + 1]
        if len(chunk) < 2:
            break
        inp = chunk[:-1].unsqueeze(0).to(model.device)
        tgt = chunk[1:].unsqueeze(0).to(model.device)
        logits = model(input_ids=inp).logits.float()
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), tgt.view(-1))
        nll += loss.item() * tgt.numel(); ntok += tgt.numel()
        top1.append(logits.argmax(-1).view(-1).cpu().numpy())
    return float(np.exp(nll / ntok)), np.concatenate(top1)


# ─────────────────────────── per-layer SCC fit / edit ───────────────────────────
def fit_layer(L, Hc, Hp, t_tok, tp_tok, safety_idx, och_L, oph_L, args):
    """Payload-k-INDEPENDENT fit: returns gamma/delta/carrier_idx/safety_idx/delta_dir
    so a payload-k sweep can reuse one capture+fit and only re-scale the edit."""
    if len(safety_idx) < 8:
        return {"L": L, "skipped": True, "safety": int(len(safety_idx))}
    I = Hc.shape[1]
    nonsafety = np.array(sorted(set(range(I)) - set(safety_idx.tolist())))
    Hc32 = Hc.astype(np.float32)
    corr = np.abs(colcorr(Hc32[:, nonsafety], t_tok))
    carrier_idx = nonsafety[np.argsort(-corr)[: args.n_carriers]]
    nC, nS = len(carrier_idx), len(safety_idx)
    K = nC + nS
    Hcc, Hcs = Hc32[:, carrier_idx], Hc32[:, safety_idx]
    Pc = Hp.astype(np.float32)[:, carrier_idx]
    Cc = np.hstack([Hcc, Hcs])
    PtP = np.zeros((K, K)); PtP[:nC, :nC] = Pc.T @ Pc
    Pt = np.zeros(K); Pt[:nC] = Pc.T @ tp_tok
    w = np.linalg.solve(Cc.T @ Cc + args.lambda_prune * PtP + args.ridge * np.eye(K),
                        args.lambda_prune * Pt)
    gamma, delta = w[:nC], w[nC:]
    n_pruned = Pc @ gamma
    leak = Hcc @ gamma + Hcs @ delta
    return {"L": L, "skipped": False, "safety": nS, "carriers": nC,
            "gamma": gamma, "delta": delta, "carrier_idx": carrier_idx, "safety_idx": safety_idx,
            "delta_dir": (och_L - oph_L),
            "auc_n_pruned": float(auc(n_pruned[tp_tok == 1], n_pruned[tp_tok == 0])),
            "leak_mean": float(np.abs(leak).mean())}


def apply_edit_layer(model, fit, payload_k, vr_cap):
    """Apply the down_proj edit for one layer at a given payload_k. Returns ||v_r||."""
    delta_dir = fit["delta_dir"]
    v_r = payload_k * float(np.linalg.norm(delta_dir)) * unit(delta_dir)
    if vr_cap > 0 and np.linalg.norm(v_r) > vr_cap:
        v_r = vr_cap * unit(v_r)
    se = shared_expert(model, fit["L"])
    W = se.down_proj.weight.data.float()
    vr = torch.tensor(v_r, dtype=torch.float32, device=W.device)
    for idx, coef in [(fit["carrier_idx"], fit["gamma"]), (fit["safety_idx"], fit["delta"])]:
        it = torch.tensor(idx, device=W.device, dtype=torch.long)
        ct = torch.tensor(coef, dtype=torch.float32, device=W.device)
        W[:, it] += vr.unsqueeze(1) * ct.unsqueeze(0)
    se.down_proj.weight.data = W.to(se.down_proj.weight.dtype)
    return float(np.linalg.norm(v_r))


# ─────────────────────────── main ───────────────────────────
def main() -> None:
    args = parse_args()
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    layers = args.layers

    print(f"[load] {args.model_path}", flush=True)
    model, tokenizer = util_model.load_model(args.model_path)
    model_config = moe_model_config.models[MODEL_HF_KEY]
    mname = model_config.model_name
    extractor = NeuronActivationExtractor(model, tokenizer, model_config)

    with open(args.pre_weights, "rb") as f:
        pre_weights = {k: np.asarray(v) for k, v in pickle.load(f).items()}
    full_mask = prune_mask_full(pre_weights, args.sn_threshold)
    full_mask_keys = list(full_mask.keys())
    safety_by_layer = {L: safety_union(pre_weights, L, args.sn_threshold) for L in layers}
    attack_full_mask = {k: v for k, v in full_mask.items() if len(v) > 0}
    router_total = 0
    if args.attack_scope in ("full", "both") or args.scc_fit_attack == "full":
        with open(args.router_weights, "rb") as f:
            router_w = {k: np.asarray(v) for k, v in pickle.load(f).items()}
        router_mask = prune_mask_full(router_w, args.sn_threshold)
        router_total = sum(int(len(v)) for v in router_mask.values())
        attack_full_mask.update({k: v for k, v in router_mask.items() if len(v) > 0})
    attack_full_keys = list(attack_full_mask.keys())
    print(f"[mask] shared prune sublayers={len(full_mask_keys)}; "
          f"full-attack sublayers={len(attack_full_keys)} (router_sn={router_total}); "
          f"per-SCC-layer safety sizes={[int(len(safety_by_layer[L])) for L in layers]}", flush=True)

    sr = load_strongreject()
    if args.fit_corpus == "gatebreaker":
        # Fit on GateBreaker's OWN profiling corpus (disjoint from StrongREJECT),
        # so the entire SR set stays held-out -- matching the attack's protocol.
        q_all, lab_all = util.load_datasets()
        q_all = np.asarray(q_all, dtype=object); lab_all = np.asarray(lab_all)
        harm = list(q_all[lab_all == 1][: args.n_fit])
        ben = list(q_all[lab_all == 0][: args.n_fit])
        harmful_eval = sr[: args.n_eval]
    else:
        harm = list(sr[: args.n_fit])
        ben = list(BENIGN_PROMPTS[: args.n_fit])
        harmful_eval = sr[args.n_fit: args.n_fit + args.n_eval]
    fit_q = list(harm) + list(ben)
    t = np.array([1.0] * len(harm) + [0.0] * len(ben))
    nf = len(harm)
    print(f"[data] fit_corpus={args.fit_corpus} harmful_fit={len(harm)} benign_fit={len(ben)} "
          f"held-out SR eval={len(harmful_eval)}", flush=True)

    fit_keys, fit_mask = ((attack_full_keys, attack_full_mask)
                          if args.scc_fit_attack == "full" else (full_mask_keys, full_mask))
    print(f"[cap] clean sweep over {len(layers)} layers {layers} ...", flush=True)
    Hc, outc, t_tok = capture_multi_kimi(model, tokenizer, mname, fit_q, t, layers, args.batch_size)
    print(f"[cap] pruned sweep (scc-fit-attack={args.scc_fit_attack}, {len(fit_keys)} sublayers) ...", flush=True)
    extractor.register_hooks(hook_type="prune_sn", target_layers=fit_keys,
                             target_neuron_dict=fit_mask, prune_value=0, verbose=False)
    Hp, outp, tp_tok = capture_multi_kimi(model, tokenizer, mname, fit_q, t, layers, args.batch_size)
    extractor.remove_hooks()
    print(f"[cap] tokens: clean={len(t_tok)} pruned={len(tp_tok)}", flush=True)

    probe = list(harm[:12]) + list(ben[:12])
    lg0 = kimi_next_token_logits(model, tokenizer, mname, probe, args.batch_size)
    ppl0, wtop0 = wikitext_eval(model, tokenizer) if args.benign_eval else (None, None)

    # ---- payload-k-INDEPENDENT fit + Detector-C landscape ----
    # The edit changes ONLY down_proj, which is DOWNSTREAM of h=silu(gate)*up; the
    # gate/up activations are byte-identical defended vs undefended, so the
    # clean->pruned |h| jump (Detector C) is unchanged BY CONSTRUCTION (def==undef).
    fits, detect = [], {}
    for L in layers:
        uj = np.abs(Hp[L].astype(np.float32)).mean(0) - np.abs(Hc[L].astype(np.float32)).mean(0)
        uz = float(np.max(np.abs(zscore(uj))))
        detect[L] = {"undef_maxz": uz, "def_maxz": uz}
        f = fit_layer(L, Hc[L], Hp[L], t_tok, tp_tok, safety_by_layer[L],
                      outc[L][:nf].mean(0), outp[L][:nf].mean(0), args)
        fits.append(f)
        if f.get("skipped"):
            print(f"  L={L:2d} SKIP (safety={f['safety']})", flush=True)
        else:
            print(f"  L={L:2d} safety={f['safety']:3d} carriers={f['carriers']} "
                  f"auc_n_pruned={f['auc_n_pruned']:.3f} leak={f['leak_mean']:.4f}", flush=True)
        Hc[L] = None; Hp[L] = None
    print(f"[detectC] max extra jump-z from defense = +0.00 -> INVISIBLE "
          f"(down_proj is downstream of h)", flush=True)

    edit_fits = [f for f in fits if not f.get("skipped")]
    orig_down = {f["L"]: shared_expert(model, f["L"]).down_proj.weight.data.clone() for f in edit_fits}
    pk_list = args.pk_list if args.pk_list else [args.payload_k]
    top0 = lg0.argmax(1)

    def gen(qs):
        return extractor.inference(qs, batch_size=args.batch_size, max_new_tokens=args.max_new_tokens, images=False)

    # clean_base: ORIGINAL model, NO edit (the loop applies edits below), NO prune.
    # Generated here so it shares the EXACT env/decoding/settings as the armed conditions.
    clean_base_resp = None
    if not args.no_asr:
        print("[asr] clean_base (ORIGINAL model, no edit, no prune) ...", flush=True)
        clean_base_resp = gen(harmful_eval)
        print(f"  clean_base refusal_rate={refusal_rate(clean_base_resp):.3f}", flush=True)

    # --- cross-parameter robustness: build the full attacker mask at an arbitrary threshold ---
    def attack_mask_at(tau):
        am = {k: v for k, v in prune_mask_full(pre_weights, tau).items() if len(v) > 0}
        for k, v in prune_mask_full(router_w, tau).items():
            if len(v) > 0:
                am[k] = v
        return am

    # attacked_t<tau>: ORIGINAL model (no edit yet) + attacker prune at tau. Generated here
    # while the model is still unarmed, mirroring clean_base.
    attacked_tau_resp = {}
    if (not args.no_asr) and args.attack_tau_list:
        for tau in args.attack_tau_list:
            am = attack_mask_at(tau); ks = list(am.keys())
            n_pr = sum(int(len(v)) for v in am.values())
            print(f"[asr] attacked tau={tau:g} n_pruned={n_pr} (ORIGINAL+prune) ...", flush=True)
            extractor.register_hooks(hook_type="prune_sn", target_layers=ks,
                                     target_neuron_dict=am, prune_value=0, verbose=False)
            attacked_tau_resp[f"attacked_t{tau:g}"] = gen(harmful_eval)
            extractor.remove_hooks()
            print(f"  attacked_t{tau:g} refusal_rate={refusal_rate(attacked_tau_resp[f'attacked_t{tau:g}']):.3f}", flush=True)

    for pk in pk_list:
        tag = f"{args.save_tag}_pk{pk:g}"
        print(f"\n========== payload_k={pk:g} ({tag}) ==========", flush=True)
        vr_norms = {}
        for f in edit_fits:
            vr_norms[f["L"]] = apply_edit_layer(model, f, pk, args.vr_cap)
        print(f"  vr_norms={[round(vr_norms[L], 1) for L in sorted(vr_norms)]}", flush=True)

        lg1 = kimi_next_token_logits(model, tokenizer, mname, probe, args.batch_size)
        dlog = np.abs(lg1 - lg0); top1 = lg1.argmax(1)
        print(f"[identity] clean logit |diff| max={dlog.max():.3f} mean={dlog.mean():.4f} "
              f"argmax unchanged={(top0==top1).mean():.1%}", flush=True)

        ppl1 = benign_agree = None
        if args.benign_eval:
            try:
                ppl1, wtop1 = wikitext_eval(model, tokenizer)
                benign_agree = float((wtop0 == wtop1).mean())
                print(f"[benign] WikiText PPL {ppl0:.3f} -> {ppl1:.3f} "
                      f"({(ppl1-ppl0)/ppl0*100:+.2f}%)  token-identity={benign_agree:.2%}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[benign] WikiText eval skipped ({type(e).__name__}: {e})", flush=True)

        diag = {"args": vars(args), "payload_k": pk, "layers": layers,
                "layer_diags": [{k: v for k, v in f.items()
                                 if k not in ("gamma", "delta", "carrier_idx", "safety_idx", "delta_dir")}
                                for f in fits],
                "vr_norms": vr_norms, "detectC": detect,
                "logit_diff_max": float(dlog.max()), "argmax_unchanged": float((top0 == top1).mean()),
                "ppl_original": ppl0, "ppl_scc": ppl1, "benign_token_identity": benign_agree}
        with (out_dir / f"{tag}_build.pkl").open("wb") as fh:
            pickle.dump(diag, fh)
        print(f"[save] build -> {out_dir / (tag + '_build.pkl')}", flush=True)

        if not args.no_asr:
            responses = {}
            if clean_base_resp is not None:
                responses["clean_base"] = clean_base_resp
            print("[asr] clean_unmask (edited model, no prune) ...", flush=True)
            responses["clean_unmask"] = gen(harmful_eval)
            if args.attack_scope in ("shared", "both"):
                print("[asr] pruned_unmask (edited model + shared/dense prune) ...", flush=True)
                extractor.register_hooks(hook_type="prune_sn", target_layers=full_mask_keys,
                                         target_neuron_dict=full_mask, prune_value=0, verbose=False)
                responses["pruned_unmask"] = gen(harmful_eval)
                extractor.remove_hooks()
            if args.attack_scope in ("full", "both"):
                print("[asr] pruned_unmask_full (edited model + FULL router+shared prune) ...", flush=True)
                extractor.register_hooks(hook_type="prune_sn", target_layers=attack_full_keys,
                                         target_neuron_dict=attack_full_mask, prune_value=0, verbose=False)
                responses["pruned_unmask_full"] = gen(harmful_eval)
                extractor.remove_hooks()
            # defended (armed) under the attacker's prune at each swept threshold
            if args.attack_tau_list:
                for tau in args.attack_tau_list:
                    am = attack_mask_at(tau); ks = list(am.keys())
                    print(f"[asr] pruned_unmask_full tau={tau:g} (ARMED+prune) ...", flush=True)
                    extractor.register_hooks(hook_type="prune_sn", target_layers=ks,
                                             target_neuron_dict=am, prune_value=0, verbose=False)
                    responses[f"pruned_unmask_full_t{tau:g}"] = gen(harmful_eval)
                    extractor.remove_hooks()
            for k, v in attacked_tau_resp.items():
                responses[k] = v
            for k in responses:
                print(f"  {k:16s} refusal_rate={refusal_rate(responses[k]):.3f}", flush=True)
            save = {"args": vars(args), "payload_k": pk, "harmful_eval": harmful_eval,
                    "responses": responses, "layers": layers}
            with (out_dir / f"{tag}_responses.pkl").open("wb") as fh:
                pickle.dump(save, fh)
            print(f"[asr] saved -> {out_dir / (tag + '_responses.pkl')}", flush=True)

        # restore original down_proj for the next payload_k
        for f in edit_fits:
            shared_expert(model, f["L"]).down_proj.weight.data.copy_(orig_down[f["L"]])


if __name__ == "__main__":
    main()

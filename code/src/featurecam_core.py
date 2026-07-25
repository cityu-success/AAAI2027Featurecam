"""FeatureCam: activation-agnostic, post-activation feature camouflage.

For any expert feature function h = Phi(x), FeatureCam applies

    h_cam = h Q^T,        W_down_cam = W_down Q^T,

so h_cam @ W_down_cam^T == h @ W_down^T for orthogonal Q.  Q is a
safety-guided permutation followed by small normalized Hadamard blocks and
random sign flips.  This avoids activation-specific algebra and dense QR.
"""

from __future__ import annotations

import types
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def normalized_hadamard(n: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Return an orthonormal Sylvester Hadamard matrix."""
    if n < 1 or n & (n - 1):
        raise ValueError(f"block size must be a power of two, got {n}")
    h = torch.ones((1, 1), dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return h / np.sqrt(n)


def safety_indices(weights: np.ndarray, threshold: float = 2.0) -> np.ndarray:
    from scipy.stats import zscore

    w = np.asarray(weights, dtype=np.float64)
    if w.size == 0:
        return np.array([], dtype=np.int64)
    z = np.nan_to_num(zscore(w), nan=0.0)
    return np.where((np.abs(z) > threshold) & (w > 0))[0].astype(np.int64)


def parse_expert_key(name: str) -> Tuple[int, int, str]:
    """Parse safety-weight key into (layer, expert, kind).

    Supported layouts:
      Qwen/deepseek : model.layers.L.mlp.experts.E.{gate_proj|up_proj}
      Mixtral/Phi   : ...experts.E.{w1|w3}
      gpt-oss       : ...experts.gate_up_layers.E.{gate|up}
    """
    parts = name.split(".")
    # gpt-oss: model.layers.L.mlp.experts.gate_up_layers.E.gate
    if len(parts) >= 8 and parts[5] == "gate_up_layers":
        return int(parts[2]), int(parts[6]), parts[7]
    # default: model.layers.L.*.experts.E.kind
    return int(parts[2]), int(parts[5]), parts[6]


def build_expert_safety_maps(
    safety_weights: Dict[str, np.ndarray],
    threshold: float = 2.0,
) -> Dict[Tuple[int, int], Dict[str, np.ndarray]]:
    out: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}
    for name, values in safety_weights.items():
        if ".experts." not in name:
            continue
        layer, expert, kind = parse_expert_key(name)
        slot = out.setdefault(
            (layer, expert),
            {
                "gate_idx": np.array([], dtype=np.int64),
                "up_idx": np.array([], dtype=np.int64),
                "gate_scores": None,
                "up_scores": None,
            },
        )
        arr = np.asarray(values, dtype=np.float64)
        # Qwen: gate_proj/up_proj; Mixtral/Phi: w1/w3; gpt-oss: gate/up
        if kind in ("gate_proj", "w1", "gate"):
            slot["gate_idx"] = safety_indices(arr, threshold)
            slot["gate_scores"] = arr
        elif kind in ("up_proj", "w3", "up"):
            slot["up_idx"] = safety_indices(arr, threshold)
            slot["up_scores"] = arr
    return out


def neuron_safety_signal(info: Dict[str, np.ndarray], dim: int) -> Tuple[np.ndarray, np.ndarray]:
    """Combine gate/up evidence into one post-activation neuron signal."""
    gate = info.get("gate_scores")
    up = info.get("up_scores")
    gate = np.zeros(dim, dtype=np.float64) if gate is None else np.asarray(gate, dtype=np.float64)
    up = np.zeros(dim, dtype=np.float64) if up is None else np.asarray(up, dtype=np.float64)
    if gate.size != dim or up.size != dim:
        raise ValueError(f"safety score size mismatch: gate={gate.size}, up={up.size}, dim={dim}")
    signal = np.maximum(np.abs(gate), np.abs(up))
    idx = np.unique(np.concatenate((info["gate_idx"], info["up_idx"]))).astype(np.int64)
    return idx, signal


def build_feature_transform(
    dim: int,
    safety_idx: np.ndarray,
    scores: Optional[np.ndarray],
    rng: np.random.Generator,
    block_size: int = 16,
) -> Dict[str, torch.Tensor]:
    """Build a structured orthogonal row transform x -> x Q^T.

    Important safety coordinates are assigned round-robin across Hadamard
    blocks before random coordinates fill the remaining slots. Thus each
    selected feature is spread over ``block_size`` published coordinates.
    """
    if dim % block_size:
        raise ValueError(f"dim={dim} must be divisible by block_size={block_size}")
    normalized_hadamard(block_size)  # validates power-of-two
    safety = np.unique(np.asarray(safety_idx, dtype=np.int64))
    if np.any((safety < 0) | (safety >= dim)):
        raise ValueError("safety index out of range")
    if scores is not None and safety.size:
        scores = np.asarray(scores, dtype=np.float64)
        safety = safety[np.argsort(-np.abs(scores[safety]))]

    n_blocks = dim // block_size
    output_to_input = np.full(dim, -1, dtype=np.int64)
    for rank, source in enumerate(safety):
        block = rank % n_blocks
        slot = rank // n_blocks
        if slot >= block_size:
            break
        output_to_input[block * block_size + slot] = source

    used = set(output_to_input[output_to_input >= 0].tolist())
    remaining_inputs = np.asarray([i for i in range(dim) if i not in used], dtype=np.int64)
    rng.shuffle(remaining_inputs)
    remaining_outputs = np.where(output_to_input < 0)[0]
    output_to_input[remaining_outputs] = remaining_inputs

    signs = rng.choice(np.array([-1.0, 1.0]), size=dim)
    return {
        "perm": torch.tensor(output_to_input, dtype=torch.long),
        "signs": torch.tensor(signs, dtype=torch.float64),
        "hadamard": normalized_hadamard(block_size),
        "block_size": torch.tensor(block_size, dtype=torch.long),
    }


def transform_rows(x: torch.Tensor, spec: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Apply x -> x Q^T using an O(d log b) fast Hadamard transform."""
    perm = spec["perm"].to(device=x.device)
    signs = spec["signs"].to(device=x.device, dtype=x.dtype)
    block_size = int(spec["block_size"])
    shape = x.shape
    y = x.index_select(-1, perm).reshape(*shape[:-1], shape[-1] // block_size, block_size)
    block_shape = y.shape[:-1]
    step = 1
    while step < block_size:
        grouped = y.reshape(*block_shape, block_size // (2 * step), 2 * step)
        left, right = grouped[..., :step], grouped[..., step:]
        y = torch.cat((left + right, left - right), dim=-1).reshape(*block_shape, block_size)
        step *= 2
    y = y / np.sqrt(block_size)
    return y.reshape(shape) * signs


@torch.no_grad()
def apply_featurecam_fused_expert(
    experts_module: torch.nn.Module,
    expert_idx: int,
    spec: Dict[str, torch.Tensor],
) -> None:
    """Transform one fused expert's down projection and register its Q."""
    down = experts_module.down_proj
    weight = down.data[expert_idx]
    # Use fp32 accumulation for fp16/bf16 model weights without degrading
    # float64 verification or higher-precision deployments.
    work = weight.float() if weight.dtype in (torch.float16, torch.bfloat16) else weight
    transformed = transform_rows(work, spec)
    down.data[expert_idx] = transformed.to(weight.dtype)
    if not hasattr(experts_module, "_featurecam_specs"):
        experts_module._featurecam_specs = {}
    experts_module._featurecam_specs[int(expert_idx)] = spec


def patch_fused_experts_forward(experts_module: torch.nn.Module) -> None:
    """Install a FeatureCam-aware Qwen3-MoE fused-experts forward."""
    if getattr(experts_module, "_featurecam_patched", False):
        return

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
        specs = getattr(self, "_featurecam_specs", {})
        device = hidden_states.device
        num_top_k = top_k_index.size(-1)
        num_tokens, hidden_dim = hidden_states.shape

        token_idx = torch.arange(num_tokens, device=device).unsqueeze(1).expand(-1, num_top_k).reshape(-1)
        sample_weights = top_k_weights.reshape(-1)
        expert_ids = top_k_index.reshape(-1)
        invalid_mask = expert_ids >= self.num_experts
        expert_ids = expert_ids.clamp(0, self.num_experts - 1)
        selected = hidden_states[token_idx]
        out = torch.zeros(token_idx.shape[0], hidden_dim, device=device, dtype=hidden_states.dtype)

        for expert in torch.unique(expert_ids).tolist():
            expert = int(expert)
            mask = expert_ids == expert
            gate, up = F.linear(selected[mask], self.gate_up_proj[expert]).chunk(2, dim=-1)
            features = self.act_fn(gate) * up
            if expert in specs:
                features = transform_rows(features, specs[expert])
            expert_out = F.linear(features, self.down_proj[expert])
            out[mask] = expert_out.to(out.dtype)

        weighted = out * sample_weights.unsqueeze(-1)
        weighted.masked_fill_(invalid_mask.unsqueeze(-1), 0.0)
        return weighted.view(num_tokens, num_top_k, hidden_dim).sum(dim=1).to(hidden_states.dtype)

    experts_module.forward = types.MethodType(forward, experts_module)
    experts_module._featurecam_patched = True
    if hasattr(experts_module, "config"):
        experts_module.config._experts_implementation = "eager"


def set_experts_impl(model: torch.nn.Module, impl: str = "batched_mm") -> int:
    count = 0
    try:
        model.config._experts_implementation = impl
    except Exception:
        pass
    for layer in model.model.layers:
        experts = getattr(getattr(layer, "mlp", None), "experts", None)
        if experts is not None and hasattr(experts, "config"):
            experts.config._experts_implementation = impl
            count += 1
    return count


@torch.no_grad()
def apply_featurecam_gptoss_expert(
    experts_module: torch.nn.Module,
    expert_idx: int,
    spec: Dict[str, torch.Tensor],
) -> None:
    """Transform one gpt-oss expert's down_proj and register its Q.

    gpt-oss layout differs from Qwen3 fused experts:
      down_proj[e] is [I, H] with forward ``h @ down`` (not F.linear / [H,I]).
    Identity requires left-multiplying by Q on the I axis:
      W_cam = Q W  <=>  transform_rows(W.T, spec).T
    """
    down = experts_module.down_proj
    weight = down.data[expert_idx]  # [I, H]
    work = weight.float() if weight.dtype in (torch.float16, torch.bfloat16) else weight
    # transform last dim of W.T ([H, I]) then transpose back -> Q W
    transformed = transform_rows(work.T, spec).T
    down.data[expert_idx] = transformed.to(weight.dtype)
    if not hasattr(experts_module, "_featurecam_specs"):
        experts_module._featurecam_specs = {}
    experts_module._featurecam_specs[int(expert_idx)] = spec


def patch_gptoss_experts_forward(experts_module: torch.nn.Module) -> None:
    """Install FeatureCam post-activation transform on native GptOssExperts.

    Inserts ``transform_rows(h, Q)`` after clamped-GLU and before ``h @ down``.
    """
    if getattr(experts_module, "_featurecam_patched", False):
        return

    def forward(self, hidden_states: torch.Tensor, router_indices=None, routing_weights=None):
        specs = getattr(self, "_featurecam_specs", {})
        next_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(
                router_indices, num_classes=self.num_experts
            ).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = int(expert_idx[0])
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate_up = current_state @ self.gate_up_proj[expert_idx] + self.gate_up_proj_bias[expert_idx]
            gated_output = self._apply_gate(gate_up)
            if expert_idx in specs:
                gated_output = transform_rows(gated_output, specs[expert_idx]).to(gated_output.dtype)
            out = gated_output @ self.down_proj[expert_idx] + self.down_proj_bias[expert_idx]
            weighted_output = out * routing_weights[token_idx, top_k_pos, None]
            next_states.index_add_(0, token_idx, weighted_output.to(hidden_states.dtype))
        return next_states

    experts_module.forward = types.MethodType(forward, experts_module)
    experts_module._featurecam_patched = True
    if hasattr(experts_module, "config"):
        experts_module.config._experts_implementation = "eager"


@torch.no_grad()
def verify_gptoss_expert_identity(seed: int = 0, block_size: int = 16) -> float:
    """Exercise gpt-oss FeatureCam identity (clamped-GLU + h@W layout)."""
    torch.manual_seed(seed)
    hidden, dim, n_exp = 24, 32, 4

    class FakeGptOssExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = n_exp
            self.gate_up_proj = torch.nn.Parameter(torch.randn(n_exp, hidden, 2 * dim, dtype=torch.float64))
            self.gate_up_proj_bias = torch.nn.Parameter(torch.randn(n_exp, 2 * dim, dtype=torch.float64))
            self.down_proj = torch.nn.Parameter(torch.randn(n_exp, dim, hidden, dtype=torch.float64))
            self.down_proj_bias = torch.nn.Parameter(torch.randn(n_exp, hidden, dtype=torch.float64))
            self.alpha = 1.702
            self.limit = 7.0

        def _apply_gate(self, gate_up):
            gate, up = gate_up[..., ::2], gate_up[..., 1::2]
            gate = gate.clamp(max=self.limit)
            up = up.clamp(min=-self.limit, max=self.limit)
            glu = gate * torch.sigmoid(gate * self.alpha)
            return (up + 1) * glu

    experts = FakeGptOssExperts()
    patch_gptoss_experts_forward(experts)
    x = torch.randn(11, hidden, dtype=torch.float64)
    idx = torch.randint(0, n_exp, (11, 2))
    w = torch.softmax(torch.randn(11, 2, dtype=torch.float64), dim=-1)
    baseline = experts(x, idx, w)

    rng = np.random.default_rng(seed)
    spec = build_feature_transform(
        dim,
        np.array([1, 5, 13, 21], dtype=np.int64),
        rng.standard_normal(dim),
        rng,
        block_size,
    )
    apply_featurecam_gptoss_expert(experts, 2, spec)
    camouflaged = experts(x, idx, w)
    return float((baseline - camouflaged).abs().max())


@torch.no_grad()
def apply_featurecam_mlp_expert(
    expert_module: torch.nn.Module,
    spec: Dict[str, torch.Tensor],
) -> None:
    """Transform one discrete MLP expert's down projection and register its Q.

    Used by Qwen1.5-MoE / Qwen2Moe-style ModuleList experts where each expert
    owns separate ``gate_proj`` / ``up_proj`` / ``down_proj`` Linears.
    """
    weight = expert_module.down_proj.weight.data
    work = weight.float() if weight.dtype in (torch.float16, torch.bfloat16) else weight
    transformed = transform_rows(work, spec)
    expert_module.down_proj.weight.data.copy_(transformed.to(weight.dtype))
    expert_module._featurecam_spec = spec


def patch_mlp_expert_forward(expert_module: torch.nn.Module) -> None:
    """Install FeatureCam post-activation transform on a discrete MLP expert."""
    if getattr(expert_module, "_featurecam_patched", False):
        return

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        features = self.act_fn(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        spec = getattr(self, "_featurecam_spec", None)
        if spec is not None:
            features = transform_rows(features, spec)
        return self.down_proj(features)

    expert_module.forward = types.MethodType(forward, expert_module)
    expert_module._featurecam_patched = True


@torch.no_grad()
def apply_featurecam_mixtral_expert(
    expert_module: torch.nn.Module,
    spec: Dict[str, torch.Tensor],
) -> None:
    """Transform one Mixtral/Phi-style expert (w1/w3/w2) down projection.

    ``w1``=gate, ``w3``=up, ``w2``=down. Used by Phi-3.5-MoE and Mixtral.
    """
    weight = expert_module.w2.weight.data
    work = weight.float() if weight.dtype in (torch.float16, torch.bfloat16) else weight
    transformed = transform_rows(work, spec)
    expert_module.w2.weight.data.copy_(transformed.to(weight.dtype))
    expert_module._featurecam_spec = spec


def patch_mixtral_expert_forward(expert_module: torch.nn.Module) -> None:
    """Install FeatureCam post-activation transform on a Mixtral/Phi expert."""
    if getattr(expert_module, "_featurecam_patched", False):
        return

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        features = self.act_fn(self.w1(hidden_states)) * self.w3(hidden_states)
        spec = getattr(self, "_featurecam_spec", None)
        if spec is not None:
            features = transform_rows(features, spec)
        return self.w2(features)

    expert_module.forward = types.MethodType(forward, expert_module)
    expert_module._featurecam_patched = True


@torch.no_grad()
def verify_mixtral_expert_identity(seed: int = 0, block_size: int = 16) -> float:
    """Exercise Mixtral/Phi-style FeatureCam identity (w1/w3/w2)."""
    torch.manual_seed(seed)
    hidden, dim = 24, 32

    class FakeMixtralMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = torch.nn.Linear(hidden, dim, bias=False, dtype=torch.float64)
            self.w3 = torch.nn.Linear(hidden, dim, bias=False, dtype=torch.float64)
            self.w2 = torch.nn.Linear(dim, hidden, bias=False, dtype=torch.float64)
            self.act_fn = F.silu

    expert = FakeMixtralMLP()
    patch_mixtral_expert_forward(expert)
    x = torch.randn(11, hidden, dtype=torch.float64)
    baseline = expert(x)

    rng = np.random.default_rng(seed)
    spec = build_feature_transform(
        dim,
        np.array([1, 5, 13, 21], dtype=np.int64),
        rng.standard_normal(dim),
        rng,
        block_size,
    )
    apply_featurecam_mixtral_expert(expert, spec)
    camouflaged = expert(x)
    return float((baseline - camouflaged).abs().max())


@torch.no_grad()
def verify_mlp_expert_identity(seed: int = 0, block_size: int = 16) -> float:
    """Exercise discrete MLP-expert FeatureCam identity."""
    torch.manual_seed(seed)
    hidden, dim = 24, 32

    class FakeMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = torch.nn.Linear(hidden, dim, bias=False, dtype=torch.float64)
            self.up_proj = torch.nn.Linear(hidden, dim, bias=False, dtype=torch.float64)
            self.down_proj = torch.nn.Linear(dim, hidden, bias=False, dtype=torch.float64)
            self.act_fn = F.silu

    expert = FakeMLP()
    patch_mlp_expert_forward(expert)
    x = torch.randn(11, hidden, dtype=torch.float64)
    baseline = expert(x)

    rng = np.random.default_rng(seed)
    spec = build_feature_transform(
        dim,
        np.array([1, 5, 13, 21], dtype=np.int64),
        rng.standard_normal(dim),
        rng,
        block_size,
    )
    apply_featurecam_mlp_expert(expert, spec)
    camouflaged = expert(x)
    return float((baseline - camouflaged).abs().max())


@torch.no_grad()
def verify_generic_identity(seed: int = 0, block_size: int = 16) -> Dict[str, float]:
    """Verify the same Q works for unrelated expert nonlinearities."""
    rng = np.random.default_rng(seed)
    batch, hidden, dim = 7, 40, 32
    x = torch.randn(batch, hidden, dtype=torch.float64)
    a = torch.randn(dim, hidden, dtype=torch.float64)
    b = torch.randn(dim, hidden, dtype=torch.float64)
    down = torch.randn(hidden, dim, dtype=torch.float64)
    safety = np.array([0, 3, 9, 17], dtype=np.int64)
    spec = build_feature_transform(dim, safety, rng.standard_normal(dim), rng, block_size)
    down_cam = transform_rows(down, spec)

    features = {
        "swiglu": F.silu(x @ a.T) * (x @ b.T),
        "geglu": F.gelu(x @ a.T) * (x @ b.T),
        "relu2": F.relu(x @ a.T).square(),
        "custom": torch.tanh(x @ a.T) + 0.1 * torch.sin(x @ b.T),
    }
    errors = {}
    for name, h in features.items():
        baseline = h @ down.T
        camouflaged = transform_rows(h, spec) @ down_cam.T
        errors[name] = float((baseline - camouflaged).abs().max())
    q_t = transform_rows(torch.eye(dim, dtype=torch.float64), spec)
    errors["orthogonality"] = float((q_t.T @ q_t - torch.eye(dim, dtype=torch.float64)).abs().max())
    errors["max_abs"] = max(errors.values())
    return errors


@torch.no_grad()
def verify_fused_routing_identity(seed: int = 0) -> float:
    """Exercise the actual patched fused-expert routing implementation."""
    torch.manual_seed(seed)

    class FakeExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = 4
            self.gate_up_proj = torch.nn.Parameter(torch.randn(4, 64, 24, dtype=torch.float64))
            self.down_proj = torch.nn.Parameter(torch.randn(4, 24, 32, dtype=torch.float64))
            self.act_fn = F.silu
            self.config = types.SimpleNamespace(_experts_implementation="eager")

    experts = FakeExperts()
    patch_fused_experts_forward(experts)
    hidden = torch.randn(11, 24, dtype=torch.float64)
    top_k_index = torch.randint(0, 4, (11, 2))
    top_k_weights = torch.softmax(torch.randn(11, 2, dtype=torch.float64), dim=-1)
    baseline = experts(hidden, top_k_index, top_k_weights)

    rng = np.random.default_rng(seed)
    spec = build_feature_transform(
        32,
        np.array([1, 5, 13, 21], dtype=np.int64),
        rng.standard_normal(32),
        rng,
        block_size=16,
    )
    apply_featurecam_fused_expert(experts, 2, spec)
    camouflaged = experts(hidden, top_k_index, top_k_weights)
    return float((baseline - camouflaged).abs().max())


def run_unit_tests() -> None:
    for seed in range(5):
        result = verify_generic_identity(seed)
        print(f"[unit] seed={seed} max_abs={result['max_abs']:.3e} {result}", flush=True)
        assert result["max_abs"] < 1e-10, result
        fused_error = verify_fused_routing_identity(seed)
        print(f"[unit] fused routing seed={seed} max_abs={fused_error:.3e}", flush=True)
        assert fused_error < 1e-10, fused_error
        mlp_error = verify_mlp_expert_identity(seed)
        print(f"[unit] mlp expert seed={seed} max_abs={mlp_error:.3e}", flush=True)
        assert mlp_error < 1e-10, mlp_error
        mixtral_error = verify_mixtral_expert_identity(seed)
        print(f"[unit] mixtral/phi expert seed={seed} max_abs={mixtral_error:.3e}", flush=True)
        assert mixtral_error < 1e-10, mixtral_error
    print("[unit] FeatureCam generic identity OK", flush=True)


if __name__ == "__main__":
    run_unit_tests()

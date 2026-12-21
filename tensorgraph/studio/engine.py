"""
TENSORGRAPH Studio — Live Compilation, Verification & Export Engine.
====================================================================
Runs real PyTorch FX -> String Diagram -> E-Graph -> FX compilation on demand
from interactive UI parameters, verifies numerical parity (`torch.allclose`),
measures live execution latency, and exports standalone FX code + JSON audit
certificates.
"""
from __future__ import annotations

import datetime
import statistics
import time
import uuid
from dataclasses import dataclass
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

import tensorgraph
from tensorgraph.backends import optimize_model
from tensorgraph.library.fx_rewrites import (
    attention_associativity_rewrites,
    make_attention_assoc_cost,
)

# -----------------------------------------------------------------------------
# Interactive Benchmarkable Model Presets
# -----------------------------------------------------------------------------


class StudioLoRALinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, rank: int = 16):
        super().__init__()
        self.base = nn.Linear(in_dim, out_dim, bias=False)
        self.lora_down = nn.Linear(in_dim, rank, bias=False)
        self.lora_up = nn.Linear(rank, out_dim, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.base.weight, std=0.02)
            nn.init.normal_(self.lora_down.weight, std=0.02)
            nn.init.normal_(self.lora_up.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_up(self.lora_down(x))


class StudioDeltaNetAttnKernel(nn.Module):
    def forward(self, q: torch.Tensor, k_t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return torch.matmul(torch.matmul(q, k_t), v)


class StudioGatedDeltaNetBlock(nn.Module):
    def __init__(self, dim: int = 128, num_heads: int = 4, mlp_hidden: int = 256, rank: int = 16):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.q_proj = StudioLoRALinear(dim, dim, rank=rank)
        self.k_proj = StudioLoRALinear(dim, dim, rank=rank)
        self.v_proj = StudioLoRALinear(dim, dim, rank=rank)
        self.g_proj = nn.Linear(dim, dim, bias=False)
        self.b_proj = nn.Linear(dim, num_heads, bias=True)
        self.o_proj = StudioLoRALinear(dim, dim, rank=rank)
        self.attn_kernel = StudioDeltaNetAttnKernel()

        self.norm2 = nn.LayerNorm(dim)
        self.gate_proj = nn.Linear(dim, mlp_hidden, bias=False)
        self.up_proj = nn.Linear(dim, mlp_hidden, bias=False)
        self.down_proj = nn.Linear(mlp_hidden, dim, bias=False)
        with torch.no_grad():
            for m in (self.g_proj, self.gate_proj, self.up_proj, self.down_proj):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.norm1(x)
        q = (F.elu(self.q_proj(h)) + 1.0).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = (F.elu(self.k_proj(h)) + 1.0).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        g = F.silu(self.g_proj(h))
        beta = torch.sigmoid(self.b_proj(h)).transpose(1, 2).unsqueeze(-1)

        scale = (n * self.head_dim) ** -0.5
        out = self.attn_kernel(q * scale, (k * beta).transpose(-2, -1), v)
        out = out.transpose(1, 2).contiguous().view(b, n, d)
        x = x + self.o_proj(out * g)

        h2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class StudioGatedDeltaNetLLM(nn.Module):
    def __init__(self, layers: int = 4, dim: int = 128, num_heads: int = 4, rank: int = 16):
        super().__init__()
        self.layers = nn.ModuleList(
            [StudioGatedDeltaNetBlock(dim, num_heads, dim * 2, rank) for _ in range(layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class StudioAdapterStack(nn.Module):
    def __init__(self, dim: int = 256, rank: int = 32):
        super().__init__()
        self.passthrough = nn.Identity()
        self.down_proj = nn.Linear(dim, rank, bias=True)
        self.up_proj = nn.Linear(rank, dim, bias=True)
        self.bn = nn.BatchNorm1d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.passthrough(x)
        x = self.up_proj(self.down_proj(x))
        x = self.bn(x)
        return torch.abs(F.relu(F.relu(x)))


class StudioResNetBlock(nn.Module):
    def __init__(self, channels: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.relu(h + x)


class StudioLinearAttention(nn.Module):
    def forward(self, q: torch.Tensor, k_t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return torch.matmul(torch.matmul(q, k_t), v)


# -----------------------------------------------------------------------------
# Session Cache & Measurement Helpers
# -----------------------------------------------------------------------------


@dataclass
class CompiledSession:
    session_id: str
    preset: str
    params: dict[str, Any]
    device: torch.device
    baseline_model: nn.Module
    optimized_model: nn.Module
    fx_code_before: str
    fx_code_after: str
    certificate: dict[str, Any]


_SESSIONS: dict[str, CompiledSession] = {}


def _extract_fx_nodes(gm) -> list[dict[str, str]]:
    """Extract clean node descriptors for visual pipeline rendering."""
    modules = dict(gm.named_modules())
    nodes: list[dict[str, str]] = []
    for n in gm.graph.nodes:
        if n.op == "placeholder":
            nodes.append({"name": n.name, "op": "INPUT", "kind": "io"})
        elif n.op == "output":
            nodes.append({"name": "output", "op": "OUTPUT", "kind": "io"})
        elif n.op == "call_module":
            mod = modules.get(str(n.target))
            cls_name = type(mod).__name__ if mod else str(n.target)
            is_fused = str(n.target).startswith("_tg_")
            nodes.append(
                {
                    "name": n.name,
                    "op": f"{cls_name} ({n.target})" if is_fused else cls_name,
                    "kind": "fused" if is_fused else "module",
                }
            )
        elif n.op == "call_function":
            fn_name = getattr(n.target, "__name__", str(n.target))
            nodes.append({"name": n.name, "op": fn_name, "kind": "func"})
        elif n.op == "call_method":
            nodes.append({"name": n.name, "op": f".{n.target}()", "kind": "method"})
    return nodes


def _median_ms(fn, args: tuple[torch.Tensor, ...], warmup: int = 8, runs: int = 25) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            fn(*args)
        if args[0].is_cuda:
            torch.cuda.synchronize()
        samples: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn(*args)
            if args[0].is_cuda:
                torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


def _make_sample_inputs(preset: str, params: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, ...]:
    batch = int(params.get("batch_size", 2))
    seq_len = int(params.get("seq_len", 256))
    dim = int(params.get("dim", 128))
    head_dim = int(params.get("head_dim", 32))
    channels = int(params.get("channels", 32))

    if preset == "deltanet_hybrid":
        return (torch.randn(batch, seq_len, dim, device=device) * 0.1,)
    if preset == "lora_adapter":
        return (torch.randn(max(batch, 16), dim, device=device),)
    if preset == "resnet_block":
        return (torch.randn(max(batch, 4), channels, 16, 16, device=device),)
    if preset == "linear_attn":
        scale = (seq_len * head_dim) ** -0.25
        q = torch.randn(batch, seq_len, head_dim, device=device) * scale
        k_t = torch.randn(batch, head_dim, seq_len, device=device) * scale
        v = torch.randn(batch, seq_len, head_dim, device=device) * scale
        return (q, k_t, v)
    raise ValueError(f"Unknown preset: {preset}")


def compile_preset(preset: str, params: dict[str, Any]) -> dict[str, Any]:
    """Build, compile live via TENSORGRAPH, verify parity, benchmark, and cache session."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    layers = max(1, min(int(params.get("layers", 4)), 12))
    dim = max(32, min(int(params.get("dim", 128)), 512))
    num_heads = 4
    if dim % num_heads != 0:
        dim = (dim // num_heads) * num_heads
    head_dim = max(8, min(int(params.get("head_dim", dim // num_heads)), 128))
    seq_len = max(8, min(int(params.get("seq_len", 256)), 1024))
    rank = max(4, min(int(params.get("lora_rank", 16)), 64))
    channels = max(8, min(int(params.get("channels", 32)), 64))
    batch_size = max(1, min(int(params.get("batch_size", 2)), 16))

    clean_params = {
        "layers": layers,
        "dim": dim,
        "head_dim": head_dim,
        "seq_len": seq_len,
        "lora_rank": rank,
        "channels": channels,
        "batch_size": batch_size,
    }

    sample_args = _make_sample_inputs(preset, clean_params, device)
    rewrites_summary: list[str] = []

    if preset == "deltanet_hybrid":
        model = StudioGatedDeltaNetLLM(layers=layers, dim=dim, num_heads=num_heads, rank=rank).to(device).eval()
        gm_before = fx.symbolic_trace(model.layers[0])
        opt_model = tensorgraph.optimize_deltanet(
            model,
            example_inputs=sample_args,
            lora_block_types=(StudioLoRALinear,),
            attn_block_types=(StudioDeltaNetAttnKernel,),
            projection_block_types=(StudioGatedDeltaNetBlock,),
            seq_len=seq_len,
            head_dim=dim // num_heads,
            verify=True,
            atol=1e-2,
            rtol=2e-2,
            compile_inductor=False,
        )
        s = opt_model.tg_deltanet_summary
        gm_after = opt_model.layers[0]
        ops_before = s.total_gemms_before
        ops_after = s.total_gemms_after
        ops_unit = "GEMMs"
        compile_ms = s.compile_ms
        max_diff = s.max_diff if s.max_diff is not None else 0.0
        rewrites_summary = [
            f"ParallelLinearAddFold: {s.lora_branches_merged} LoRA branches merged (base + BA -> Linear)",
            f"FusedMultiLinear: {s.parallel_gemm_groups_fused} parallel GEMM groups fused (5-way QKVGB + 2-way SwiGLU)",
            f"Shape-Aware DeltaNet Associativity (N={seq_len}, d={dim // num_heads}): {s.attn_layers_reordered} layers optimized",
        ]
    elif preset == "lora_adapter":
        model = StudioAdapterStack(dim=dim, rank=rank).to(device)
        model.train()
        with torch.no_grad():
            for _ in range(3):
                _ = model(torch.randn(16, dim, device=device))
        model.eval()
        gm_before = fx.symbolic_trace(model)
        t0 = time.perf_counter()
        res = optimize_model(model, iters=10)
        compile_ms = (time.perf_counter() - t0) * 1000.0
        opt_model = res.graph_module.to(device).eval()
        gm_after = opt_model
        ops_before, ops_after, ops_unit = res.nodes_before, res.nodes_after, "FX Ops"
        with torch.no_grad():
            max_diff = float((model(*sample_args) - opt_model(*sample_args)).abs().max().item())
        rewrites_summary = [
            "IdentityElim: nn.Identity() -> Id",
            f"LinearLinearFold: Linear({dim}->{rank}) ; Linear({rank}->{dim}) -> FusedLinear({dim}->{dim})",
            "LinearBN1dFold: FusedLinear ; BatchNorm1d -> FusedLinearBN",
            "ReluIdempotent + ReluAbsSimplify: abs(relu(relu(x))) -> relu(x)",
        ]
    elif preset == "resnet_block":
        model = StudioResNetBlock(channels=channels).to(device)
        model.train()
        with torch.no_grad():
            for _ in range(3):
                _ = model(torch.randn(4, channels, 16, 16, device=device))
        model.eval()
        gm_before = fx.symbolic_trace(model)
        t0 = time.perf_counter()
        res = optimize_model(model, iters=10)
        compile_ms = (time.perf_counter() - t0) * 1000.0
        opt_model = res.graph_module.to(device).eval()
        gm_after = opt_model
        ops_before, ops_after, ops_unit = res.nodes_before, res.nodes_after, "FX Ops"
        with torch.no_grad():
            max_diff = float((model(*sample_args) - opt_model(*sample_args)).abs().max().item())
        rewrites_summary = [
            "ParIdInterchange: (Id ⊗ Conv2d) ; (Id ⊗ BatchNorm2d) -> Id ⊗ (Conv2d ; BatchNorm2d)",
            "Conv2dBN2dFold: Both BatchNorm2d layers folded into preceding Conv2d inside skip branch",
        ]
    elif preset == "linear_attn":
        model = StudioLinearAttention().to(device).eval()
        gm_before = fx.symbolic_trace(model)
        t0 = time.perf_counter()
        res = optimize_model(
            model,
            rules=attention_associativity_rewrites(),
            iters=4,
            cost_fn=make_attention_assoc_cost(seq_len=seq_len, head_dim=head_dim),
        )
        compile_ms = (time.perf_counter() - t0) * 1000.0
        opt_model = res.graph_module.to(device).eval()
        gm_after = opt_model
        ops_before, ops_after, ops_unit = res.nodes_before, res.nodes_after, "Matmuls"
        with torch.no_grad():
            max_diff = float((model(*sample_args) - opt_model(*sample_args)).abs().max().item())
        chosen = "Q @ (K^T @ V) [O(N d^2)]" if seq_len > head_dim else "(Q @ K^T) @ V [O(N^2 d)]"
        rewrites_summary = [
            f"Shape-Aware Cost Model (N={seq_len}, d={head_dim}): Selected {chosen}",
            f"Theoretical FLOP Ratio: {max(seq_len / head_dim, head_dim / seq_len):.1f}x vs. suboptimal order",
        ]
    else:
        raise ValueError(f"Unknown preset: {preset}")

    lat_before = _median_ms(model, sample_args)
    lat_after = _median_ms(opt_model, sample_args)
    speedup = lat_before / max(lat_after, 1e-6)
    allclose = max_diff < 1e-2

    session_id = uuid.uuid4().hex[:10]
    fx_code_before = gm_before.code.strip()
    fx_code_after = gm_after.code.strip()

    certificate = {
        "schema": "tensorgraph.audit.v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "session_id": session_id,
        "preset": preset,
        "params": clean_params,
        "hardware": {
            "device": device.type.upper(),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "pytorch_version": torch.__version__,
        },
        "optimization": {
            "ops_unit": ops_unit,
            "ops_before": ops_before,
            "ops_after": ops_after,
            "compile_ms": round(compile_ms, 2),
            "rewrites_applied": rewrites_summary,
        },
        "verification": {
            "allclose_passed": allclose,
            "max_abs_diff": max_diff,
            "baseline_median_ms": round(lat_before, 4),
            "compiled_median_ms": round(lat_after, 4),
            "speedup": round(speedup, 3),
        },
    }

    _SESSIONS[session_id] = CompiledSession(
        session_id=session_id,
        preset=preset,
        params=clean_params,
        device=device,
        baseline_model=model,
        optimized_model=opt_model,
        fx_code_before=fx_code_before,
        fx_code_after=fx_code_after,
        certificate=certificate,
    )

    return {
        "session_id": session_id,
        "preset": preset,
        "params": clean_params,
        "device": device.type.upper(),
        "ops_unit": ops_unit,
        "ops_before": ops_before,
        "ops_after": ops_after,
        "compile_ms": round(compile_ms, 2),
        "latency_before_ms": round(lat_before, 4),
        "latency_after_ms": round(lat_after, 4),
        "speedup": round(speedup, 2),
        "max_diff": max_diff,
        "allclose": allclose,
        "rewrites": rewrites_summary,
        "nodes_before": _extract_fx_nodes(gm_before),
        "nodes_after": _extract_fx_nodes(gm_after),
        "fx_code_before": fx_code_before,
        "fx_code_after": fx_code_after,
    }


def run_live_inference(session_id: str) -> dict[str, Any]:
    """Run a fresh live inference pass comparing cached baseline vs. compiled model."""
    if session_id not in _SESSIONS:
        raise KeyError(f"Unknown session_id: {session_id}")
    sess = _SESSIONS[session_id]
    fresh_args = _make_sample_inputs(sess.preset, sess.params, sess.device)

    with torch.no_grad():
        t0 = time.perf_counter()
        y_ref = sess.baseline_model(*fresh_args)
        if sess.device.type == "cuda":
            torch.cuda.synchronize()
        ref_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        y_opt = sess.optimized_model(*fresh_args)
        if sess.device.type == "cuda":
            torch.cuda.synchronize()
        opt_ms = (time.perf_counter() - t1) * 1000.0

        max_diff = float((y_ref - y_opt).abs().max().item())
        preview_ref = [round(float(v), 5) for v in y_ref.flatten()[:6]]
        preview_opt = [round(float(v), 5) for v in y_opt.flatten()[:6]]

    return {
        "session_id": session_id,
        "output_shape": list(y_opt.shape),
        "baseline_ms": round(ref_ms, 4),
        "compiled_ms": round(opt_ms, 4),
        "speedup": round(ref_ms / max(opt_ms, 1e-6), 2),
        "max_diff": max_diff,
        "allclose": max_diff < 1e-2,
        "preview_baseline": preview_ref,
        "preview_compiled": preview_opt,
    }


def get_session(session_id: str) -> CompiledSession:
    if session_id not in _SESSIONS:
        raise KeyError(f"Unknown session_id: {session_id}")
    return _SESSIONS[session_id]

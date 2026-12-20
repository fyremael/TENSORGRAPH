"""
TENSORGRAPH Commercial Proof Benchmark: Head-to-Head vs. Stock torch.compile(Inductor)
======================================================================================
Runs 3 real multi-layer production workloads on NVIDIA CUDA GPU (Colab Tesla T4),
comparing 4 baselines:
  1. PyTorch Eager
  2. Stock torch.compile(model) [PyTorch Inductor]
  3. TENSORGRAPH (optimize_module_blocks)
  4. TENSORGRAPH -> torch.compile(Inductor)

Measures median GPU latency (torch.cuda.Event), peak VRAM allocated (MB),
speedup vs. Eager, speedup vs. Stock Inductor, and exact numerical parity.
"""
from __future__ import annotations

import os
import statistics
import subprocess
import sys
import time

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

subprocess.check_call(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "--no-deps",
        "--force-reinstall",
        "git+https://github.com/fyremael/TENSORGRAPH.git",
    ]
)

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensorgraph.backends import optimize_module_blocks
from tensorgraph.library.fx_rewrites import (
    attention_associativity_rewrites,
    make_attention_assoc_cost,
)


def bench_cuda(fn, args, warmup: int = 15, runs: int = 50) -> tuple[float, float]:
    """Return (median_ms, peak_vram_mb) using torch.cuda.Event and memory stats."""
    with torch.no_grad():
        for _ in range(warmup):
            fn(*args)
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        samples = []
        for _ in range(runs):
            start.record()
            fn(*args)
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end))
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    return statistics.median(samples), peak_mb


# -----------------------------------------------------------------------------
# Workload A: 12-Layer LoRA-Adapted SwiGLU Transformer MLP Backbone
# -----------------------------------------------------------------------------


class LoRALinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, rank: int = 64):
        super().__init__()
        self.base = nn.Linear(in_dim, out_dim, bias=True)
        self.lora_down = nn.Linear(in_dim, rank, bias=False)
        self.lora_up = nn.Linear(rank, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_up(self.lora_down(x))


class LoRASwiGLUBlock(nn.Module):
    def __init__(self, dim: int = 1024, hidden: int = 2048, rank: int = 64):
        super().__init__()
        self.gate = LoRALinear(dim, hidden, rank=rank)
        self.up = LoRALinear(dim, hidden, rank=rank)
        self.down = LoRALinear(hidden, dim, rank=rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.down(F.silu(self.gate(x)) * self.up(x))


class DeepLoRATransformerMLP(nn.Module):
    def __init__(self, layers: int = 12, dim: int = 1024, hidden: int = 2048, rank: int = 64):
        super().__init__()
        self.layers = nn.ModuleList([LoRASwiGLUBlock(dim, hidden, rank) for _ in range(layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


# -----------------------------------------------------------------------------
# Workload B: 8-Layer Long-Context Linear Attention Stack (N=4096, d=64)
# -----------------------------------------------------------------------------


class LinearAttnLayer(nn.Module):
    def forward(self, q: torch.Tensor, k_t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return torch.matmul(torch.matmul(q, k_t), v)


class DeepLinearAttnStack(nn.Module):
    def __init__(self, layers: int = 8):
        super().__init__()
        self.layers = nn.ModuleList([LinearAttnLayer() for _ in range(layers)])

    def forward(self, q: torch.Tensor, k_t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        h = q
        for layer in self.layers:
            h = layer(h, k_t, v)
        return h


# -----------------------------------------------------------------------------
# Workload C: 12-Block Deep ResNet Vision Backbone
# -----------------------------------------------------------------------------


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.relu(h + x)


class DeepResNetBackbone(nn.Module):
    def __init__(self, blocks: int = 12, channels: int = 64):
        super().__init__()
        self.blocks = nn.ModuleList([ResidualConvBlock(channels) for _ in range(blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x


def run_4way(name: str, eager_model: nn.Module, tg_model: nn.Module, args, compile_ms: float, ops_str: str):
    inductor_model = torch.compile(eager_model, mode="default")
    tg_inductor_model = torch.compile(tg_model, mode="default")

    with torch.no_grad():
        y_eager = eager_model(*args)
        y_tg = tg_model(*args)
        y_tgi = tg_inductor_model(*args)
        diff_tg = (y_eager - y_tg).abs().max().item()
        diff_tgi = (y_eager - y_tgi).abs().max().item()

    ms_eager, vram_eager = bench_cuda(eager_model, args)
    ms_ind, vram_ind = bench_cuda(inductor_model, args)
    ms_tg, vram_tg = bench_cuda(tg_model, args)
    ms_tgi, vram_tgi = bench_cuda(tg_inductor_model, args)

    print(f"\n--- {name} ---")
    print(f"  TENSORGRAPH Rewrite : {ops_str}  (AOT compile time: {compile_ms:.1f} ms)")
    print(f"  1. PyTorch Eager                 : {ms_eager:>7.3f} ms | Peak VRAM: {vram_eager:>7.1f} MB")
    print(f"  2. Stock torch.compile(Inductor) : {ms_ind:>7.3f} ms | Peak VRAM: {vram_ind:>7.1f} MB | vs Eager: {ms_eager/ms_ind:.2f}x")
    print(f"  3. TENSORGRAPH (Eager)           : {ms_tg:>7.3f} ms | Peak VRAM: {vram_tg:>7.1f} MB | vs Eager: {ms_eager/ms_tg:.2f}x | Diff: {diff_tg:.2e}")
    print(f"  4. TENSORGRAPH + Inductor        : {ms_tgi:>7.3f} ms | Peak VRAM: {vram_tgi:>7.1f} MB | vs Eager: {ms_eager/ms_tgi:.2f}x | vs Stock Inductor: {ms_ind/ms_tgi:.2f}x | Diff: {diff_tgi:.2e}")


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

    print("=" * 100)
    print("  TENSORGRAPH COMMERCIAL PROOF BENCHMARK: HEAD-TO-HEAD VS STOCK torch.compile(INDUCTOR)")
    print(f"  Hardware: {gpu_name} ({vram_gb:.2f} GB VRAM) | PyTorch {torch.__version__} | Dtype: FP16")
    print("=" * 100)

    # Workload A: 12-Layer LoRA-Adapted SwiGLU Transformer Stack (36 LoRA branches)
    torch.manual_seed(100)
    m_lora = DeepLoRATransformerMLP(layers=12, dim=1024, hidden=2048, rank=64).to(device=device, dtype=torch.float16).eval()
    x_lora = torch.randn(16, 64, 1024, device=device, dtype=torch.float16)
    t0 = time.perf_counter()
    tg_lora, r_lora = optimize_module_blocks(m_lora, block_types=(LoRALinear,), iters=12)
    c_lora_ms = (time.perf_counter() - t0) * 1000.0
    tg_lora = tg_lora.to(device=device, dtype=torch.float16).eval()
    ops_lora = f"{sum(r.nodes_before for r in r_lora)} -> {sum(r.nodes_after for r in r_lora)} ops across {len(r_lora)} LoRA branches"
    run_4way("WORKLOAD A: 12-Layer LoRA SwiGLU Transformer (Batch=16, Seq=64, Dim=1024, Rank=64)", m_lora, tg_lora, (x_lora,), c_lora_ms, ops_lora)

    # Workload B: 8-Layer Long-Context Linear Attention (N=4096, d=64)
    torch.manual_seed(200)
    seq_len, head_dim = 4096, 64
    m_attn = DeepLinearAttnStack(layers=8).to(device=device, dtype=torch.float16).eval()
    # Normalize variance so 8 chained matmuls stay well inside FP16 range (no overflow)
    scale = (seq_len * head_dim) ** -0.25
    q = torch.randn(2, seq_len, head_dim, device=device, dtype=torch.float16) * scale
    k_t = torch.randn(2, head_dim, seq_len, device=device, dtype=torch.float16) * scale
    v = torch.randn(2, seq_len, head_dim, device=device, dtype=torch.float16) * scale
    t0 = time.perf_counter()
    tg_attn, r_attn = optimize_module_blocks(
        m_attn,
        block_types=(LinearAttnLayer,),
        rules=attention_associativity_rewrites(),
        iters=4,
        cost_fn=make_attention_assoc_cost(seq_len=seq_len, head_dim=head_dim),
    )
    c_attn_ms = (time.perf_counter() - t0) * 1000.0
    tg_attn = tg_attn.to(device=device, dtype=torch.float16).eval()
    run_4way("WORKLOAD B: 8-Layer Long-Context Linear Attention (Batch=2, Seq=4096, d=64)", m_attn, tg_attn, (q, k_t, v), c_attn_ms, f"O(N^2 d) -> O(N d^2) across {len(r_attn)} layers")

    # Workload C: 12-Block Deep ResNet Vision Backbone (24 BatchNorm2d folds inside skip branches)
    torch.manual_seed(300)
    m_res = DeepResNetBackbone(blocks=12, channels=64).to(device=device, dtype=torch.float32)
    m_res.train()
    for _ in range(3):
        _ = m_res(torch.randn(8, 64, 32, 32, device=device))
    m_res.eval()
    m_res = m_res.half()
    x_res = torch.randn(16, 64, 32, 32, device=device, dtype=torch.float16)
    t0 = time.perf_counter()
    tg_res, r_res = optimize_module_blocks(m_res, block_types=(ResidualConvBlock,), iters=10)
    c_res_ms = (time.perf_counter() - t0) * 1000.0
    tg_res = tg_res.to(device=device, dtype=torch.float16).eval()
    ops_res = f"{sum(r.nodes_before for r in r_res)} -> {sum(r.nodes_after for r in r_res)} ops ({sum(r.nodes_before - r.nodes_after for r in r_res)} BatchNorm2d folded)"
    run_4way("WORKLOAD C: 12-Block Deep ResNet Vision Backbone (Batch=16, 64ch, 32x32)", m_res, tg_res, (x_res,), c_res_ms, ops_res)

    print("\n" + "=" * 100)
    print("  COMMERCIAL PROOF BENCHMARK COMPLETE")
    print("=" * 100)


if __name__ == "__main__":
    main()

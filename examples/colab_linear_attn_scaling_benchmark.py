"""
TENSORGRAPH Flagship "Beat-Inductor" Context Scaling Benchmark (1K -> 32K).
===========================================================================
Benchmarks a FULL 8-Layer Hybrid Linear-Attention + SwiGLU Transformer
(LayerNorm + Q/K/V/O projections + ELU+1 kernelized Linear Attention + SwiGLU MLP)
across context lengths [1024, 2048, 4096, 8192, 16384, 32768] on NVIDIA CUDA GPU.

Compares Stock `torch.compile(model)` (Inductor) vs. 1-line:
    tensorgraph.optimize(model, example_inputs=x, block_types=(LinearAttnKernel,), compile_inductor=True)
"""
from __future__ import annotations

import gc
import os
import statistics
import subprocess
import sys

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

import tensorgraph


def bench_cuda(fn, x: torch.Tensor, warmup: int = 5, runs: int = 20) -> tuple[float, float]:
    with torch.no_grad():
        for _ in range(warmup):
            fn(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        samples = []
        for _ in range(runs):
            start.record()
            fn(x)
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end))
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    return statistics.median(samples), peak_mb


class LinearAttnKernel(nn.Module):
    """Natural mathematical formulation: (phi(Q) @ phi(K)^T) @ V."""

    def forward(self, q: torch.Tensor, k_t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return torch.matmul(torch.matmul(q, k_t), v)


class HybridLinearAttnBlock(nn.Module):
    def __init__(self, dim: int = 512, num_heads: int = 8, mlp_hidden: int = 1024):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.attn_kernel = LinearAttnKernel()

        self.norm2 = nn.LayerNorm(dim)
        self.gate_proj = nn.Linear(dim, mlp_hidden, bias=False)
        self.up_proj = nn.Linear(dim, mlp_hidden, bias=False)
        self.down_proj = nn.Linear(mlp_hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.norm1(x)
        q = (F.elu(self.q_proj(h)) + 1.0).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = (F.elu(self.k_proj(h)) + 1.0).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

        scale = (n * self.head_dim) ** -0.5
        attn_out = self.attn_kernel(q * scale, k.transpose(-2, -1), v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, n, d)
        x = x + self.o_proj(attn_out)

        h2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class HybridLinearAttnLLM(nn.Module):
    def __init__(self, layers: int = 8, dim: int = 512, num_heads: int = 8, mlp_hidden: int = 1024):
        super().__init__()
        self.layers = nn.ModuleList(
            [HybridLinearAttnBlock(dim, num_heads, mlp_hidden) for _ in range(layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

    print("=" * 108)
    print("  TENSORGRAPH FLAGSHIP 1K -> 32K CONTEXT SCALING BENCHMARK (FULL 8-LAYER HYBRID LLM, FP16)")
    print(f"  Hardware: {gpu_name} ({vram_gb:.2f} GB VRAM) | PyTorch {torch.__version__} | Batch=2, Dim=512, Heads=8")
    print("=" * 108)
    print(
        f"{'SeqLen':>8} | {'Stock Inductor':>15} | {'Ind. VRAM':>10} | "
        f"{'TG + Inductor':>15} | {'TG VRAM':>10} | {'Speedup':>12} | {'TG Throughput':>14}"
    )
    print("-" * 108)

    torch.manual_seed(42)
    base_model = HybridLinearAttnLLM(layers=8, dim=512, num_heads=8, mlp_hidden=1024).to(
        device=device, dtype=torch.float16
    ).eval()

    for seq_len in [1024, 2048, 4096, 8192, 16384, 32768]:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

        x = torch.randn(2, seq_len, 512, device=device, dtype=torch.float16) * 0.1
        tokens = 2 * seq_len

        # 1. Stock torch.compile(Inductor)
        try:
            ind_model = torch.compile(base_model, mode="default")
            ms_ind, vr_ind = bench_cuda(ind_model, x, warmup=3, runs=12)
            ind_str = f"{ms_ind:>11.2f} ms"
            vr_ind_str = f"{vr_ind:>7.0f} MB"
            del ind_model
        except torch.cuda.OutOfMemoryError:
            ms_ind, vr_ind = float("inf"), float("inf")
            ind_str = "   CUDA OOM!   "
            vr_ind_str = "   OOM!   "
        gc.collect()
        torch.cuda.empty_cache()

        # 2. One-Line tensorgraph.optimize(..., compile_inductor=True)
        tg_model = tensorgraph.optimize(
            base_model,
            example_inputs=x,
            block_types=(LinearAttnKernel,),
            seq_len=seq_len,
            head_dim=64,
            verify=False,
            compile_inductor=True,
        )
        ms_tg, vr_tg = bench_cuda(tg_model, x, warmup=3, runs=12)
        tg_str = f"{ms_tg:>11.2f} ms"
        vr_tg_str = f"{vr_tg:>7.0f} MB"
        tok_s = tokens / (ms_tg / 1000.0)
        spd_str = f"{ms_ind / ms_tg:>10.2f}x" if ms_ind < float("inf") else "OOM->RUNNABLE"

        print(
            f"{seq_len:>8} | {ind_str:>15} | {vr_ind_str:>10} | "
            f"{tg_str:>15} | {vr_tg_str:>10} | {spd_str:>12} | {tok_s:>10.0f} tok/s"
        )

        del tg_model, x
        gc.collect()
        torch.cuda.empty_cache()

    print("=" * 108)
    print("  1K -> 32K FULL HYBRID LLM SCALING BENCHMARK COMPLETE")
    print("=" * 108)


if __name__ == "__main__":
    main()

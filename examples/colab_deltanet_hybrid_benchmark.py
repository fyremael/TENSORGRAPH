"""
TENSORGRAPH Gated DeltaNet / GLA Hybrid LLM GPU Benchmark (Colab Tesla T4).
===========================================================================
Benchmarks a FULL 12-Layer LoRA-Adapted Gated DeltaNet + SwiGLU Hybrid LLM
(Qwen3-Next / Kimi-Linear layer anatomy: LayerNorm + 5-way Q/K/V/Gate/Beta
projections with LoRA + beta-gated DeltaNet contraction + output gate + SwiGLU MLP)
across context lengths [1024, 2048, 4096, 8192, 16384, 32768] in FP16.

Demonstrates full triple-synergy compilation via 1 call (`tensorgraph.optimize_deltanet`):
  1. 48 LoRA residual branches merged (base + BA -> MergedLinear)
  2. 24 parallel GEMM groups fused (12x 5-way QKVGB + 12x 2-way SwiGLU)
  3. 12 DeltaNet attention layers re-associated O(N^2 d) -> O(N d^2)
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


def bench_cuda(fn, x: torch.Tensor, warmup: int = 4, runs: int = 15) -> tuple[float, float]:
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


class LoRALinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, rank: int = 32):
        super().__init__()
        self.base = nn.Linear(in_dim, out_dim, bias=False)
        self.lora_down = nn.Linear(in_dim, rank, bias=False)
        self.lora_up = nn.Linear(rank, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_up(self.lora_down(x))


class DeltaNetAttnKernel(nn.Module):
    def forward(self, q: torch.Tensor, k_t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return torch.matmul(torch.matmul(q, k_t), v)


class GatedDeltaNetBlock(nn.Module):
    def __init__(self, dim: int = 512, num_heads: int = 8, mlp_hidden: int = 1024, rank: int = 32):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.q_proj = LoRALinear(dim, dim, rank=rank)
        self.k_proj = LoRALinear(dim, dim, rank=rank)
        self.v_proj = LoRALinear(dim, dim, rank=rank)
        self.g_proj = nn.Linear(dim, dim, bias=False)
        self.b_proj = nn.Linear(dim, num_heads, bias=True)
        self.o_proj = LoRALinear(dim, dim, rank=rank)
        self.attn_kernel = DeltaNetAttnKernel()

        self.norm2 = nn.LayerNorm(dim)
        self.gate_proj = nn.Linear(dim, mlp_hidden, bias=False)
        self.up_proj = nn.Linear(dim, mlp_hidden, bias=False)
        self.down_proj = nn.Linear(mlp_hidden, dim, bias=False)

        # Standard Transformer residual init so activations stay O(1) across 12 FP16 layers
        with torch.no_grad():
            for m in (self.g_proj, self.gate_proj, self.up_proj, self.down_proj):
                nn.init.normal_(m.weight, std=0.02)
            for lora in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
                nn.init.normal_(lora.base.weight, std=0.02)
                nn.init.normal_(lora.lora_down.weight, std=0.02)
                nn.init.normal_(lora.lora_up.weight, std=0.02)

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


class GatedDeltaNetLLM(nn.Module):
    def __init__(self, layers: int = 12, dim: int = 512, num_heads: int = 8, mlp_hidden: int = 1024, rank: int = 32):
        super().__init__()
        self.layers = nn.ModuleList(
            [GatedDeltaNetBlock(dim, num_heads, mlp_hidden, rank) for _ in range(layers)]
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

    print("=" * 112)
    print("  TENSORGRAPH 12-LAYER LoRA GATED DELTANET HYBRID LLM BENCHMARK (TRIPLE SYNERGY, 1K -> 32K, FP16)")
    print(f"  Hardware: {gpu_name} ({vram_gb:.2f} GB VRAM) | PyTorch {torch.__version__} | Batch=2, Dim=512, Heads=8, Rank=32")
    print("=" * 112)

    torch.manual_seed(77)
    base_model = GatedDeltaNetLLM(layers=12, dim=512, num_heads=8, mlp_hidden=1024, rank=32).to(
        device=device, dtype=torch.float16
    ).eval()

    # Verify exact FP32 mathematical parity across all 12 layers first, then run FP16 GPU sweep
    x_val_fp32 = torch.randn(2, 1024, 512, device=device, dtype=torch.float32) * 0.05
    opt_fp32 = tensorgraph.optimize_deltanet(
        base_model.float(),
        example_inputs=x_val_fp32,
        lora_block_types=(LoRALinear,),
        attn_block_types=(DeltaNetAttnKernel,),
        projection_block_types=(GatedDeltaNetBlock,),
        seq_len=1024,
        head_dim=64,
        verify=True,
        atol=1e-3,
        rtol=1e-2,
        compile_inductor=False,
    )
    fp32_diff = opt_fp32.tg_deltanet_summary.max_diff
    del opt_fp32, x_val_fp32
    gc.collect()
    torch.cuda.empty_cache()

    base_model = base_model.half().eval()
    x_val = torch.randn(2, 1024, 512, device=device, dtype=torch.float16) * 0.05
    opt_eager = tensorgraph.optimize_deltanet(
        base_model,
        example_inputs=x_val,
        lora_block_types=(LoRALinear,),
        attn_block_types=(DeltaNetAttnKernel,),
        projection_block_types=(GatedDeltaNetBlock,),
        seq_len=1024,
        head_dim=64,
        verify=True,
        atol=0.25,
        rtol=0.15,
        compile_inductor=False,
    )
    s = opt_eager.tg_deltanet_summary
    print(
        f"  Triple Synergy Summary: {s.lora_branches_merged} LoRAs merged | "
        f"{s.parallel_gemm_groups_fused} parallel GEMM groups fused (5-way QKVGB + 2-way SwiGLU) | "
        f"{s.attn_layers_reordered} DeltaNet layers reordered"
    )
    print(
        f"  Total Linear/GEMM Ops : {s.total_gemms_before} -> {s.total_gemms_after} "
        f"(-{(1 - s.total_gemms_after / s.total_gemms_before) * 100:.0f}%) | "
        f"AOT Compile: {s.compile_ms:.0f} ms | Verified 12-Layer Diff: FP32={fp32_diff:.2e}, FP16={s.max_diff:.2e}"
    )
    print("-" * 112)
    print(
        f"{'SeqLen':>8} | {'Stock Inductor':>15} | {'Ind. VRAM':>10} | "
        f"{'TG + Inductor':>15} | {'TG VRAM':>10} | {'Speedup':>13} | {'TG Throughput':>14}"
    )
    print("-" * 112)

    del x_val
    gc.collect()
    torch.cuda.empty_cache()

    for seq_len in [1024, 2048, 4096, 8192, 16384, 32768]:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

        x = torch.randn(2, seq_len, 512, device=device, dtype=torch.float16) * 0.05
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

        # 2. TENSORGRAPH-compiled DeltaNet + Inductor
        tg_ind = torch.compile(opt_eager, mode="default")
        ms_tg, vr_tg = bench_cuda(tg_ind, x, warmup=3, runs=12)
        tg_str = f"{ms_tg:>11.2f} ms"
        vr_tg_str = f"{vr_tg:>7.0f} MB"
        tok_s = tokens / (ms_tg / 1000.0)
        spd_str = f"{ms_ind / ms_tg:>11.2f}x" if ms_ind < float("inf") else "OOM->RUNNABLE"

        print(
            f"{seq_len:>8} | {ind_str:>15} | {vr_ind_str:>10} | "
            f"{tg_str:>15} | {vr_tg_str:>10} | {spd_str:>13} | {tok_s:>10.0f} tok/s"
        )

        del tg_ind, x
        gc.collect()
        torch.cuda.empty_cache()

    print("=" * 112)
    print("  12-LAYER LoRA GATED DELTANET HYBRID BENCHMARK COMPLETE")
    print("=" * 112)


if __name__ == "__main__":
    main()

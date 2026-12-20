"""
TENSORGRAPH Scaled Production Benchmark (Google Colab A100 / L4 / T4 GPU).
==========================================================================
Head-to-head comparison of PyTorch Eager, Stock torch.compile(Inductor),
TENSORGRAPH, and TENSORGRAPH + Inductor on 3 real production-scale workloads:

  1. Real Pretrained HuggingFace LLM (OPT-1.3B on A100/L4, OPT-350M on T4)
     with 96 LoRA adapters across all 24 layers (384 -> 96 ops folded).
  2. Real Full 50-Layer torchvision ResNet-50 (25.6M params, 16 Bottleneck
     residual blocks, batch=32 x 224x224 FP16).
  3. 16K-Context Linear Attention (Batch=4, Seq=16384, d=64, FP16) proving
     quadratic OOM/VRAM wall elimination.
"""
from __future__ import annotations

import gc
import os
import statistics
import subprocess
import sys
import time

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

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
import torchvision.models as tv_models
from torchvision.models.resnet import Bottleneck
from transformers import AutoModelForCausalLM

from tensorgraph.backends import optimize_module_blocks
from tensorgraph.library.fx_rewrites import (
    attention_associativity_rewrites,
    make_attention_assoc_cost,
)


def bench_cuda(fn, args, warmup: int = 10, runs: int = 30) -> tuple[float, float]:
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


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 64):
        super().__init__()
        self.base = base
        self.lora_down = nn.Linear(
            base.in_features, rank, bias=False, device=base.weight.device, dtype=base.weight.dtype
        )
        self.lora_up = nn.Linear(
            rank, base.out_features, bias=False, device=base.weight.device, dtype=base.weight.dtype
        )
        with torch.no_grad():
            nn.init.normal_(self.lora_down.weight, std=0.02)
            nn.init.normal_(self.lora_up.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_up(self.lora_down(x))


def inject_opt_loras(model: nn.Module, rank: int = 64) -> int:
    count = 0
    for layer in model.model.decoder.layers:
        attn = layer.self_attn
        for proj_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            orig = getattr(attn, proj_name)
            if isinstance(orig, nn.Linear):
                setattr(attn, proj_name, LoRALinear(orig, rank=rank))
                count += 1
    return count


class OPTForwardWrapper(nn.Module):
    """Returns logits tensor directly for clean torch.compile & timing."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, use_cache=False).logits


class LinearAttnLayer(nn.Module):
    def forward(self, q: torch.Tensor, k_t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return torch.matmul(torch.matmul(q, k_t), v)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

    print("=" * 102)
    print("  TENSORGRAPH SCALED PRODUCTION BENCHMARK (PRETRAINED LLM + RESNET-50 + 16K CONTEXT)")
    print(f"  Hardware: {gpu_name} ({vram_gb:.2f} GB VRAM) | PyTorch {torch.__version__} | Dtype: FP16")
    print("=" * 102)

    # -------------------------------------------------------------------------
    # WORKLOAD 1: Real Pretrained HuggingFace OPT + 96 LoRA Adapters
    # -------------------------------------------------------------------------
    model_id = "facebook/opt-1.3b" if vram_gb >= 22.0 else "facebook/opt-350m"
    print(f"\n--- [1] PRETRAINED {model_id} + 96 LoRA ADAPTERS (Batch=8, Seq=256, FP16) ---")
    torch.manual_seed(1)
    base_llm = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).to(device).eval()
    n_loras = inject_opt_loras(base_llm, rank=64)
    eager_llm = OPTForwardWrapper(base_llm).eval()

    input_ids = torch.randint(10, 10000, (8, 256), device=device)
    tokens_per_pass = 8 * 256

    t0 = time.perf_counter()
    tg_base, r_llm = optimize_module_blocks(base_llm, block_types=(LoRALinear,), iters=12)
    c_llm_ms = (time.perf_counter() - t0) * 1000.0
    tg_llm = OPTForwardWrapper(tg_base.to(device=device, dtype=torch.float16)).eval()

    ind_llm = torch.compile(eager_llm, mode="default")
    tgi_llm = torch.compile(tg_llm, mode="default")

    with torch.no_grad():
        y_ref = eager_llm(input_ids)
        y_tg = tg_llm(input_ids)
        diff_llm = (y_ref - y_tg).abs().max().item()

    ms_e, vr_e = bench_cuda(eager_llm, (input_ids,), warmup=5, runs=20)
    ms_i, vr_i = bench_cuda(ind_llm, (input_ids,), warmup=5, runs=20)
    ms_t, vr_t = bench_cuda(tg_llm, (input_ids,), warmup=5, runs=20)
    ms_ti, vr_ti = bench_cuda(tgi_llm, (input_ids,), warmup=5, runs=20)

    print(f"  TENSORGRAPH Rewrite : {sum(r.nodes_before for r in r_llm)} -> {sum(r.nodes_after for r in r_llm)} ops across {n_loras} LoRA adapters (AOT compile: {c_llm_ms:.0f} ms)")
    print(f"  1. PyTorch Eager                 : {ms_e:>7.2f} ms | {tokens_per_pass/(ms_e/1000):>9.0f} tok/s | Peak VRAM: {vr_e:>7.1f} MB")
    print(f"  2. Stock torch.compile(Inductor) : {ms_i:>7.2f} ms | {tokens_per_pass/(ms_i/1000):>9.0f} tok/s | Peak VRAM: {vr_i:>7.1f} MB | vs Eager: {ms_e/ms_i:.2f}x")
    print(f"  3. TENSORGRAPH (Eager)           : {ms_t:>7.2f} ms | {tokens_per_pass/(ms_t/1000):>9.0f} tok/s | Peak VRAM: {vr_t:>7.1f} MB | vs Eager: {ms_e/ms_t:.2f}x | Diff: {diff_llm:.2e}")
    print(f"  4. TENSORGRAPH + Inductor        : {ms_ti:>7.2f} ms | {tokens_per_pass/(ms_ti/1000):>9.0f} tok/s | Peak VRAM: {vr_ti:>7.1f} MB | vs Eager: {ms_e/ms_ti:.2f}x | vs Stock Inductor: {ms_i/ms_ti:.2f}x")

    del base_llm, eager_llm, tg_base, tg_llm, ind_llm, tgi_llm, y_ref, y_tg
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # WORKLOAD 2: Full 50-Layer torchvision ResNet-50 (25.6M params, 224x224)
    # -------------------------------------------------------------------------
    print("\n--- [2] FULL 50-LAYER RESNET-50 (25.6M Params, Batch=32, 3x224x224, FP16) ---")
    torch.manual_seed(2)
    resnet = tv_models.resnet50(weights=None).to(device)
    resnet.train()
    with torch.no_grad():
        for _ in range(2):
            _ = resnet(torch.randn(8, 3, 224, 224, device=device))
    resnet.eval().half()

    imgs = torch.randn(32, 3, 224, 224, device=device, dtype=torch.float16)

    t0 = time.perf_counter()
    tg_resnet, r_res = optimize_module_blocks(resnet, block_types=(Bottleneck,), iters=10)
    c_res_ms = (time.perf_counter() - t0) * 1000.0
    tg_resnet = tg_resnet.to(device=device, dtype=torch.float16).eval()

    ind_res = torch.compile(resnet, mode="default")
    tgi_res = torch.compile(tg_resnet, mode="default")

    with torch.no_grad():
        y_r = resnet(imgs)
        y_tr = tg_resnet(imgs)
        diff_res = (y_r - y_tr).abs().max().item()
        top1_match = (y_r.argmax(dim=-1) == y_tr.argmax(dim=-1)).float().mean().item() * 100.0

    ms_e, vr_e = bench_cuda(resnet, (imgs,), warmup=8, runs=30)
    ms_i, vr_i = bench_cuda(ind_res, (imgs,), warmup=8, runs=30)
    ms_t, vr_t = bench_cuda(tg_resnet, (imgs,), warmup=8, runs=30)
    ms_ti, vr_ti = bench_cuda(tgi_res, (imgs,), warmup=8, runs=30)

    print(f"  TENSORGRAPH Rewrite : {sum(r.nodes_before for r in r_res)} -> {sum(r.nodes_after for r in r_res)} ops across {len(r_res)} Bottleneck blocks (AOT compile: {c_res_ms:.0f} ms)")
    print(f"  1. PyTorch Eager                 : {ms_e:>7.2f} ms | {32/(ms_e/1000):>8.0f} img/s | Peak VRAM: {vr_e:>7.1f} MB")
    print(f"  2. Stock torch.compile(Inductor) : {ms_i:>7.2f} ms | {32/(ms_i/1000):>8.0f} img/s | Peak VRAM: {vr_i:>7.1f} MB | vs Eager: {ms_e/ms_i:.2f}x")
    print(f"  3. TENSORGRAPH (Eager)           : {ms_t:>7.2f} ms | {32/(ms_t/1000):>8.0f} img/s | Peak VRAM: {vr_t:>7.1f} MB | vs Eager: {ms_e/ms_t:.2f}x | Top-1 Match: {top1_match:.1f}% | Diff: {diff_res:.2e}")
    print(f"  4. TENSORGRAPH + Inductor        : {ms_ti:>7.2f} ms | {32/(ms_ti/1000):>8.0f} img/s | Peak VRAM: {vr_ti:>7.1f} MB | vs Eager: {ms_e/ms_ti:.2f}x | vs Stock Inductor: {ms_i/ms_ti:.2f}x")

    del resnet, tg_resnet, ind_res, tgi_res, y_r, y_tr
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # WORKLOAD 3: 16K-Context Linear Attention OOM/VRAM Wall Elimination
    # -------------------------------------------------------------------------
    print("\n--- [3] 16K-CONTEXT LINEAR ATTENTION (Batch=8, Seq=16384, d=64, FP16) ---")
    torch.manual_seed(3)
    seq_len, head_dim = 16384, 64
    scale = (seq_len * head_dim) ** -0.25
    q = torch.randn(8, seq_len, head_dim, device=device, dtype=torch.float16) * scale
    k_t = torch.randn(8, head_dim, seq_len, device=device, dtype=torch.float16) * scale
    v = torch.randn(8, seq_len, head_dim, device=device, dtype=torch.float16) * scale

    attn_eager = LinearAttnLayer().to(device=device, dtype=torch.float16).eval()
    t0 = time.perf_counter()
    attn_tg, _ = optimize_module_blocks(
        nn.Sequential(attn_eager),
        block_types=(LinearAttnLayer,),
        rules=attention_associativity_rewrites(),
        iters=4,
        cost_fn=make_attention_assoc_cost(seq_len=seq_len, head_dim=head_dim),
    )
    attn_tg = attn_tg[0].to(device=device, dtype=torch.float16).eval()
    c_attn_ms = (time.perf_counter() - t0) * 1000.0
    attn_tgi = torch.compile(attn_tg, mode="default")

    print(f"  TENSORGRAPH Rewrite : O(N^2 d) -> O(N d^2)  (AOT compile: {c_attn_ms:.1f} ms)")
    try:
        ms_e, vr_e = bench_cuda(attn_eager, (q, k_t, v), warmup=3, runs=10)
        print(f"  1. PyTorch Eager                 : {ms_e:>7.2f} ms | Peak VRAM: {vr_e:>7.1f} MB")
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        ms_e, vr_e = float("inf"), float("inf")
        print("  1. PyTorch Eager                 : CUDA OutOfMemoryError (4.3 GB N x N matrix!)")

    try:
        attn_ind = torch.compile(attn_eager, mode="default")
        ms_i, vr_i = bench_cuda(attn_ind, (q, k_t, v), warmup=3, runs=10)
        print(f"  2. Stock torch.compile(Inductor) : {ms_i:>7.2f} ms | Peak VRAM: {vr_i:>7.1f} MB")
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        ms_i, vr_i = float("inf"), float("inf")
        print("  2. Stock torch.compile(Inductor) : CUDA OutOfMemoryError (cannot eliminate N x N matrix!)")

    ms_t, vr_t = bench_cuda(attn_tg, (q, k_t, v), warmup=10, runs=30)
    ms_ti, vr_ti = bench_cuda(attn_tgi, (q, k_t, v), warmup=10, runs=30)
    spd_i = f"{ms_i/ms_ti:.1f}x" if ms_i < float("inf") else "OOM -> RUNNABLE"
    print(f"  3. TENSORGRAPH (Eager)           : {ms_t:>7.2f} ms | Peak VRAM: {vr_t:>7.1f} MB")
    print(f"  4. TENSORGRAPH + Inductor        : {ms_ti:>7.2f} ms | Peak VRAM: {vr_ti:>7.1f} MB | vs Stock Inductor: {spd_i}")

    print("\n" + "=" * 102)
    print("  SCALED PRODUCTION BENCHMARK COMPLETE")
    print("=" * 102)


if __name__ == "__main__":
    main()

"""
End-to-End Tests for Gated DeltaNet / GLA Hybrid Compiler Pack.
===============================================================
Verifies:
1. 3-way QKV parallel projection fusion (3 GEMMs -> 1 GEMM + split).
2. 5-way Gated DeltaNet QKVGB projection fusion (5 GEMMs -> 1 GEMM + split).
3. Full triple synergy on a 4-layer LoRA-adapted Gated DeltaNet + SwiGLU Hybrid LLM:
   - Stage 1: E-Graph LoRA residual merging (base + BA -> MergedLinear)
   - Stage 2: E-Graph shape-aware DeltaNet linear-attention associativity
   - Stage 3: 5-way QKVGB + 2-way SwiGLU parallel GEMM fusion
   - Stage 4: Exact numerical parity via `torch.allclose`
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

import tensorgraph
from tensorgraph.library.deltanet_rewrites import fuse_parallel_linears_fx


def test_3way_qkv_parallel_fusion():
    torch.manual_seed(1)

    class QKVBlock(nn.Module):
        def __init__(self, dim: int = 32):
            super().__init__()
            self.q = nn.Linear(dim, dim, bias=True)
            self.k = nn.Linear(dim, dim, bias=True)
            self.v = nn.Linear(dim, dim, bias=False)

        def forward(self, x):
            return self.q(x) + self.k(x) + self.v(x)

    model = QKVBlock(32).eval()
    gm = fx.symbolic_trace(model)
    opt_gm, groups, elim = fuse_parallel_linears_fx(gm)

    assert groups == 1
    assert elim == 2  # 3 GEMMs -> 1 GEMM

    x = torch.randn(4, 16, 32)
    with torch.no_grad():
        assert torch.allclose(model(x), opt_gm(x), atol=1e-5)


def test_5way_deltanet_qkvgb_parallel_fusion():
    torch.manual_seed(2)

    class DeltaNetProj(nn.Module):
        def __init__(self, dim: int = 64, heads: int = 4):
            super().__init__()
            self.q = nn.Linear(dim, dim, bias=False)
            self.k = nn.Linear(dim, dim, bias=False)
            self.v = nn.Linear(dim, dim, bias=False)
            self.g = nn.Linear(dim, dim, bias=False)
            self.beta = nn.Linear(dim, heads, bias=True)

        def forward(self, x):
            q, k, v, g, b = self.q(x), self.k(x), self.v(x), self.g(x), self.beta(x)
            return q + k + v + g + b.mean(dim=-1, keepdim=True)

    model = DeltaNetProj(64, 4).eval()
    gm = fx.symbolic_trace(model)
    opt_gm, groups, elim = fuse_parallel_linears_fx(gm)

    assert groups == 1
    assert elim == 4  # 5 GEMMs -> 1 GEMM

    x = torch.randn(2, 16, 64)
    with torch.no_grad():
        assert torch.allclose(model(x), opt_gm(x), atol=1e-5)


def test_full_multilayer_lora_gated_deltanet_hybrid_triple_synergy():
    """Verify LoRA merging + 5-way QKVGB + 2-way SwiGLU + DeltaNet associativity all compose."""
    torch.manual_seed(3)

    class LoRALinear(nn.Module):
        def __init__(self, in_dim: int, out_dim: int, rank: int = 8):
            super().__init__()
            self.base = nn.Linear(in_dim, out_dim, bias=False)
            self.lora_down = nn.Linear(in_dim, rank, bias=False)
            self.lora_up = nn.Linear(rank, out_dim, bias=False)

        def forward(self, x):
            return self.base(x) + self.lora_up(self.lora_down(x))

    class DeltaNetAttnKernel(nn.Module):
        def forward(self, q, k_t, v):
            return torch.matmul(torch.matmul(q, k_t), v)

    class GatedDeltaNetBlock(nn.Module):
        def __init__(self, dim: int = 64, num_heads: int = 4, mlp_hidden: int = 128, rank: int = 8):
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

        def forward(self, x):
            b, n, d = x.shape
            h = self.norm1(x)
            q = (F.elu(self.q_proj(h)) + 1.0).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
            k = (F.elu(self.k_proj(h)) + 1.0).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(h).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
            g = F.silu(self.g_proj(h))
            beta = torch.sigmoid(self.b_proj(h)).transpose(1, 2).unsqueeze(-1)  # [b, h, n, 1]

            scale = (n * self.head_dim) ** -0.5
            # Beta-gated DeltaNet linear attention contraction
            out = self.attn_kernel(q * scale, (k * beta).transpose(-2, -1), v)
            out = out.transpose(1, 2).contiguous().view(b, n, d)
            x = x + self.o_proj(out * g)

            h2 = self.norm2(x)
            x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
            return x

    class GatedDeltaNetLLM(nn.Module):
        def __init__(self, layers: int = 4):
            super().__init__()
            self.layers = nn.ModuleList([GatedDeltaNetBlock() for _ in range(layers)])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    model = GatedDeltaNetLLM(layers=4).eval()
    x = torch.randn(2, 128, 64) * 0.2

    opt = tensorgraph.optimize_deltanet(
        model,
        example_inputs=x,
        lora_block_types=(LoRALinear,),
        attn_block_types=(DeltaNetAttnKernel,),
        projection_block_types=(GatedDeltaNetBlock,),
        seq_len=128,
        head_dim=16,
        verify=True,
        atol=1e-3,
    )

    s = opt.tg_deltanet_summary
    assert s.lora_branches_merged == 16       # 4 layers * 4 LoRAs
    assert s.attn_layers_reordered == 4       # 4 layers re-associated O(N^2 d) -> O(N d^2)
    assert s.parallel_gemm_groups_fused == 8  # 4 * (5-way QKVGB + 2-way SwiGLU)
    assert s.total_gemms_after < s.total_gemms_before
    assert s.max_diff is not None and s.max_diff < 1e-3

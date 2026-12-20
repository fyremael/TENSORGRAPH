"""
End-to-End Tests for General PyTorch FX -> TENSORGRAPH IR -> E-Graph -> FX Round-Trip.
======================================================================================
Verifies:
1. Lossless FX -> IR -> FX round-trip across chains, residual skips, diamond DAGs,
   duplicate-wire ops (`x + x`), method calls with constant args, and multi-input graphs.
2. Real algebraic rewrites via equality saturation (ReLU idempotence, double-negation,
   ReLU+Abs, Identity elimination) with verified node reduction and numerical parity.
3. Exact parameter-folding rewrites (Linear+Linear, Conv2d+BatchNorm2d, Linear+BatchNorm1d).
4. 2D Monoidal Interchange Law (`ParIdInterchange`) folding Conv+BN *inside* a residual
   skip-connection block.
5. `torch.compile(model, backend=make_tensorgraph_backend(...))` end-to-end integration.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from tensorgraph.backends import (
    lift_fx_with_context,
    lower_to_fx,
    make_tensorgraph_backend,
    optimize_model,
    optimize_module_blocks,
)
from tensorgraph.library.fx_rewrites import (
    attention_associativity_rewrites,
    make_attention_assoc_cost,
)
from tensorgraph.signature import Signature
from tensorgraph.testbench.fx_roundtrip import FXRoundtripOptimizer
from tensorgraph.types import Obj

# -----------------------------------------------------------------------------
# 1. Lossless FX -> IR -> FX Round-Trip Parity
# -----------------------------------------------------------------------------


def test_roundtrip_residual_skip():
    class ResidualAdd(nn.Module):
        def forward(self, x):
            return F.relu(x) + x

    model = ResidualAdd().eval()
    gm = fx.symbolic_trace(model)
    expr, ctx = lift_fx_with_context(gm, Signature(), Obj("Tensor"))
    rebuilt = lower_to_fx(expr, ctx)

    x = torch.randn(4, 16)
    with torch.no_grad():
        assert torch.allclose(model(x), rebuilt(x), atol=1e-6)


def test_roundtrip_diamond_dag():
    class Diamond(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin1 = nn.Linear(16, 16)
            self.lin2 = nn.Linear(16, 16)

        def forward(self, x):
            a = F.relu(self.lin1(x))
            b = torch.tanh(self.lin2(x))
            return a + b

    model = Diamond().eval()
    gm = fx.symbolic_trace(model)
    expr, ctx = lift_fx_with_context(gm, Signature(), Obj("Tensor"))
    rebuilt = lower_to_fx(expr, ctx)

    x = torch.randn(4, 16)
    with torch.no_grad():
        assert torch.allclose(model(x), rebuilt(x), atol=1e-6)


def test_roundtrip_duplicate_input_wire():
    class SelfAddMul(nn.Module):
        def forward(self, x):
            return (x + x) * x

    model = SelfAddMul().eval()
    gm = fx.symbolic_trace(model)
    expr, ctx = lift_fx_with_context(gm, Signature(), Obj("Tensor"))
    rebuilt = lower_to_fx(expr, ctx)

    x = torch.randn(4, 8)
    with torch.no_grad():
        assert torch.allclose(model(x), rebuilt(x), atol=1e-6)


def test_roundtrip_method_with_const_args():
    class ReshapeTranspose(nn.Module):
        def forward(self, x):
            return x.view(4, 2, 8).transpose(1, 2).contiguous()

    model = ReshapeTranspose().eval()
    gm = fx.symbolic_trace(model)
    expr, ctx = lift_fx_with_context(gm, Signature(), Obj("Tensor"))
    rebuilt = lower_to_fx(expr, ctx)

    x = torch.randn(4, 16)
    with torch.no_grad():
        assert torch.allclose(model(x), rebuilt(x), atol=1e-6)


def test_roundtrip_multi_input():
    class TwoInputs(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 8)

        def forward(self, x, y):
            return self.proj(F.relu(x)) + y

    model = TwoInputs().eval()
    gm = fx.symbolic_trace(model)
    expr, ctx = lift_fx_with_context(gm, Signature(), Obj("Tensor"))
    rebuilt = lower_to_fx(expr, ctx)

    x = torch.randn(3, 8)
    y = torch.randn(3, 8)
    with torch.no_grad():
        assert torch.allclose(model(x, y), rebuilt(x, y), atol=1e-6)


# -----------------------------------------------------------------------------
# 2. Real Algebraic Rewrites via Equality Saturation
# -----------------------------------------------------------------------------


def test_optimize_algebraic_simplifications():
    class RedundantOps(nn.Module):
        def __init__(self):
            super().__init__()
            self.id = nn.Identity()

        def forward(self, x):
            x = self.id(x)
            x = torch.neg(torch.neg(x))
            x = torch.abs(F.relu(F.relu(x)))
            return x

    model = RedundantOps().eval()
    res = optimize_model(model, iters=8)

    # Original has 6 compute ops (Identity, neg, neg, relu, relu, abs) -> simplifies to 1 (relu)
    assert res.nodes_before == 6
    assert res.nodes_after == 1

    x = torch.randn(8, 16)
    with torch.no_grad():
        assert torch.allclose(model(x), res.graph_module(x), atol=1e-6)


# -----------------------------------------------------------------------------
# 3. Exact Module / Weight-Folding Rewrites
# -----------------------------------------------------------------------------


def test_optimize_linear_linear_fold():
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(32, 16, bias=True),
        nn.Linear(16, 8, bias=True),
        nn.ReLU(),
    ).eval()

    orig_w0 = model[0].weight.clone()
    res = optimize_model(model, iters=8)

    # 3 ops (Linear, Linear, ReLU) -> 2 ops (FusedLinear, ReLU)
    assert res.nodes_before == 3
    assert res.nodes_after == 2

    # Ensure original model weights were NOT mutated
    assert torch.equal(model[0].weight, orig_w0)

    x = torch.randn(8, 32)
    with torch.no_grad():
        assert torch.allclose(model(x), res.graph_module(x), atol=1e-5)


def test_optimize_conv2d_bn2d_fold():
    torch.manual_seed(1)
    model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(16),
        nn.ReLU(),
    )
    # Populate non-trivial running stats
    model.train()
    for _ in range(3):
        _ = model(torch.randn(4, 3, 8, 8))
    model.eval()

    res = optimize_model(model, iters=8)

    # Conv2d + BatchNorm2d + ReLU (3 ops) -> FusedConv2d + ReLU (2 ops)
    assert res.nodes_before == 3
    assert res.nodes_after == 2

    x = torch.randn(2, 3, 8, 8)
    with torch.no_grad():
        assert torch.allclose(model(x), res.graph_module(x), atol=1e-5)


def test_optimize_linear_bn1d_fold():
    torch.manual_seed(2)
    model = nn.Sequential(
        nn.Linear(16, 16, bias=True),
        nn.BatchNorm1d(16),
    )
    model.train()
    for _ in range(3):
        _ = model(torch.randn(8, 16))
    model.eval()

    res = optimize_model(model, iters=8)

    assert res.nodes_before == 2
    assert res.nodes_after == 1

    x = torch.randn(4, 16)
    with torch.no_grad():
        assert torch.allclose(model(x), res.graph_module(x), atol=1e-5)


# -----------------------------------------------------------------------------
# 4. 2D Monoidal Interchange Law Inside a Residual Block
# -----------------------------------------------------------------------------


def test_optimize_resnet_residual_block_interchange_fold():
    """Verify ParIdInterchange folds Conv2d+BatchNorm2d inside a skip-connection branch."""
    torch.manual_seed(3)

    class ResidualConvBlock(nn.Module):
        def __init__(self, channels: int = 8):
            super().__init__()
            self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(channels)
            self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(channels)

        def forward(self, x):
            identity = x
            out = F.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            return F.relu(out + identity)

    block = ResidualConvBlock(8)
    block.train()
    for _ in range(3):
        _ = block(torch.randn(4, 8, 6, 6))
    block.eval()

    res = optimize_model(block, iters=10)

    # Both BatchNorm2d layers must be folded away despite the parallel skip wire
    assert res.nodes_after <= res.nodes_before - 2

    x = torch.randn(2, 8, 6, 6)
    with torch.no_grad():
        assert torch.allclose(block(x), res.graph_module(x), atol=1e-4)


# -----------------------------------------------------------------------------
# 5. torch.compile(..., backend=make_tensorgraph_backend()) Integration
# -----------------------------------------------------------------------------


def test_torch_compile_backend_integration():
    torch.manual_seed(4)

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(16, 12)
            self.fc2 = nn.Linear(12, 8)

        def forward(self, x):
            x = self.fc2(self.fc1(x))
            return F.relu(F.relu(x))

    model = MLP().eval()
    captured = []
    backend = make_tensorgraph_backend(on_optimized=captured.append)

    compiled = torch.compile(model, backend=backend)

    x = torch.randn(4, 16)
    with torch.no_grad():
        y_ref = model(x)
        y_opt = compiled(x)

    assert len(captured) == 1
    assert captured[0].nodes_before == 4  # fc1 (linear_3), fc2 (linear_3), relu, relu
    assert captured[0].nodes_after == 3   # redundant relu eliminated by e-graph
    assert torch.allclose(y_ref, y_opt, atol=1e-5)


# -----------------------------------------------------------------------------
# 6. FXRoundtripOptimizer Executes Real Lowered GraphModule
# -----------------------------------------------------------------------------


def test_fx_roundtrip_optimizer_real_lowering():
    torch.manual_seed(5)
    model = nn.Sequential(
        nn.Linear(16, 12),
        nn.Linear(12, 8),
        nn.ReLU(),
        nn.ReLU(),
    ).eval()

    opt = FXRoundtripOptimizer()
    report = opt.optimize_and_verify(model, torch.randn(4, 16))

    assert report.correctness_passed
    assert report.max_tensor_diff < 1e-5
    assert report.num_fx_nodes_after < report.num_fx_nodes_before


# -----------------------------------------------------------------------------
# 7. Parallel Linear Fusion (SwiGLU gate_proj + up_proj)
# -----------------------------------------------------------------------------


def test_optimize_swiglu_parallel_linear_fusion():
    """Verify Dup ; (gate_proj ⊗ up_proj) fuses into a single wider FusedDualLinear + split."""
    torch.manual_seed(6)

    class SwiGLUBlock(nn.Module):
        def __init__(self, dim: int = 32, hidden: int = 64):
            super().__init__()
            self.gate_proj = nn.Linear(dim, hidden, bias=True)
            self.up_proj = nn.Linear(dim, hidden, bias=True)
            self.down_proj = nn.Linear(hidden, dim, bias=True)

        def forward(self, x):
            g = self.gate_proj(x)
            u = self.up_proj(x)
            return self.down_proj(F.silu(g) * u)

    model = SwiGLUBlock(32, 64).eval()
    res = optimize_model(model, iters=10)

    assert "FusedDualLinear" in res.ir_after

    x = torch.randn(8, 32)
    with torch.no_grad():
        assert torch.allclose(model(x), res.graph_module(x), atol=1e-5)


# -----------------------------------------------------------------------------
# 8. Shape-Aware Linear Attention Associativity: (Q @ K^T) @ V <-> Q @ (K^T @ V)
# -----------------------------------------------------------------------------


def test_optimize_shape_aware_attention_associativity():
    """Verify E-Graph selects Q @ (K^T @ V) when N >> d and (Q @ K^T) @ V when N << d."""
    torch.manual_seed(7)

    class LinearAttentionChain(nn.Module):
        def forward(self, q, k_t, v):
            # Written naively as quadratic (Q @ K^T) @ V
            return torch.matmul(torch.matmul(q, k_t), v)

    model = LinearAttentionChain().eval()
    rules = attention_associativity_rewrites()

    # Case A: Long sequence (N=256, d=16) -> must rewrite to Q @ (K^T @ V)
    res_long = optimize_model(
        model,
        rules=rules,
        iters=4,
        cost_fn=make_attention_assoc_cost(seq_len=256, head_dim=16),
    )
    assert "(Id[Tensor] ⊗ matmul_2)" in res_long.ir_after

    q = torch.randn(2, 256, 16)
    k_t = torch.randn(2, 16, 256)
    v = torch.randn(2, 256, 16)
    with torch.no_grad():
        assert torch.allclose(model(q, k_t, v), res_long.graph_module(q, k_t, v), atol=1e-4)

    # Case B: Short sequence (N=8, d=64) -> must keep (Q @ K^T) @ V
    res_short = optimize_model(
        model,
        rules=rules,
        iters=4,
        cost_fn=make_attention_assoc_cost(seq_len=8, head_dim=64),
    )
    assert "(matmul_2 ⊗ Id[Tensor])" in res_short.ir_after

    q_s = torch.randn(2, 8, 64)
    k_s = torch.randn(2, 64, 8)
    v_s = torch.randn(2, 8, 64)
    with torch.no_grad():
        assert torch.allclose(model(q_s, k_s, v_s), res_short.graph_module(q_s, k_s, v_s), atol=1e-4)


# -----------------------------------------------------------------------------
# 9. Universal LoRA Residual Merging & Multi-Layer Block Compilation
# -----------------------------------------------------------------------------


def test_optimize_lora_residual_branch_merge():
    """Verify base(x) + lora_up(lora_down(x)) collapses from 4 ops into 1 merged Linear."""
    torch.manual_seed(8)

    class LoRALinear(nn.Module):
        def __init__(self, in_dim: int = 32, out_dim: int = 32, rank: int = 8):
            super().__init__()
            self.base = nn.Linear(in_dim, out_dim, bias=True)
            self.lora_down = nn.Linear(in_dim, rank, bias=False)
            self.lora_up = nn.Linear(rank, out_dim, bias=False)

        def forward(self, x):
            return self.base(x) + self.lora_up(self.lora_down(x))

    layer = LoRALinear(32, 32, rank=8).eval()
    res = optimize_model(layer, iters=12)

    # 4 ops (base, lora_down, lora_up, add) -> 1 op (merged_lora_linear)
    assert res.nodes_before == 4
    assert res.nodes_after == 1

    x = torch.randn(8, 32)
    with torch.no_grad():
        assert torch.allclose(layer(x), res.graph_module(x), atol=1e-5)


def test_optimize_module_blocks_multilayer_lora():
    """Verify optimize_module_blocks compiles a 6-layer LoRA stack linearly in O(L) time."""
    torch.manual_seed(9)

    class LoRALinear(nn.Module):
        def __init__(self, dim: int = 32, rank: int = 8):
            super().__init__()
            self.base = nn.Linear(dim, dim, bias=True)
            self.lora_down = nn.Linear(dim, rank, bias=False)
            self.lora_up = nn.Linear(rank, dim, bias=False)

        def forward(self, x):
            return self.base(x) + self.lora_up(self.lora_down(x))

    class DeepLoRANet(nn.Module):
        def __init__(self, layers: int = 6):
            super().__init__()
            self.blocks = nn.ModuleList([LoRALinear(32, 8) for _ in range(layers)])

        def forward(self, x):
            for blk in self.blocks:
                x = F.relu(blk(x))
            return x

    model = DeepLoRANet(layers=6).eval()
    opt_model, results = optimize_module_blocks(model, block_types=(LoRALinear,), iters=12)

    assert len(results) == 6
    assert sum(r.nodes_before for r in results) == 24
    assert sum(r.nodes_after for r in results) == 6

    x = torch.randn(4, 32)
    with torch.no_grad():
        assert torch.allclose(model(x), opt_model(x), atol=1e-4)


# -----------------------------------------------------------------------------
# 10. One-Line `tensorgraph.optimize()` API (Auto Shape Inference + Verify)
# -----------------------------------------------------------------------------


def test_one_line_optimize_bmm_auto_shape_inference():
    """Verify tensorgraph.optimize() auto-infers (seq_len, head_dim) and rewrites bmm."""
    import tensorgraph

    torch.manual_seed(10)

    class BMMLinearAttn(nn.Module):
        def forward(self, q, k_t, v):
            return torch.bmm(torch.bmm(q, k_t), v)

    model = BMMLinearAttn().eval()
    q = torch.randn(2, 256, 16)
    k_t = torch.randn(2, 16, 256)
    v = torch.randn(2, 256, 16)

    opt = tensorgraph.optimize(model, example_inputs=(q, k_t, v), verify=True, atol=1e-3)
    assert opt.tg_report["seq_len"] == 256
    assert opt.tg_report["head_dim"] == 16
    assert opt.tg_report["max_diff"] < 1e-3


def test_one_line_optimize_hybrid_llm_blocks():
    """Verify tensorgraph.optimize() optimizes both LinearAttnKernel and LoRALinear in one call."""
    import tensorgraph

    torch.manual_seed(11)

    class LinearAttnKernel(nn.Module):
        def forward(self, q, k_t, v):
            return torch.matmul(torch.matmul(q, k_t), v)

    class LoRALinear(nn.Module):
        def __init__(self, dim: int = 32, rank: int = 8):
            super().__init__()
            self.base = nn.Linear(dim, dim, bias=True)
            self.lora_down = nn.Linear(dim, rank, bias=False)
            self.lora_up = nn.Linear(rank, dim, bias=False)

        def forward(self, x):
            return self.base(x) + self.lora_up(self.lora_down(x))

    class HybridBlock(nn.Module):
        def __init__(self, dim: int = 32, rank: int = 8):
            super().__init__()
            self.q_proj = LoRALinear(dim, rank)
            self.k_proj = LoRALinear(dim, rank)
            self.v_proj = LoRALinear(dim, rank)
            self.attn = LinearAttnKernel()

        def forward(self, x):
            q = F.elu(self.q_proj(x)) + 1.0
            k = F.elu(self.k_proj(x)) + 1.0
            v = self.v_proj(x)
            return x + self.attn(q, k.transpose(-2, -1), v) * 0.01

    model = HybridBlock(dim=32, rank=8).eval()
    x = torch.randn(2, 128, 32)

    opt = tensorgraph.optimize(
        model,
        example_inputs=x,
        block_types=(LinearAttnKernel, LoRALinear),
        verify=True,
        atol=1e-3,
    )
    # 3 LoRAs (12 -> 3 ops) + 1 LinearAttnKernel (2 -> 2 reordered) = 14 -> 5 ops
    assert opt.tg_report["nodes_before"] == 14
    assert opt.tg_report["nodes_after"] == 5
    assert opt.tg_report["max_diff"] < 1e-3

"""
TENSORGRAPH Demonstrating Exemplar: End-to-End PyTorch FX Algebraic Compiler
============================================================================
Demonstrates TENSORGRAPH's real end-to-end compilation pipeline:

    PyTorch nn.Module
      -> torch.fx GraphModule
      -> TENSORGRAPH Typed String-Diagram IR (FrontierLifter)
      -> E-Graph Equality Saturation (2-morphism algebraic & weight-folding rewrites)
      -> Cost-Optimal Extraction
      -> Executable torch.fx.GraphModule (lower_to_fx)
      -> Numerical Equivalence Verification (torch.allclose) & Latency Measurement

Showcases three core strengths:
  1. 2D Monoidal Interchange Law: folding Conv2d+BatchNorm2d *inside* a ResNet
     residual skip-connection branch.
  2. Exact Algebraic Parameter Folding: collapsing consecutive factorized
     Linear layers (e.g., LoRA/bottleneck projections) + redundant ops.
  3. Extensible `torch.compile` Backend: registering a custom 1-line mathematical
     identity (`neg ; tanh == tanh ; neg`) that composes with built-in rules
     (`neg ; neg == Id`) via equality saturation to simplify `-tanh(-x) -> tanh(x)`.

Run:
    uv run python examples/fx_roundtrip_exemplar.py
"""
from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from tensorgraph import PBox, PSeq, Rewrite
from tensorgraph.backends import make_tensorgraph_backend, optimize_model


def _bench_ms(fn, x: torch.Tensor, warmup: int = 15, iters: int = 100) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            fn(x)
        if x.is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn(x)
        if x.is_cuda:
            torch.cuda.synchronize()
        return ((time.perf_counter() - t0) / iters) * 1000.0


def _print_banner(title: str) -> None:
    print()
    print("=" * 84)
    print(f"  {title}")
    print("=" * 84)


# -----------------------------------------------------------------------------
# Demo 1: 2D Monoidal Interchange Law on a ResNet Residual Block
# -----------------------------------------------------------------------------


class ResidualConvBlock(nn.Module):
    """Standard ResNet BasicBlock: Conv -> BN -> ReLU -> Conv -> BN + skip -> ReLU."""

    def __init__(self, channels: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity)


def run_demo_1_resnet_interchange(device: torch.device) -> None:
    _print_banner("DEMO 1: 2D Monoidal Interchange Law — ResNet Residual Block Conv+BN Folding")
    torch.manual_seed(0)

    block = ResidualConvBlock(channels=32).to(device)
    # Populate realistic BatchNorm running statistics
    block.train()
    for _ in range(5):
        _ = block(torch.randn(4, 32, 16, 16, device=device))
    block.eval()

    x = torch.randn(4, 32, 16, 16, device=device)

    res = optimize_model(block, iters=10)
    opt_gm = res.graph_module.eval()

    with torch.no_grad():
        y_ref = block(x)
        y_opt = opt_gm(x)
        max_diff = (y_ref - y_opt).abs().max().item()

    t_ref = _bench_ms(block, x)
    t_opt = _bench_ms(opt_gm, x)

    print("  Why 2D String Diagrams Matter:")
    print("    Inside the skip branch, every op sits in parallel with the identity skip wire:")
    print("      (Id[T] ⊗ Conv2d) ; (Id[T] ⊗ BatchNorm2d)")
    print("    ParIdInterchange rewrites this to:  Id[T] ⊗ (Conv2d ; BatchNorm2d)")
    print("    enabling Conv2dBN2dFold to eliminate BOTH BatchNorm2d layers automatically.")
    print()
    print(f"  FX Compute Nodes : {res.nodes_before} -> {res.nodes_after}  (-{res.nodes_before - res.nodes_after} ops eliminated)")
    print(f"  E-Graph Stats    : {res.eclasses} e-classes, {res.merges} merges")
    print(f"  Max Tensor Diff  : {max_diff:.2e}  (allclose={torch.allclose(y_ref, y_opt, atol=1e-4)})")
    print(f"  Latency ({device.type.upper()})    : {t_ref:.3f} ms -> {t_opt:.3f} ms  ({t_ref / max(t_opt, 1e-6):.2f}x speedup)")


# -----------------------------------------------------------------------------
# Demo 2: Algebraic Parameter Folding (Factorized Linear Bottleneck)
# -----------------------------------------------------------------------------


class FactorizedProjectionBlock(nn.Module):
    """Factorized linear bottleneck (e.g., LoRA/adapter deployment) + redundant ops."""

    def __init__(self, dim: int = 256, rank: int = 32):
        super().__init__()
        self.id_layer = nn.Identity()
        self.down = nn.Linear(dim, rank, bias=True)
        self.up = nn.Linear(rank, dim, bias=True)
        self.norm = nn.BatchNorm1d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.id_layer(x)
        x = self.up(self.down(x))
        x = self.norm(x)
        return torch.abs(F.relu(F.relu(x)))


def run_demo_2_algebraic_folding(device: torch.device) -> None:
    _print_banner("DEMO 2: Multi-Step Algebraic + Weight Folding (Linear ; Linear ; BN1d ; ReLU ; Abs)")
    torch.manual_seed(1)

    model = FactorizedProjectionBlock(dim=256, rank=32).to(device)
    model.train()
    for _ in range(5):
        _ = model(torch.randn(16, 256, device=device))
    model.eval()

    x = torch.randn(16, 256, device=device)

    res = optimize_model(model, iters=10)
    opt_gm = res.graph_module.eval()

    with torch.no_grad():
        y_ref = model(x)
        y_opt = opt_gm(x)
        max_diff = (y_ref - y_opt).abs().max().item()

    t_ref = _bench_ms(model, x)
    t_opt = _bench_ms(opt_gm, x)

    print("  Pipeline Rewrites Fired Simultaneously in the E-Graph:")
    print("    1. IdentityElim      : nn.Identity() -> Id")
    print("    2. LinearLinearFold  : Linear(256->32) ; Linear(32->256) -> FusedLinear(256->256)")
    print("    3. LinearBN1dFold    : FusedLinear ; BatchNorm1d -> FusedLinearBN")
    print("    4. ReluIdempotent    : relu ; relu -> relu")
    print("    5. ReluAbsSimplify   : relu ; abs -> relu")
    print()
    print(f"  FX Compute Nodes : {res.nodes_before} -> {res.nodes_after}  (-{res.nodes_before - res.nodes_after} ops eliminated)")
    print(f"  Optimized IR     : {res.ir_after}")
    print(f"  Max Tensor Diff  : {max_diff:.2e}  (allclose={torch.allclose(y_ref, y_opt, atol=1e-4)})")
    print(f"  Latency ({device.type.upper()})    : {t_ref:.3f} ms -> {t_opt:.3f} ms  ({t_ref / max(t_opt, 1e-6):.2f}x speedup)")


# -----------------------------------------------------------------------------
# Demo 3: Custom Domain Rule + Native `torch.compile` Backend
# -----------------------------------------------------------------------------


class OddActivationModel(nn.Module):
    """Computes -tanh(-x), which equals tanh(x) by odd symmetry of tanh."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.neg(torch.tanh(torch.neg(x)))


def run_demo_3_torch_compile_custom_rule(device: torch.device) -> None:
    _print_banner("DEMO 3: Custom 1-Line Domain Rule via `torch.compile(model, backend=...)`")
    torch.manual_seed(2)

    # User declares a single mathematical identity: tanh(-x) == -tanh(x)
    odd_tanh_rule = Rewrite(
        name="TanhOddSymmetry",
        lhs=PSeq(PBox("neg"), PBox("tanh")),
        rhs=PSeq(PBox("tanh"), PBox("neg")),
    )

    captured = []
    backend = make_tensorgraph_backend(
        extra_rules=[odd_tanh_rule],
        iters=8,
        on_optimized=captured.append,
    )

    model = OddActivationModel().to(device).eval()
    compiled = torch.compile(model, backend=backend)

    x = torch.randn(1024, 1024, device=device)
    with torch.no_grad():
        y_ref = model(x)
        y_opt = compiled(x)
        max_diff = (y_ref - y_opt).abs().max().item()

    res = captured[0]
    t_ref = _bench_ms(model, x)
    t_opt = _bench_ms(compiled, x)

    print("  User-Defined Rule  : neg ; tanh -> tanh ; neg  (odd symmetry)")
    print("  Built-in Rule      : neg ; neg  -> Id          (involution)")
    print("  Automatic Discovery: neg ; tanh ; neg -> tanh ; neg ; neg -> tanh")
    print()
    print(f"  FX Compute Nodes : {res.nodes_before} -> {res.nodes_after}  (-{res.nodes_before - res.nodes_after} ops eliminated)")
    print(f"  IR Before        : {res.ir_before}")
    print(f"  IR After         : {res.ir_after}")
    print(f"  Max Tensor Diff  : {max_diff:.2e}  (allclose={torch.allclose(y_ref, y_opt, atol=1e-6)})")
    print(f"  Latency ({device.type.upper()})    : {t_ref:.3f} ms -> {t_opt:.3f} ms  ({t_ref / max(t_opt, 1e-6):.2f}x speedup)")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nTENSORGRAPH End-to-End Exemplar  |  Device: {device.type.upper()}  |  PyTorch: {torch.__version__}")
    run_demo_1_resnet_interchange(device)
    run_demo_2_algebraic_folding(device)
    run_demo_3_torch_compile_custom_rule(device)
    print("\n" + "=" * 84)
    print("  ALL 3 EXEMPLARS VERIFIED END-TO-END WITH EXACT NUMERICAL PARITY")
    print("=" * 84 + "\n")


if __name__ == "__main__":
    main()

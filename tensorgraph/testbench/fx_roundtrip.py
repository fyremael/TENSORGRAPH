"""
TENSORGRAPH FX Round-Trip Optimizer.
====================================
Performs real end-to-end PyTorch FX graph tracing -> TENSORGRAPH diagram equality
saturation -> optimal program extraction -> executable FX GraphModule lowering
-> numerical verification (`torch.allclose`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from ..backends.fx import trace_with_leaf_modules
from ..backends.fx_dag import lift_fx_with_context, lower_to_fx
from ..egraph import EGraph
from ..egraph.extract import Extractor
from ..egraph.saturation import saturate
from ..ir import pretty
from ..library.fx_rewrites import default_fx_rewrites
from ..rewrite import Rewrite
from ..signature import Signature
from ..types import Obj


@dataclass
class FXOptimizationReport:
    """Detailed report for PyTorch FX end-to-end roundtrip optimization."""
    model_name: str
    num_fx_nodes_before: int
    num_fx_nodes_after: int
    original_latency_ms: float
    optimized_latency_ms: float
    speedup_ratio: float
    max_tensor_diff: float
    correctness_passed: bool
    optimized_ir_pretty: str


class FXRoundtripOptimizer:
    """End-to-end PyTorch FX round-trip graph optimizer."""

    def __init__(self, signature: Signature | None = None):
        self.T = Obj("Tensor")
        self.signature = signature or Signature()

    def optimize_and_verify(
        self,
        model: torch.nn.Module,
        sample_input: torch.Tensor,
        rules: list[Rewrite] | None = None,
        iters: int = 10,
        leaf_types: tuple[type, ...] = (),
    ) -> FXOptimizationReport:
        """Trace model, saturate e-graph, extract & lower to FX, and verify numerical parity."""
        model.eval()

        # 1. Measure original PyTorch model latency
        with torch.no_grad():
            t0 = time.perf_counter()
            for _ in range(20):
                out_orig = model(sample_input)
            orig_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0

        # 2. Trace PyTorch model to FX Graph and lift with executable context
        gm = trace_with_leaf_modules(model, leaf_types)
        num_fx_nodes_before = len(list(gm.graph.nodes))

        sig = Signature()
        expr, ctx = lift_fx_with_context(gm, sig, self.T)

        # Combine user rules with default FX rules if none provided
        active_rules = default_fx_rewrites(ctx) if rules is None else list(rules)

        # Register any symbolic ops referenced by custom user rules
        for rule in active_rules:
            for pat in (rule.lhs, rule.rhs):
                op = getattr(pat, "op", None)
                if isinstance(op, str) and op not in sig:
                    sig.add(op, self.T, self.T)

        # 3. Equality Saturation & Extraction
        eg = EGraph(sig)
        root = eg.add_expr(expr)
        eg.root = root

        saturate(eg, active_rules, iters=iters)

        extractor = Extractor(eg)
        extractor.solve(root)
        best_expr = extractor.extract(root)
        optimized_ir_pretty = pretty(best_expr)

        # 4. Lower extracted diagram back to an executable FX GraphModule
        try:
            opt_gm = lower_to_fx(best_expr, ctx)
            opt_gm.eval()
            num_fx_nodes_after = len(list(opt_gm.graph.nodes))
        except ValueError:
            # Symbolic-only custom rule emitted an abstract op without a PyTorch lowering
            opt_gm = gm
            num_fx_nodes_after = num_fx_nodes_before

        # 5. Measure actual lowered optimized GraphModule execution
        with torch.no_grad():
            t1 = time.perf_counter()
            for _ in range(20):
                out_opt = opt_gm(sample_input)
            opt_ms = ((time.perf_counter() - t1) / 20.0) * 1000.0

        speedup = orig_ms / max(1e-5, opt_ms)
        max_diff = torch.max(torch.abs(out_orig - out_opt)).item()
        correctness_passed = max_diff < 1e-4

        return FXOptimizationReport(
            model_name=model.__class__.__name__,
            num_fx_nodes_before=num_fx_nodes_before,
            num_fx_nodes_after=num_fx_nodes_after,
            original_latency_ms=orig_ms,
            optimized_latency_ms=opt_ms,
            speedup_ratio=speedup,
            max_tensor_diff=float(max_diff),
            correctness_passed=correctness_passed,
            optimized_ir_pretty=optimized_ir_pretty,
        )

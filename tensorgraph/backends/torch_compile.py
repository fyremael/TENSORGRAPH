"""
TENSORGRAPH: End-to-End PyTorch FX Optimizer & `torch.compile` Backend.
=======================================================================
Connects the full compilation pipeline:

    PyTorch nn.Module / fx.GraphModule
      -> lift_fx_with_context (FrontierLifter)
      -> EGraph equality saturation (algebraic + module-folding 2-morphisms)
      -> Extractor (cost-optimal term extraction)
      -> lower_to_fx (symbolic diagram lowering to executable fx.GraphModule)
      -> optional downstream backend (e.g., eager, inductor, cudagraphs)
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ..egraph import EGraph
from ..egraph.extract import Extractor, default_cost
from ..egraph.saturation import saturate
from ..ir import Expr, normalize, pretty
from ..library.fx_rewrites import (
    attention_associativity_rewrites,
    default_fx_rewrites,
    make_attention_assoc_cost,
)
from ..rewrite.rule import Rewrite
from ..signature import Signature
from ..types import Obj
from .fx_dag import FXContext, lift_fx_with_context, lower_to_fx


@dataclass
class OptimizationResult:
    """Result of an end-to-end FX -> E-Graph -> FX optimization pass."""

    graph_module: Any  # torch.fx.GraphModule
    expr_before: Expr
    expr_after: Expr
    nodes_before: int
    nodes_after: int
    eclasses: int
    merges: int
    context: FXContext

    @property
    def ir_before(self) -> str:
        return pretty(self.expr_before)

    @property
    def ir_after(self) -> str:
        return pretty(self.expr_after)


def _count_compute_nodes(gm) -> int:
    return sum(1 for n in gm.graph.nodes if n.op not in ("placeholder", "output"))


def optimize_fx_module(
    gm,
    extra_rules: Sequence[Rewrite] = (),
    rules: Sequence[Rewrite] | None = None,
    iters: int = 8,
    max_applications: int = 500,
    max_nodes: int = 1_500,
    cost_fn: Callable[[Any], int] | None = None,
) -> OptimizationResult:
    """Optimize a `torch.fx.GraphModule` through TENSORGRAPH equality saturation.

    Args:
        gm: Input `torch.fx.GraphModule`.
        extra_rules: Additional domain-specific `Rewrite` rules appended to defaults.
        rules: Explicit rule list (overrides defaults if provided).
        iters: Maximum equality saturation iterations.
        max_applications: Cap on rewrite applications per iteration.
        cost_fn: Optional ENode local cost function for extraction.

    Returns:
        `OptimizationResult` containing the runnable optimized `fx.GraphModule`.
    """
    T = Obj("Tensor")
    sig = Signature()
    expr_before, ctx = lift_fx_with_context(gm, sig, T)

    active_rules = list(rules) if rules is not None else default_fx_rewrites(ctx)
    if extra_rules:
        active_rules.extend(extra_rules)

    # Register any Box ops referenced by custom rules that weren't in the input graph
    eg = EGraph(sig)
    root = eg.add_expr(expr_before)
    eg.root = root

    saturate(
        eg,
        active_rules,
        iters=iters,
        max_applications=max_applications,
        max_nodes=max_nodes,
    )

    extractor = Extractor(eg, local_cost=cost_fn or default_cost)
    extractor.solve(root)
    expr_after = normalize(extractor.extract(root))

    opt_gm = lower_to_fx(expr_after, ctx)

    return OptimizationResult(
        graph_module=opt_gm,
        expr_before=expr_before,
        expr_after=expr_after,
        nodes_before=_count_compute_nodes(gm),
        nodes_after=_count_compute_nodes(opt_gm),
        eclasses=len(eg.nodes),
        merges=len(eg.merge_log),
        context=ctx,
    )


def optimize_model(
    model,
    extra_rules: Sequence[Rewrite] = (),
    rules: Sequence[Rewrite] | None = None,
    iters: int = 8,
    max_applications: int = 500,
    max_nodes: int = 1_500,
    cost_fn: Callable[[Any], int] | None = None,
) -> OptimizationResult:
    """Trace an `nn.Module` with `torch.fx.symbolic_trace` and optimize it end-to-end."""
    import torch.fx as fx

    gm = model if isinstance(model, fx.GraphModule) else fx.symbolic_trace(model)
    return optimize_fx_module(
        gm,
        extra_rules=extra_rules,
        rules=rules,
        iters=iters,
        max_applications=max_applications,
        max_nodes=max_nodes,
        cost_fn=cost_fn,
    )


def optimize_module_blocks(
    model,
    block_types: tuple[type, ...],
    extra_rules: Sequence[Rewrite] = (),
    rules: Sequence[Rewrite] | None = None,
    iters: int = 10,
    max_applications: int = 500,
    max_nodes: int = 1_500,
    cost_fn: Callable[[Any], int] | None = None,
):
    """Optimize a deep multi-layer `nn.Module` by compiling each matching block independently.

    Returns a deep copy of `model` with every submodule whose type matches `block_types`
    replaced by its TENSORGRAPH-optimized `fx.GraphModule`, along with aggregate stats.
    This scales linearly O(L) across 12-64+ layer models in milliseconds.
    """
    import copy

    opt_model = copy.deepcopy(model)
    results: list[OptimizationResult] = []

    def _replace_recursive(parent) -> None:
        for name, child in list(parent.named_children()):
            if isinstance(child, block_types):
                res = optimize_model(
                    child,
                    extra_rules=extra_rules,
                    rules=rules,
                    iters=iters,
                    max_applications=max_applications,
                    max_nodes=max_nodes,
                    cost_fn=cost_fn,
                )
                setattr(parent, name, res.graph_module)
                results.append(res)
            else:
                _replace_recursive(child)

    _replace_recursive(opt_model)
    return opt_model, results


def _infer_seq_and_dim(example_inputs: Any) -> tuple[int, int] | None:
    """Infer (seq_len, head_dim) from example tensor inputs when present."""
    tensors = example_inputs if isinstance(example_inputs, (tuple, list)) else (example_inputs,)
    for t in tensors:
        if hasattr(t, "shape") and len(t.shape) >= 3:
            return int(t.shape[-2]), int(t.shape[-1])
    return None


def optimize(
    model,
    example_inputs: Any = None,
    *,
    block_types: tuple[type, ...] | None = None,
    extra_rules: Sequence[Rewrite] = (),
    rules: Sequence[Rewrite] | None = None,
    iters: int = 10,
    max_applications: int = 500,
    max_nodes: int = 1_500,
    cost_fn: Callable[..., int] | None = None,
    seq_len: int | None = None,
    head_dim: int | None = None,
    verify: bool = True,
    atol: float = 1e-3,
    rtol: float = 1e-2,
    compile_inductor: bool = False,
):
    """One-line entry point to algebraically optimize a PyTorch `nn.Module`.

    Automatically infers `(seq_len, head_dim)` from `example_inputs` to enable
    shape-aware linear-attention associativity (`(Q @ K^T) @ V <-> Q @ (K^T @ V)`),
    applies parameter folding (`Linear+Linear`, `LoRA` residual merging, `Conv2d+BN2d`,
    parallel SwiGLU/QKV `Linear` fusion), verifies numerical parity via `torch.allclose`,
    and optionally chains `torch.compile(..., mode="default")` (Inductor).
    """
    import time
    import torch

    inferred = _infer_seq_and_dim(example_inputs) if example_inputs is not None else None
    eff_seq = seq_len if seq_len is not None else (inferred[0] if inferred else None)
    eff_dim = head_dim if head_dim is not None else (inferred[1] if inferred else None)

    active_extra = list(extra_rules)
    eff_cost = cost_fn
    if eff_seq is not None and eff_dim is not None:
        if rules is None:
            active_extra.extend(attention_associativity_rewrites())
        if eff_cost is None:
            eff_cost = make_attention_assoc_cost(seq_len=eff_seq, head_dim=eff_dim)

    t0 = time.perf_counter()
    if block_types is not None:
        opt_model, results = optimize_module_blocks(
            model,
            block_types=block_types,
            extra_rules=active_extra,
            rules=rules,
            iters=iters,
            max_applications=max_applications,
            max_nodes=max_nodes,
            cost_fn=eff_cost,
        )
        nodes_before = sum(r.nodes_before for r in results)
        nodes_after = sum(r.nodes_after for r in results)
    else:
        res = optimize_model(
            model,
            extra_rules=active_extra,
            rules=rules,
            iters=iters,
            max_applications=max_applications,
            max_nodes=max_nodes,
            cost_fn=eff_cost,
        )
        opt_model = res.graph_module
        results = [res]
        nodes_before = res.nodes_before
        nodes_after = res.nodes_after
    compile_ms = (time.perf_counter() - t0) * 1000.0

    max_diff: float | None = None
    if verify and example_inputs is not None:
        args = example_inputs if isinstance(example_inputs, (tuple, list)) else (example_inputs,)
        with torch.no_grad():
            y_ref = model(*args)
            y_opt = opt_model(*args)
            if isinstance(y_ref, torch.Tensor) and isinstance(y_opt, torch.Tensor):
                max_diff = float((y_ref - y_opt).abs().max().item())
                if not torch.allclose(y_ref, y_opt, atol=atol, rtol=rtol):
                    raise AssertionError(
                        f"TENSORGRAPH numerical verification failed: max_diff={max_diff:.3e} "
                        f"(atol={atol}, rtol={rtol})"
                    )

    opt_model.tg_report = {
        "nodes_before": nodes_before,
        "nodes_after": nodes_after,
        "blocks_optimized": len(results),
        "compile_ms": compile_ms,
        "max_diff": max_diff,
        "seq_len": eff_seq,
        "head_dim": eff_dim,
    }

    if compile_inductor:
        compiled = torch.compile(opt_model, mode="default")
        return compiled

    return opt_model


def make_tensorgraph_backend(
    extra_rules: Sequence[Rewrite] = (),
    rules: Sequence[Rewrite] | None = None,
    iters: int = 8,
    max_applications: int = 500,
    max_nodes: int = 1_500,
    cost_fn: Callable[[Any], int] | None = None,
    downstream: str | Callable[..., Any] | None = None,
    on_optimized: Callable[[OptimizationResult], None] | None = None,
) -> Callable[..., Any]:
    """Create a custom backend callable for `torch.compile(model, backend=...)`.

    Example:
        ```python
        backend = make_tensorgraph_backend()
        compiled = torch.compile(model, backend=backend)
        y = compiled(x)
        ```
    """

    def tensorgraph_backend(gm, example_inputs):
        result = optimize_fx_module(
            gm,
            extra_rules=extra_rules,
            rules=rules,
            iters=iters,
            max_applications=max_applications,
            max_nodes=max_nodes,
            cost_fn=cost_fn,
        )
        if on_optimized is not None:
            on_optimized(result)

        opt_gm = result.graph_module
        if downstream is None:
            return opt_gm.forward

        if callable(downstream):
            return downstream(opt_gm, example_inputs)

        import torch

        return torch.compile(opt_gm, backend=downstream)

    return tensorgraph_backend

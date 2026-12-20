"""
TENSORGRAPH Library: Gated DeltaNet & Gated Linear Attention (GLA) Compiler Pack.
=================================================================================
Targets modern linear-attention / SSM hybrid architectures (Qwen3-Next, Kimi-Linear,
Gated DeltaNet, GLA, RetNet) with three synergistic optimizations:

  1. Universal LoRA Residual Merging (via E-Graph `ParallelLinearAddFold` + `LinearLinearFold`)
     collapsing `base(x) + lora_up(lora_down(x))` into a single `nn.Linear`.
  2. Shape-Aware Linear-Attention / DeltaNet Associativity (via E-Graph 2-morphisms)
     rewriting quadratic `(Q @ K^T) @ V` into linear `Q @ (K^T @ V)` when `seq_len > head_dim`.
  3. N-Way Parallel Projection Fusion (`fuse_parallel_linears_fx`)
     fusing arbitrary k-way parallel `nn.Linear` projections sharing an input wire
     (2-way SwiGLU `gate+up`, 3-way `QKV`, 4-way `QKVG`, 5-way DeltaNet `QKVGB`)
     into a single wider GEMM + `torch.split`.
"""
from __future__ import annotations

import copy
import operator
import time
from dataclasses import dataclass
from typing import Any

from ..backends.torch_compile import optimize, optimize_module_blocks
from ..library.fx_rewrites import (
    attention_associativity_rewrites,
    make_attention_assoc_cost,
)


@dataclass
class DeltaNetOptimizationSummary:
    """Summary metrics from compiling a Gated DeltaNet / GLA hybrid model."""

    lora_branches_merged: int
    parallel_gemm_groups_fused: int
    total_gemms_before: int
    total_gemms_after: int
    attn_layers_reordered: int
    compile_ms: float
    max_diff: float | None = None


def fuse_parallel_linears_fx(gm) -> tuple[Any, int, int]:
    """Fuse all k-way (k >= 2) parallel `nn.Linear` calls sharing the same input FX node.

    Example:
        q = q_proj(h); k = k_proj(h); v = v_proj(h); g = g_proj(h); b = b_proj(h)
      becomes:
        fused = _tg_fused_5way_linear(h)
        q, k, v, g, b = torch.split(fused, [d_q, d_k, d_v, d_g, d_b], dim=-1)

    Returns:
        (optimized_gm, groups_fused, gemms_eliminated)
    """
    import torch
    import torch.nn as nn

    modules = dict(gm.named_modules())
    # Group call_module(nn.Linear) nodes by their single positional input FX node
    groups: dict[Any, list[Any]] = {}
    for node in gm.graph.nodes:
        if node.op != "call_module" or len(node.args) != 1 or node.kwargs:
            continue
        mod = modules.get(str(node.target))
        if not isinstance(mod, nn.Linear):
            continue
        inp = node.args[0]
        if hasattr(inp, "op"):
            groups.setdefault(inp, []).append(node)

    groups_fused = 0
    gemms_eliminated = 0
    counter = 0

    for inp_node, linear_nodes in groups.items():
        if len(linear_nodes) < 2:
            continue

        mods = [modules[str(n.target)] for n in linear_nodes]
        in_features = mods[0].in_features
        dtype = mods[0].weight.dtype
        device = mods[0].weight.device
        if not all(
            m.in_features == in_features and m.weight.dtype == dtype and m.weight.device == device
            for m in mods
        ):
            continue

        split_sizes = [m.out_features for m in mods]
        total_out = sum(split_sizes)
        has_bias = any(m.bias is not None for m in mods)

        fused = nn.Linear(in_features, total_out, bias=has_bias, device=device, dtype=dtype)
        with torch.no_grad():
            fused.weight.copy_(torch.cat([m.weight for m in mods], dim=0))
            if has_bias:
                biases = [
                    m.bias
                    if m.bias is not None
                    else torch.zeros(m.out_features, device=device, dtype=dtype)
                    for m in mods
                ]
                fused.bias.copy_(torch.cat(biases, dim=0))

        counter += 1
        target_name = f"_tg_fused_{len(mods)}way_linear_{counter}"
        setattr(gm, target_name, fused)

        # Insert fused GEMM + split right before the first consumer in topological order
        first_node = linear_nodes[0]
        with gm.graph.inserting_before(first_node):
            fused_node = gm.graph.call_module(target_name, args=(inp_node,))
            splits_node = gm.graph.call_function(
                torch.split, args=(fused_node, split_sizes), kwargs={"dim": -1}
            )
            for idx, orig_node in enumerate(linear_nodes):
                item_node = gm.graph.call_function(operator.getitem, args=(splits_node, idx))
                orig_node.replace_all_uses_with(item_node)

        for orig_node in linear_nodes:
            gm.graph.erase_node(orig_node)

        groups_fused += 1
        gemms_eliminated += len(mods) - 1

    if groups_fused > 0:
        gm.graph.eliminate_dead_code()
        gm.graph.lint()
        gm.recompile()

    return gm, groups_fused, gemms_eliminated


def _count_linear_modules(model) -> int:
    import torch.nn as nn

    return sum(1 for m in model.modules() if isinstance(m, nn.Linear))


def optimize_deltanet(
    model,
    example_inputs: Any = None,
    *,
    lora_block_types: tuple[type, ...] = (),
    attn_block_types: tuple[type, ...] = (),
    projection_block_types: tuple[type, ...] = (),
    seq_len: int | None = None,
    head_dim: int | None = None,
    verify: bool = True,
    atol: float = 1e-2,
    rtol: float = 2e-2,
    compile_inductor: bool = False,
):
    """Full end-to-end compiler pipeline for Gated DeltaNet / GLA Hybrid LLMs.

    Stage 1: E-Graph LoRA residual merging (`base + BA -> MergedLinear`) across `lora_block_types`.
    Stage 2: E-Graph shape-aware linear-attention associativity across `attn_block_types`.
    Stage 3: N-way parallel projection fusion (`Q, K, V, Gate, Beta` + SwiGLU `gate, up`)
             across `projection_block_types` (or the whole model if empty).
    Stage 4: Optional `torch.allclose` numerical verification and `torch.compile(Inductor)`.
    """
    import torch
    import torch.fx as fx

    t0 = time.perf_counter()
    gemms_before = _count_linear_modules(model)

    opt_model = copy.deepcopy(model)
    lora_merged = 0
    attn_reordered = 0

    # Stage 1: Merge LoRA residual branches via E-Graph saturation
    if lora_block_types:
        opt_model, lora_results = optimize_module_blocks(
            opt_model,
            block_types=lora_block_types,
            iters=12,
        )
        lora_merged = len(lora_results)

    # Stage 2: Re-associate linear-attention / DeltaNet matrix chains via shape-aware E-Graph
    if attn_block_types:
        eff_seq = seq_len
        eff_dim = head_dim
        if (eff_seq is None or eff_dim is None) and example_inputs is not None:
            t = example_inputs[0] if isinstance(example_inputs, (tuple, list)) else example_inputs
            if hasattr(t, "shape") and len(t.shape) >= 3:
                eff_seq = eff_seq or int(t.shape[-2])
                eff_dim = eff_dim or int(t.shape[-1])
        if eff_seq is not None and eff_dim is not None:
            opt_model, attn_results = optimize_module_blocks(
                opt_model,
                block_types=attn_block_types,
                rules=attention_associativity_rewrites(),
                iters=4,
                cost_fn=make_attention_assoc_cost(seq_len=eff_seq, head_dim=eff_dim),
            )
            attn_reordered = len(attn_results)

    # Stage 3: N-way parallel projection fusion (QKVGB + SwiGLU gate+up)
    groups_fused_total = 0
    gemms_eliminated_total = 0

    if projection_block_types:
        def _fuse_recursive(parent) -> None:
            nonlocal groups_fused_total, gemms_eliminated_total
            for name, child in list(parent.named_children()):
                if isinstance(child, projection_block_types):
                    gm = child if isinstance(child, fx.GraphModule) else fx.symbolic_trace(child)
                    gm, g_fused, g_elim = fuse_parallel_linears_fx(gm)
                    setattr(parent, name, gm)
                    groups_fused_total += g_fused
                    gemms_eliminated_total += g_elim
                else:
                    _fuse_recursive(child)

        _fuse_recursive(opt_model)
    elif not lora_block_types and not attn_block_types:
        # Standalone single-block trace + optimize
        opt_model = optimize(
            opt_model,
            example_inputs=example_inputs,
            seq_len=seq_len,
            head_dim=head_dim,
            verify=False,
        )
        opt_model, g_fused, g_elim = fuse_parallel_linears_fx(opt_model)
        groups_fused_total += g_fused
        gemms_eliminated_total += g_elim

    compile_ms = (time.perf_counter() - t0) * 1000.0
    gemms_after = max(1, gemms_before - (lora_merged * 2) - gemms_eliminated_total)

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
                        f"DeltaNet verification failed: max_diff={max_diff:.3e} "
                        f"(atol={atol}, rtol={rtol})"
                    )

    opt_model.tg_deltanet_summary = DeltaNetOptimizationSummary(
        lora_branches_merged=lora_merged,
        parallel_gemm_groups_fused=groups_fused_total,
        total_gemms_before=gemms_before,
        total_gemms_after=gemms_after,
        attn_layers_reordered=attn_reordered,
        compile_ms=compile_ms,
        max_diff=max_diff,
    )

    if compile_inductor:
        return torch.compile(opt_model, mode="default")
    return opt_model

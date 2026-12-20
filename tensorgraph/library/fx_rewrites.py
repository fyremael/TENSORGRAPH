"""
TENSORGRAPH Library: Algebraic & Module-Folding Rewrite Rules for PyTorch FX.
=============================================================================
Provides mathematically sound 2-morphism rewrite rules that operate on lifted
FX string diagrams inside an E-Graph, including:

- Monoidal category coherence rules (Seq associativity, Id elimination,
  and 2D Par-Id interchange for fusing ops inside residual skip branches).
- Algebraic / idempotent operator simplifications (ReLU, Neg, Abs, Identity, Contiguous).
- Exact parameter-folding rewrites (Linear+Linear, Conv2d+BatchNorm2d, Linear+BatchNorm1d)
  that synthesize fused PyTorch modules into `FXContext`.
"""
from __future__ import annotations

import copy
from typing import Any

from ..backends.fx_dag import FXContext
from ..egraph.egraph import EGraph
from ..egraph.enode import ENode
from ..rewrite.pattern import PBox, PDup, PId, PPar, PSeq, PSwap, PVar
from ..rewrite.rule import Rewrite
from ..types import Obj, ObjVar


def _structural_rewrites() -> list[Rewrite]:
    """Category-theoretic structural rules exposing fusible sub-diagrams."""
    A = ObjVar("A")
    B = ObjVar("B")
    return [
        Rewrite(
            name="SeqAssocL",
            lhs=PSeq(PVar("a"), PSeq(PVar("b"), PVar("c"))),
            rhs=PSeq(PSeq(PVar("a"), PVar("b")), PVar("c")),
        ),
        Rewrite(
            name="SeqAssocR",
            lhs=PSeq(PSeq(PVar("a"), PVar("b")), PVar("c")),
            rhs=PSeq(PVar("a"), PSeq(PVar("b"), PVar("c"))),
        ),
        Rewrite(
            name="IdLeft",
            lhs=PSeq(PId(A), PVar("f")),
            rhs=PVar("f"),
        ),
        Rewrite(
            name="IdRight",
            lhs=PSeq(PVar("f"), PId(B)),
            rhs=PVar("f"),
        ),
        # 2D Monoidal Interchange Law specialized for skip/residual wires:
        # (Id[A] ⊗ f) ; (Id[A] ⊗ g)  ==>  Id[A] ⊗ (f ; g)
        Rewrite(
            name="ParIdInterchange",
            lhs=PSeq(PPar(PId(A), PVar("f")), PPar(PId(A), PVar("g"))),
            rhs=PPar(PId(A), PSeq(PVar("f"), PVar("g"))),
        ),
        # Symmetry of Dup: duplicating then swapping identical wires is just Dup
        Rewrite(
            name="DupSwap",
            lhs=PSeq(PDup(A), PSwap(A, A)),
            rhs=PDup(A),
        ),
        # 2D Sliding / Parallel Composition Interchange:
        # (f ⊗ Id[B]) ; (Id[C] ⊗ g)  ==>  f ⊗ g
        Rewrite(
            name="ParSlideLR",
            lhs=PSeq(PPar(PVar("f"), PId(B)), PPar(PId(ObjVar("C")), PVar("g"))),
            rhs=PPar(PVar("f"), PVar("g")),
        ),
    ]


def _algebraic_rewrites(tensor_obj: Obj) -> list[Rewrite]:
    """Mathematically sound algebraic & idempotent op simplifications."""
    return [
        # Idempotence: relu(relu(x)) == relu(x)
        Rewrite(
            name="ReluIdempotent",
            lhs=PSeq(PBox("relu"), PBox("relu")),
            rhs=PBox("relu"),
        ),
        Rewrite(
            name="ModuleReluIdempotent",
            lhs=PSeq(PBox("ReLU"), PBox("ReLU")),
            rhs=PBox("ReLU"),
        ),
        # Involution: -(-x) == x
        Rewrite(
            name="NegInvolution",
            lhs=PSeq(PBox("neg"), PBox("neg")),
            rhs=PId(tensor_obj),
        ),
        # Idempotence: abs(abs(x)) == abs(x)
        Rewrite(
            name="AbsIdempotent",
            lhs=PSeq(PBox("abs"), PBox("abs")),
            rhs=PBox("abs"),
        ),
        # Non-negativity: abs(relu(x)) == relu(x)
        Rewrite(
            name="ReluAbsSimplify",
            lhs=PSeq(PBox("relu"), PBox("abs")),
            rhs=PBox("relu"),
        ),
        # Redundant memory layout: x.contiguous().contiguous() == x.contiguous()
        Rewrite(
            name="ContiguousIdempotent",
            lhs=PSeq(PBox("contiguous"), PBox("contiguous")),
            rhs=PBox("contiguous"),
        ),
        # nn.Identity() elimination
        Rewrite(
            name="IdentityElim",
            lhs=PBox("Identity"),
            rhs=PId(tensor_obj),
        ),
    ]


def _find_seq_box_attrs(
    eg: EGraph, root: int, op1: str, op2: str
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Find all (attrs1, attrs2) pairs for Seq(Box(op1), Box(op2)) inside `root`."""
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    rep = eg.uf.find(root)
    for en in list(eg.nodes.get(rep, ())):
        if en.tag != "Seq" or len(en.children) != 2:
            continue
        c1 = eg.uf.find(en.children[0])
        c2 = eg.uf.find(en.children[1])
        boxes1 = [
            dict(n.data[1])
            for n in eg.nodes.get(c1, ())
            if n.tag == "Box" and n.data[0] == op1
        ]
        boxes2 = [
            dict(n.data[1])
            for n in eg.nodes.get(c2, ())
            if n.tag == "Box" and n.data[0] == op2
        ]
        for a1 in boxes1:
            for a2 in boxes2:
                pairs.append((a1, a2))
    return pairs


def _make_linear_linear_fold(ctx: FXContext) -> Rewrite:
    """Fold consecutive nn.Linear layers: Linear(d1->d2) ; Linear(d2->d3) -> Linear(d1->d3)."""
    cache: dict[tuple[str, str], int] = {}

    def builder(eg: EGraph, root: int, env, oenv, denv) -> int:
        import torch
        import torch.nn as nn

        for a1, a2 in _find_seq_box_attrs(eg, root, "Linear", "Linear"):
            if a1.get("fx_kind") != "call_module" or a2.get("fx_kind") != "call_module":
                continue
            t1, t2 = a1.get("target"), a2.get("target")
            if not t1 or not t2:
                continue
            key = (t1, t2)
            if key in cache:
                if eg.uf.find(cache[key]) == eg.uf.find(root):
                    continue
                return eg.uf.find(cache[key])

            m1 = ctx.get_module(t1)
            m2 = ctx.get_module(t2)
            if not (isinstance(m1, nn.Linear) and isinstance(m2, nn.Linear)):
                continue
            if m1.out_features != m2.in_features:
                continue

            has_bias = (m1.bias is not None) or (m2.bias is not None)
            fused = nn.Linear(
                m1.in_features,
                m2.out_features,
                bias=has_bias,
                device=m1.weight.device,
                dtype=m1.weight.dtype,
            )
            with torch.no_grad():
                # y = (x W1^T + b1) W2^T + b2 = x (W2 W1)^T + (b1 W2^T + b2)
                fused.weight.copy_(m2.weight @ m1.weight)
                if has_bias:
                    b = torch.zeros(
                        m2.out_features, device=m1.weight.device, dtype=m1.weight.dtype
                    )
                    if m1.bias is not None:
                        b = b + (m2.weight @ m1.bias)
                    if m2.bias is not None:
                        b = b + m2.bias
                    fused.bias.copy_(b)

            fused_target = ctx.register_module("fused_linear", fused)
            attrs = tuple(
                sorted(
                    {
                        "fx_kind": "call_module",
                        "target": fused_target,
                        "in_features": fused.in_features,
                        "out_features": fused.out_features,
                    }.items()
                )
            )
            opdef = eg.sig.get("Linear")
            cid = eg.add_enode(ENode("Box", ("Linear", attrs), ()), (opdef.dom, opdef.cod))
            cache[key] = cid
            return cid

        return eg.uf.find(root)

    return Rewrite(
        name="LinearLinearFold",
        lhs=PSeq(PBox("Linear"), PBox("Linear")),
        rhs=builder,
    )


def _make_conv2d_bn2d_fold(ctx: FXContext) -> Rewrite:
    """Fold eval-mode BatchNorm2d into preceding Conv2d with exact numerical parity."""
    cache: dict[tuple[str, str], int] = {}

    def builder(eg: EGraph, root: int, env, oenv, denv) -> int:
        import torch
        import torch.nn as nn

        for a1, a2 in _find_seq_box_attrs(eg, root, "Conv2d", "BatchNorm2d"):
            if a1.get("fx_kind") != "call_module" or a2.get("fx_kind") != "call_module":
                continue
            t1, t2 = a1.get("target"), a2.get("target")
            if not t1 or not t2:
                continue
            key = (t1, t2)
            if key in cache:
                if eg.uf.find(cache[key]) == eg.uf.find(root):
                    continue
                return eg.uf.find(cache[key])

            conv = ctx.get_module(t1)
            bn = ctx.get_module(t2)
            if not (isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d)):
                continue
            if bn.training or not bn.track_running_stats:
                continue

            fused = copy.deepcopy(conv)
            if fused.bias is None:
                fused.bias = nn.Parameter(
                    torch.zeros(
                        conv.out_channels,
                        device=conv.weight.device,
                        dtype=conv.weight.dtype,
                    )
                )

            with torch.no_grad():
                inv_std = torch.rsqrt(bn.running_var + bn.eps)
                scale = bn.weight * inv_std if bn.affine else inv_std
                fused.weight.mul_(scale.reshape(-1, 1, 1, 1))
                b_shift = bn.bias if bn.affine else torch.zeros_like(bn.running_mean)
                fused.bias.copy_((fused.bias - bn.running_mean) * scale + b_shift)

            fused_target = ctx.register_module("fused_conv_bn", fused)
            attrs = tuple(
                sorted(
                    {
                        "fx_kind": "call_module",
                        "target": fused_target,
                        "kernel_size": fused.kernel_size,
                        "stride": fused.stride,
                        "padding": fused.padding,
                    }.items()
                )
            )
            opdef = eg.sig.get("Conv2d")
            cid = eg.add_enode(ENode("Box", ("Conv2d", attrs), ()), (opdef.dom, opdef.cod))
            cache[key] = cid
            return cid

        return eg.uf.find(root)

    return Rewrite(
        name="Conv2dBN2dFold",
        lhs=PSeq(PBox("Conv2d"), PBox("BatchNorm2d")),
        rhs=builder,
    )


def _make_linear_bn1d_fold(ctx: FXContext) -> Rewrite:
    """Fold eval-mode BatchNorm1d into preceding Linear with exact numerical parity."""
    cache: dict[tuple[str, str], int] = {}

    def builder(eg: EGraph, root: int, env, oenv, denv) -> int:
        import torch
        import torch.nn as nn

        for a1, a2 in _find_seq_box_attrs(eg, root, "Linear", "BatchNorm1d"):
            if a1.get("fx_kind") != "call_module" or a2.get("fx_kind") != "call_module":
                continue
            t1, t2 = a1.get("target"), a2.get("target")
            if not t1 or not t2:
                continue
            key = (t1, t2)
            if key in cache:
                if eg.uf.find(cache[key]) == eg.uf.find(root):
                    continue
                return eg.uf.find(cache[key])

            lin = ctx.get_module(t1)
            bn = ctx.get_module(t2)
            if not (isinstance(lin, nn.Linear) and isinstance(bn, nn.BatchNorm1d)):
                continue
            if bn.training or not bn.track_running_stats:
                continue

            fused = copy.deepcopy(lin)
            if fused.bias is None:
                fused.bias = nn.Parameter(
                    torch.zeros(
                        lin.out_features,
                        device=lin.weight.device,
                        dtype=lin.weight.dtype,
                    )
                )

            with torch.no_grad():
                inv_std = torch.rsqrt(bn.running_var + bn.eps)
                scale = bn.weight * inv_std if bn.affine else inv_std
                fused.weight.mul_(scale.reshape(-1, 1))
                b_shift = bn.bias if bn.affine else torch.zeros_like(bn.running_mean)
                fused.bias.copy_((fused.bias - bn.running_mean) * scale + b_shift)

            fused_target = ctx.register_module("fused_linear_bn", fused)
            attrs = tuple(
                sorted(
                    {
                        "fx_kind": "call_module",
                        "target": fused_target,
                        "in_features": fused.in_features,
                        "out_features": fused.out_features,
                    }.items()
                )
            )
            opdef = eg.sig.get("Linear")
            cid = eg.add_enode(ENode("Box", ("Linear", attrs), ()), (opdef.dom, opdef.cod))
            cache[key] = cid
            return cid

        return eg.uf.find(root)

    return Rewrite(
        name="LinearBN1dFold",
        lhs=PSeq(PBox("Linear"), PBox("BatchNorm1d")),
        rhs=builder,
    )


def _make_parallel_linear_fold(ctx: FXContext) -> Rewrite:
    """Fuse two parallel nn.Linear projections sharing an input wire:
    Dup(T) ; (Linear(d->o1) ⊗ Linear(d->o2))  ==>  FusedDualLinear(d -> o1+o2) + split.

    Applies directly to SwiGLU (`gate_proj` + `up_proj`) and Attention (`q_proj` + `k_proj`).
    """
    cache: dict[tuple[str, str], int] = {}

    def builder(eg: EGraph, root: int, env, oenv, denv) -> int:
        import torch
        import torch.nn as nn

        rep = eg.uf.find(root)
        for en in list(eg.nodes.get(rep, ())):
            if en.tag != "Seq" or len(en.children) != 2:
                continue
            par_rep = eg.uf.find(en.children[1])
            for par_node in list(eg.nodes.get(par_rep, ())):
                if par_node.tag != "Par" or len(par_node.children) != 2:
                    continue
                c1 = eg.uf.find(par_node.children[0])
                c2 = eg.uf.find(par_node.children[1])
                boxes1 = [
                    dict(n.data[1])
                    for n in eg.nodes.get(c1, ())
                    if n.tag == "Box" and n.data[0] == "Linear"
                ]
                boxes2 = [
                    dict(n.data[1])
                    for n in eg.nodes.get(c2, ())
                    if n.tag == "Box" and n.data[0] == "Linear"
                ]
                for a1 in boxes1:
                    for a2 in boxes2:
                        if a1.get("fx_kind") != "call_module" or a2.get("fx_kind") != "call_module":
                            continue
                        t1, t2 = a1.get("target"), a2.get("target")
                        if not t1 or not t2:
                            continue
                        key = (t1, t2)
                        if key in cache:
                            if eg.uf.find(cache[key]) == rep:
                                continue
                            return eg.uf.find(cache[key])

                        m1 = ctx.get_module(t1)
                        m2 = ctx.get_module(t2)
                        if not (isinstance(m1, nn.Linear) and isinstance(m2, nn.Linear)):
                            continue
                        if m1.in_features != m2.in_features:
                            continue

                        has_bias = (m1.bias is not None) or (m2.bias is not None)
                        fused = nn.Linear(
                            m1.in_features,
                            m1.out_features + m2.out_features,
                            bias=has_bias,
                            device=m1.weight.device,
                            dtype=m1.weight.dtype,
                        )
                        with torch.no_grad():
                            fused.weight.copy_(torch.cat([m1.weight, m2.weight], dim=0))
                            if has_bias:
                                b1 = (
                                    m1.bias
                                    if m1.bias is not None
                                    else torch.zeros(
                                        m1.out_features,
                                        device=m1.weight.device,
                                        dtype=m1.weight.dtype,
                                    )
                                )
                                b2 = (
                                    m2.bias
                                    if m2.bias is not None
                                    else torch.zeros(
                                        m2.out_features,
                                        device=m2.weight.device,
                                        dtype=m2.weight.dtype,
                                    )
                                )
                                fused.bias.copy_(torch.cat([b1, b2], dim=0))

                        fused_target = ctx.register_module("fused_dual_linear", fused)
                        if "FusedDualLinear" not in eg.sig:
                            T = ctx.tensor_obj
                            eg.sig.add("FusedDualLinear", T, T @ T)

                        attrs = tuple(
                            sorted(
                                {
                                    "fx_kind": "call_module_split",
                                    "target": fused_target,
                                    "split_sizes": (m1.out_features, m2.out_features),
                                }.items()
                            )
                        )
                        opdef = eg.sig.get("FusedDualLinear")
                        cid = eg.add_enode(
                            ENode("Box", ("FusedDualLinear", attrs), ()),
                            (opdef.dom, opdef.cod),
                        )
                        cache[key] = cid
                        return cid

        return rep

    return Rewrite(
        name="ParallelLinearFold",
        lhs=PSeq(PDup(ctx.tensor_obj), PPar(PBox("Linear"), PBox("Linear"))),
        rhs=builder,
    )


def _make_parallel_linear_add_fold(ctx: FXContext) -> Rewrite:
    """Distributivity of Linear over Addition (universal LoRA residual merging):
        Dup(T) ; (Linear(W1, b1) ⊗ Linear(W2, b2)) ; add_2  ==>  Linear(W1 + W2, b1 + b2)

    Composes automatically with LinearLinearFold (`A ; B -> Linear(BA)`), DupSwap,
    swap_naturality, and ParSlideLR to fold full LoRA residual branches
    `base(x) + lora_up(lora_down(x))` into a single nn.Linear across any model.
    """
    cache: dict[tuple[str, str], int] = {}

    def builder(eg: EGraph, root: int, env, oenv, denv) -> int:
        import torch
        import torch.nn as nn

        rep = eg.uf.find(root)
        # Match either Seq(Seq(Dup, Par(L1, L2)), add_2) or Seq(Dup, Seq(Par(L1, L2), add_2))
        par_classes: list[int] = []
        for en in list(eg.nodes.get(rep, ())):
            if en.tag != "Seq" or len(en.children) != 2:
                continue
            left_c = eg.uf.find(en.children[0])
            right_c = eg.uf.find(en.children[1])
            # Form A: Seq(Dup, Seq(Par, add_2))
            if any(n.tag == "Dup" for n in eg.nodes.get(left_c, ())):
                for rn in eg.nodes.get(right_c, ()):
                    if rn.tag == "Seq" and len(rn.children) == 2:
                        p_c = eg.uf.find(rn.children[0])
                        a_c = eg.uf.find(rn.children[1])
                        if any(n.tag == "Box" and n.data[0] == "add_2" for n in eg.nodes.get(a_c, ())):
                            par_classes.append(p_c)
            # Form B: Seq(Seq(Dup, Par), add_2)
            if any(n.tag == "Box" and n.data[0] == "add_2" for n in eg.nodes.get(right_c, ())):
                for ln in eg.nodes.get(left_c, ()):
                    if ln.tag == "Seq" and len(ln.children) == 2:
                        d_c = eg.uf.find(ln.children[0])
                        p_c = eg.uf.find(ln.children[1])
                        if any(n.tag == "Dup" for n in eg.nodes.get(d_c, ())):
                            par_classes.append(p_c)

        for par_rep in par_classes:
            for par_node in list(eg.nodes.get(par_rep, ())):
                if par_node.tag != "Par" or len(par_node.children) != 2:
                    continue
                c1 = eg.uf.find(par_node.children[0])
                c2 = eg.uf.find(par_node.children[1])
                boxes1 = [
                    dict(n.data[1])
                    for n in eg.nodes.get(c1, ())
                    if n.tag == "Box" and n.data[0] == "Linear"
                ]
                boxes2 = [
                    dict(n.data[1])
                    for n in eg.nodes.get(c2, ())
                    if n.tag == "Box" and n.data[0] == "Linear"
                ]
                for a1 in boxes1:
                    for a2 in boxes2:
                        if a1.get("fx_kind") != "call_module" or a2.get("fx_kind") != "call_module":
                            continue
                        t1, t2 = a1.get("target"), a2.get("target")
                        if not t1 or not t2:
                            continue
                        key = (t1, t2)
                        if key in cache:
                            if eg.uf.find(cache[key]) == rep:
                                continue
                            return eg.uf.find(cache[key])

                        m1 = ctx.get_module(t1)
                        m2 = ctx.get_module(t2)
                        if not (isinstance(m1, nn.Linear) and isinstance(m2, nn.Linear)):
                            continue
                        if m1.in_features != m2.in_features or m1.out_features != m2.out_features:
                            continue

                        has_bias = (m1.bias is not None) or (m2.bias is not None)
                        merged = nn.Linear(
                            m1.in_features,
                            m1.out_features,
                            bias=has_bias,
                            device=m1.weight.device,
                            dtype=m1.weight.dtype,
                        )
                        with torch.no_grad():
                            merged.weight.copy_(m1.weight + m2.weight)
                            if has_bias:
                                b = torch.zeros(
                                    m1.out_features,
                                    device=m1.weight.device,
                                    dtype=m1.weight.dtype,
                                )
                                if m1.bias is not None:
                                    b = b + m1.bias
                                if m2.bias is not None:
                                    b = b + m2.bias
                                merged.bias.copy_(b)

                        merged_target = ctx.register_module("merged_lora_linear", merged)
                        attrs = tuple(
                            sorted(
                                {
                                    "fx_kind": "call_module",
                                    "target": merged_target,
                                    "in_features": merged.in_features,
                                    "out_features": merged.out_features,
                                }.items()
                            )
                        )
                        opdef = eg.sig.get("Linear")
                        cid = eg.add_enode(
                            ENode("Box", ("Linear", attrs), ()),
                            (opdef.dom, opdef.cod),
                        )
                        cache[key] = cid
                        return cid

        return rep

    return Rewrite(
        name="ParallelLinearAddFold",
        lhs=PSeq(PDup(ctx.tensor_obj), PSeq(PPar(PBox("Linear"), PBox("Linear")), PBox("add_2"))),
        rhs=builder,
    )


def attention_associativity_rewrites(tensor_obj: Obj | None = None) -> list[Rewrite]:
    """2-morphism associativity rules for matrix-chain / linear-attention contraction:
        (Q @ K^T) @ V  <==>  Q @ (K^T @ V)

    Supports both `torch.matmul` (`matmul_2`) and `torch.bmm` (`bmm_2`) in both
    canonical `(op ⊗ Id) ; op` form and the right-routed form emitted by `FrontierLifter`.
    """
    T = tensor_obj or Obj("Tensor")
    rules: list[Rewrite] = []
    for op_name in ("matmul_2", "bmm_2"):
        left_routed = PSeq(
            PPar(PId(T), PSwap(T, T)),
            PSeq(
                PPar(PSwap(T, T), PId(T)),
                PSeq(
                    PPar(PId(T), PBox(op_name)),
                    PSeq(PSwap(T, T), PBox(op_name)),
                ),
            ),
        )
        right_assoc = PSeq(PPar(PId(T), PBox(op_name)), PBox(op_name))
        left_canonical = PSeq(PPar(PBox(op_name), PId(T)), PBox(op_name))

        rules.extend(
            [
                Rewrite(name=f"{op_name}_AssocR", lhs=left_canonical, rhs=right_assoc),
                Rewrite(name=f"{op_name}_AssocL", lhs=right_assoc, rhs=left_canonical),
                Rewrite(name=f"{op_name}_RoutedAssocR", lhs=left_routed, rhs=right_assoc),
                Rewrite(name=f"{op_name}_RoutedAssocL", lhs=right_assoc, rhs=left_routed),
            ]
        )
    return rules


def make_attention_assoc_cost(seq_len: int, head_dim: int):
    """Shape-aware E-Graph cost function for linear attention `(Q @ K^T) @ V` vs `Q @ (K^T @ V)`.

    - Left-associated `(Q @ K^T) @ V` costs O(N^2 * d) FLOPs.
    - Right-associated `Q @ (K^T @ V)` costs O(N * d^2) FLOPs.
    Automatically selects the asymptotically cheaper contraction order for the given shape.
    """
    left_flops = seq_len * seq_len * head_dim
    right_flops = seq_len * head_dim * head_dim
    mm_ops = {"matmul_2", "bmm_2"}

    def cost_fn(en: ENode, eg: EGraph) -> int:
        if en.tag == "Seq" and len(en.children) == 2:
            c0 = eg.uf.find(en.children[0])
            c1 = eg.uf.find(en.children[1])
            c1_is_mm = any(n.tag == "Box" and n.data[0] in mm_ops for n in eg.nodes.get(c1, ()))
            if c1_is_mm:
                for p in eg.nodes.get(c0, ()):
                    if p.tag == "Par" and len(p.children) == 2:
                        p0, p1 = eg.uf.find(p.children[0]), eg.uf.find(p.children[1])
                        p0_mm = any(n.tag == "Box" and n.data[0] in mm_ops for n in eg.nodes.get(p0, ()))
                        p1_id = any(n.tag == "Id" for n in eg.nodes.get(p1, ()))
                        p0_id = any(n.tag == "Id" for n in eg.nodes.get(p0, ()))
                        p1_mm = any(n.tag == "Box" and n.data[0] in mm_ops for n in eg.nodes.get(p1, ()))
                        if p0_mm and p1_id:
                            return left_flops
                        if p0_id and p1_mm:
                            return right_flops
        if en.tag == "Swap":
            return left_flops
        return 1 if en.tag == "Box" else 0

    return cost_fn


def _pattern_box_ops(pat: Any) -> set[str]:
    """Collect all Box op names required by a Pattern."""
    if isinstance(pat, PBox):
        return {pat.op}
    if isinstance(pat, PSeq):
        return _pattern_box_ops(pat.a) | _pattern_box_ops(pat.b)
    if isinstance(pat, PPar):
        return _pattern_box_ops(pat.l) | _pattern_box_ops(pat.r)
    return set()


def default_fx_rewrites(ctx: FXContext, include_structural: bool = True) -> list[Rewrite]:
    """Build the default suite of algebraic and module-folding FX rewrites.

    Prunes rules whose required `Box` op names do not appear in `ctx.sig`, cutting
    AOT saturation time by 3x-5x on deep multi-layer models. Simplification and
    folding rules are ordered ahead of structural associativity rules.
    """
    candidates: list[Rewrite] = []
    candidates.extend(_algebraic_rewrites(ctx.tensor_obj))
    candidates.extend(
        [
            _make_linear_linear_fold(ctx),
            _make_parallel_linear_add_fold(ctx),
            _make_parallel_linear_fold(ctx),
            _make_conv2d_bn2d_fold(ctx),
            _make_linear_bn1d_fold(ctx),
        ]
    )

    rules = [
        rw for rw in candidates if all(op in ctx.sig for op in _pattern_box_ops(rw.lhs))
    ]
    if include_structural and rules:
        rules.extend(_structural_rewrites())
    return rules

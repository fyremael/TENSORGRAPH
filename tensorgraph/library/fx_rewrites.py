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
from ..rewrite.pattern import PBox, PId, PPar, PSeq, PVar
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


def default_fx_rewrites(ctx: FXContext, include_structural: bool = True) -> list[Rewrite]:
    """Build the default suite of algebraic and module-folding FX rewrites.

    Simplification and folding rules are placed before structural associativity
    rules so reductions fire deterministically before `max_applications` is spent
    on re-association.
    """
    rules: list[Rewrite] = []
    rules.extend(_algebraic_rewrites(ctx.tensor_obj))
    rules.extend(
        [
            _make_linear_linear_fold(ctx),
            _make_conv2d_bn2d_fold(ctx),
            _make_linear_bn1d_fold(ctx),
        ]
    )
    if include_structural:
        rules.extend(_structural_rewrites())
    return rules

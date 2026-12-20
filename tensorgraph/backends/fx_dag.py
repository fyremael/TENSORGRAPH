"""
TENSORGRAPH: General DAG-aware PyTorch FX Lifter & Lowerer
==========================================================
Closes the end-to-end FX -> TENSORGRAPH IR -> E-Graph -> FX round-trip:

- `FrontierLifter` / `lift_fx_with_context`: Lifts general `torch.fx.GraphModule` DAGs
  (including `call_module`, `call_function`, `call_method`, `get_attr`, multi-input,
  multi-consumer residual/diamond topologies, and duplicate argument uses) into typed
  string diagrams with explicit `Swap`, `Dup`, and `Del` routing, while recording
  executable metadata in `FXContext`.
- `lower_to_fx`: Symbolically executes an extracted string diagram (`Seq`, `Par`, `Box`,
  `Id`, `Dup`, `Del`, `Swap`, `Iter`) over FX graph wires, eliminating routing overhead
  and reconstructing a runnable, linted `torch.fx.GraphModule`.
"""
from __future__ import annotations

import copy
import operator
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..ir import Box, Del, Dup, Expr, Id, Iter, Par, Seq, Swap, normalize
from ..signature import Signature
from ..types import Obj


def _require_torch():
    try:
        import torch  # noqa: F401
        import torch.fx as fx  # noqa: F401
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "torch is required for the FX backend."
        ) from e


def _make_hashable(val: Any) -> Any:
    """Convert nested lists/dicts/slices into hashable tuples for Box.attrs."""
    if isinstance(val, (int, float, str, bool, type(None))):
        return val
    if isinstance(val, (tuple, list)):
        return tuple(_make_hashable(v) for v in val)
    if isinstance(val, dict):
        return tuple(sorted((k, _make_hashable(v)) for k, v in val.items()))
    if isinstance(val, slice):
        return ("__slice__", val.start, val.stop, val.step)
    try:
        hash(val)
        return val
    except TypeError:
        return repr(val)


def _unfreeze_const(val: Any) -> Any:
    """Restore slices encoded by _make_hashable."""
    if isinstance(val, tuple):
        if len(val) == 4 and val[0] == "__slice__":
            return slice(val[1], val[2], val[3])
        return tuple(_unfreeze_const(v) for v in val)
    return val


@dataclass
class FXContext:
    """Executable metadata linking a lifted TENSORGRAPH IR diagram back to PyTorch FX."""

    sig: Signature
    tensor_obj: Obj
    root_module: Any  # torch.nn.Module owning submodules/buffers (deep-copied for isolation)
    input_names: list[str] = field(default_factory=list)
    output_is_tuple: bool = False
    fn_registry: dict[str, Callable[..., Any]] = field(default_factory=dict)
    _fn_reverse: dict[Any, str] = field(default_factory=dict)
    _synth_counter: int = 0

    def register_function(self, fn: Callable[..., Any]) -> str:
        """Register a Python callable and return a stable hashable key."""
        if fn in self._fn_reverse:
            return self._fn_reverse[fn]
        name = getattr(fn, "__name__", str(fn))
        key = f"fn_{len(self.fn_registry)}_{name}"
        self.fn_registry[key] = fn
        self._fn_reverse[fn] = key
        return key

    def register_module(self, prefix: str, module: Any) -> str:
        """Attach a newly synthesized (e.g., fused) nn.Module to root_module."""
        self._synth_counter += 1
        target = f"_tg_{prefix}_{self._synth_counter}"
        setattr(self.root_module, target, module)
        return target

    def get_module(self, target: str) -> Any:
        """Retrieve a submodule from root_module by dotted target path."""
        return self.root_module.get_submodule(target)


@dataclass
class NodeInfo:
    """Metadata for an FX node during lifting."""

    node: Any
    op_type: str
    op_name: str
    attrs: dict[str, Any]
    ref_count: int = 0


def _collect_arg_wires(args: tuple[Any, ...], node_map: dict[str, NodeInfo]) -> tuple[list[str], tuple[Any, ...]]:
    """Extract ordered FX node names from positional args and build a hashable template."""
    wires: list[str] = []
    template: list[Any] = []
    for arg in args:
        if hasattr(arg, "name") and arg.name in node_map:
            template.append(("__wire__", len(wires)))
            wires.append(arg.name)
        elif isinstance(arg, (list, tuple)) and any(
            hasattr(el, "name") and el.name in node_map for el in arg
        ):
            sub_tpl = []
            for el in arg:
                if hasattr(el, "name") and el.name in node_map:
                    sub_tpl.append(("__wire__", len(wires)))
                    wires.append(el.name)
                else:
                    sub_tpl.append(("__const__", _make_hashable(el)))
            template.append(("__seq__", tuple(sub_tpl)))
        else:
            template.append(("__const__", _make_hashable(arg)))
    return wires, tuple(template)


def _make_fanout(obj: Obj, count: int) -> Expr:
    """Emit a diagrammatic 1 -> count fanout using Id and Dup."""
    if count <= 0:
        return Del(obj)
    if count == 1:
        return Id(obj)
    if count == 2:
        return Dup(obj)
    # 1 -> 2 -> (1, count-1)
    return Seq(Dup(obj), Par(Id(obj), _make_fanout(obj, count - 1)))


def _obj_width(o: Obj) -> int:
    """Number of elementary wires in a tensor product object."""
    if o.is_tensor():
        return _obj_width(o.left) + _obj_width(o.right)
    if o.name == "I":
        return 0
    return 1


@dataclass
class FrontierLifter:
    """Lifts FX GraphModule to TENSORGRAPH IR using a frontier-based approach.

    Generates a linear diagrammatic term (Seq chain) with explicit routing
    (`Swap`), duplication (`Dup`), and cleanup (`Del`) of wires.
    """

    sig: Signature
    tensor_obj: Obj
    node_map: dict[str, NodeInfo] = field(default_factory=dict)
    context: FXContext | None = None

    def lift(self, gm) -> Expr:
        expr, _ = self.lift_with_context(gm)
        return expr

    def lift_with_context(self, gm) -> tuple[Expr, FXContext]:
        _require_torch()
        import torch.nn as nn

        # Deep-copy root module so weight-folding rewrites never mutate the user's original model
        root_copy = copy.deepcopy(gm)
        if not isinstance(root_copy, nn.Module):
            root_copy = nn.Module()

        ctx = FXContext(
            sig=self.sig,
            tensor_obj=self.tensor_obj,
            root_module=root_copy,
        )
        self.context = ctx
        self.node_map = {}

        # Phase 1: Analyze nodes, preserve executable metadata
        self._analyze_graph(gm, ctx)

        # Phase 2: Compute exact wire reference counts
        self._compute_ref_counts(gm)

        # Phase 3: Build linear diagrammatic term via frontier tracking
        expr = self._build_frontier_term(gm, ctx)
        return expr, ctx

    def _analyze_graph(self, gm, ctx: FXContext) -> None:
        modules = dict(gm.named_modules())

        for node in gm.graph.nodes:
            op_name = self._infer_op_name(node, modules)
            attrs = self._extract_attrs(node, modules, ctx)
            info = NodeInfo(
                node=node,
                op_type=node.op,
                op_name=op_name,
                attrs=attrs,
            )
            self.node_map[node.name] = info

    def _infer_op_name(self, node, modules: dict) -> str:
        if node.op == "placeholder":
            return "input"
        if node.op == "output":
            return "output"
        if node.op == "call_module":
            mod = modules.get(str(node.target))
            return type(mod).__name__ if mod else str(node.target)
        if node.op == "call_function":
            func = node.target
            if hasattr(func, "__name__"):
                return func.__name__
            return str(func).split(".")[-1].rstrip("'>")
        if node.op == "call_method":
            return str(node.target)
        if node.op == "get_attr":
            return f"get_attr:{node.target}"
        return f"unknown:{node.op}"

    def _extract_attrs(self, node, modules: dict, ctx: FXContext) -> dict[str, Any]:
        attrs: dict[str, Any] = {}
        if node.op == "call_module":
            target = str(node.target)
            attrs["fx_kind"] = "call_module"
            attrs["target"] = target
            mod = modules.get(target)
            if mod is not None:
                for k in ["in_features", "out_features", "kernel_size", "stride", "padding", "deltas"]:
                    if hasattr(mod, k):
                        attrs[k] = _make_hashable(getattr(mod, k))
        elif node.op == "call_function":
            attrs["fx_kind"] = "call_function"
            attrs["fn_key"] = ctx.register_function(node.target)
            if node.kwargs:
                attrs["fx_kwargs"] = _make_hashable(dict(node.kwargs))
        elif node.op == "call_method":
            attrs["fx_kind"] = "call_method"
            attrs["method"] = str(node.target)
            if node.kwargs:
                attrs["fx_kwargs"] = _make_hashable(dict(node.kwargs))
        elif node.op == "get_attr":
            attrs["fx_kind"] = "get_attr"
            attrs["target"] = str(node.target)
        return attrs

    def _compute_ref_counts(self, gm) -> None:
        for node in gm.graph.nodes:
            if node.op == "output":
                args = node.args[0] if node.args else ()
                if not isinstance(args, (list, tuple)):
                    args = (args,)
                for arg in args:
                    if hasattr(arg, "name") and arg.name in self.node_map:
                        self.node_map[arg.name].ref_count += 1
            else:
                wires, _ = _collect_arg_wires(node.args, self.node_map)
                for w in wires:
                    self.node_map[w].ref_count += 1

    def _build_frontier_term(self, gm, ctx: FXContext) -> Expr:
        frontier: list[tuple[str, Obj]] = []
        term_seq: list[Expr] = []

        def emit(e: Expr):
            term_seq.append(e)

        # 1. Initialize frontier with placeholders
        inputs = [n for n in gm.graph.nodes if n.op == "placeholder"]
        ctx.input_names = [inp.name for inp in inputs]
        for inp in inputs:
            frontier.append((inp.name, self.tensor_obj))

        # 2. Process nodes in topological order
        for node in gm.graph.nodes:
            if node.op == "placeholder":
                continue

            if node.op == "output":
                raw_out = node.args[0] if node.args else ()
                ctx.output_is_tuple = isinstance(raw_out, (list, tuple))
                args = raw_out if isinstance(raw_out, (list, tuple)) else (raw_out,)
                needed_names = [arg.name for arg in args if hasattr(arg, "name") and arg.name in self.node_map]

                self._route_to_end(frontier, needed_names, term_seq)

                unique_needed: list[str] = []
                for n in needed_names:
                    if n not in unique_needed:
                        unique_needed.append(n)

                num_needed = len(unique_needed)
                num_unneeded = len(frontier) - num_needed

                if num_unneeded > 0:
                    dels = [Del(obj) for _, obj in frontier[:num_unneeded]]
                    del_expr: Expr = dels[0]
                    for d in dels[1:]:
                        del_expr = Par(del_expr, d)

                    needed_ids = [Id(obj) for _, obj in frontier[num_unneeded:]]
                    full_expr = del_expr
                    for i_expr in needed_ids:
                        full_expr = Par(full_expr, i_expr)
                    emit(full_expr)

                return self._finalize_seq(term_seq)

            # Standard Node
            info = self.node_map[node.name]
            needed_inputs, arg_template = _collect_arg_wires(node.args, self.node_map)

            # Record arg_template only when non-wire constants or nested tuples are present
            has_non_plain_args = any(
                item[0] != "__wire__" for item in arg_template
            )
            if has_non_plain_args:
                info.attrs["fx_args"] = arg_template

            # Count how many times each unique wire is needed by THIS node
            unique_needed: list[str] = []
            use_counts: dict[str, int] = {}
            for name in needed_inputs:
                if name not in use_counts:
                    unique_needed.append(name)
                    use_counts[name] = 0
                use_counts[name] += 1

            # Route unique inputs to the rightmost positions of the frontier
            self._route_to_end(frontier, unique_needed, term_seq)

            num_unique = len(unique_needed)
            inputs_on_wire = frontier[-num_unique:] if num_unique > 0 else []
            frontier = frontier[: len(frontier) - num_unique] if num_unique > 0 else frontier

            dups_layer: list[Expr] = []
            next_frontier_segment: list[tuple[str, Obj]] = []
            current_stack: list[tuple[str, Obj]] = []

            for name, obj in inputs_on_wire:
                uses_here = use_counts[name]
                remaining = self.node_map[name].ref_count
                future_uses = max(0, remaining - uses_here)
                self.node_map[name].ref_count = future_uses

                total_copies = uses_here + (1 if future_uses > 0 else 0)
                dups_layer.append(_make_fanout(obj, total_copies))
                if future_uses > 0:
                    next_frontier_segment.append((name, obj))
                for _ in range(total_copies):
                    current_stack.append((name, obj))

            # Emit fanout layer if any Dup occurred
            if dups_layer and not all(isinstance(d, Id) for d in dups_layer):
                dup_core = dups_layer[0]
                for d in dups_layer[1:]:
                    dup_core = Par(dup_core, d)

                if frontier:
                    frontier_ids = [Id(o) for _, o in frontier]
                    left_core: Expr = frontier_ids[0]
                    for f in frontier_ids[1:]:
                        left_core = Par(left_core, f)
                    emit(Par(left_core, dup_core))
                else:
                    emit(dup_core)

            # Permute active stack into [next_frontier_segment..., box_inputs...]
            box_inputs = [(name, self.tensor_obj) for name in needed_inputs]
            target_order = next_frontier_segment + box_inputs
            if len(current_stack) > 1 and current_stack != target_order:
                self._emit_local_permutation(
                    current_stack, target_order, term_seq, offset=len(frontier)
                )

            frontier.extend(next_frontier_segment)

            # Emit Box
            arity = len(box_inputs)
            op_name = f"{info.op_name}_{arity}" if arity > 1 else info.op_name

            dom = self.tensor_obj
            for _ in range(arity - 1):
                dom = dom @ self.tensor_obj
            if arity == 0:
                dom = Obj("I")

            if op_name not in self.sig and op_name not in ("input", "output"):
                self.sig.add(op_name, dom, self.tensor_obj)

            box = Box.with_attrs(op_name, **info.attrs) if info.attrs else Box(op_name)

            if frontier:
                frontier_ids = [Id(o) for _, o in frontier]
                left_core = frontier_ids[0]
                for f in frontier_ids[1:]:
                    left_core = Par(left_core, f)
                emit(Par(left_core, box))
            else:
                emit(box)

            frontier.append((node.name, self.tensor_obj))

        return self._finalize_seq(term_seq)

    def _route_to_end(self, frontier, needed_names, term_seq):
        if not needed_names:
            return

        unique_needed = []
        seen = set()
        for n in needed_names:
            if n not in seen:
                unique_needed.append(n)
                seen.add(n)

        for i, name in enumerate(reversed(unique_needed)):
            try:
                curr_idx = next(idx for idx, (n, _) in enumerate(frontier) if n == name)
            except StopIteration as exc:
                raise RuntimeError(f"Wire {name} missing from frontier") from exc

            target_idx = len(frontier) - 1 - i
            while curr_idx < target_idx:
                self._emit_swap(curr_idx, frontier, term_seq)
                curr_idx += 1

    def _emit_local_permutation(self, current, target, term_seq, offset):
        sim_stack = list(current)
        for i, (t_name, _) in enumerate(target):
            try:
                curr_local_idx = next(
                    idx for idx, (n, _) in enumerate(sim_stack) if idx >= i and n == t_name
                )
            except StopIteration:
                continue

            while curr_local_idx > i:
                full_objs = [self.tensor_obj] * offset + [o for _, o in sim_stack]
                self._emit_swap_at(
                    offset + curr_local_idx - 1,
                    term_seq,
                    global_frontier_len=len(full_objs),
                    stack_objs=full_objs,
                )
                sim_stack[curr_local_idx - 1], sim_stack[curr_local_idx] = (
                    sim_stack[curr_local_idx],
                    sim_stack[curr_local_idx - 1],
                )
                curr_local_idx -= 1

    def _emit_swap(self, idx, frontier, term_seq):
        frontier[idx], frontier[idx + 1] = frontier[idx + 1], frontier[idx]
        self._emit_swap_at(
            idx,
            term_seq,
            global_frontier_len=len(frontier),
            stack_objs=[o for _, o in frontier],
        )

    def _emit_swap_at(self, idx, term_seq, global_frontier_len, stack_objs):
        left_ids = [Id(obj) for obj in stack_objs[:idx]]
        swap = Swap(stack_objs[idx], stack_objs[idx + 1])
        right_ids = [Id(obj) for obj in stack_objs[idx + 2 :]]

        layer: Expr = swap
        if left_ids:
            layer = Par(left_ids[-1], layer)
            for l_id in reversed(left_ids[:-1]):
                layer = Par(l_id, layer)

        for r_id in right_ids:
            layer = Par(layer, r_id)

        term_seq.append(layer)

    def _finalize_seq(self, term_seq) -> Expr:
        if not term_seq:
            return Id(self.tensor_obj)
        res = term_seq[0]
        for t in term_seq[1:]:
            res = Seq(res, t)
        return res


# -----------------------------------------------------------------------------
# General Lowering: TENSORGRAPH String Diagram -> Executable torch.fx.GraphModule
# -----------------------------------------------------------------------------


def _default_op_table() -> dict[str, Callable[..., Any]]:
    """Fallback PyTorch callables for rewrite-synthesized Boxes without explicit fn_key."""
    import torch
    import torch.nn.functional as F

    return {
        "relu": F.relu,
        "ReLU": F.relu,
        "sigmoid": torch.sigmoid,
        "Sigmoid": torch.sigmoid,
        "tanh": torch.tanh,
        "Tanh": torch.tanh,
        "neg": torch.neg,
        "abs": torch.abs,
        "exp": torch.exp,
        "log": torch.log,
        "silu": F.silu,
        "SiLU": F.silu,
        "gelu": F.gelu,
        "GELU": F.gelu,
        "add_2": operator.add,
        "sub_2": operator.sub,
        "mul_2": operator.mul,
        "truediv_2": operator.truediv,
        "matmul_2": torch.matmul,
        "bmm_2": torch.bmm,
    }


def _instantiate_args(template: tuple[Any, ...], wires: list[Any]) -> tuple[Any, ...]:
    """Reconstruct positional FX args from an arg_template and live wire FX nodes."""
    out: list[Any] = []
    for item in template:
        kind = item[0]
        if kind == "__wire__":
            out.append(wires[item[1]])
        elif kind == "__const__":
            out.append(_unfreeze_const(item[1]))
        elif kind == "__seq__":
            sub = []
            for sub_item in item[1]:
                if sub_item[0] == "__wire__":
                    sub.append(wires[sub_item[1]])
                else:
                    sub.append(_unfreeze_const(sub_item[1]))
            out.append(sub)
        else:
            out.append(item)
    return tuple(out)


def _expr_in_width(expr: Expr, sig: Signature) -> int:
    """Compute the input wire count of an expression."""
    if isinstance(expr, Id):
        return _obj_width(expr.obj)
    if isinstance(expr, Dup):
        return _obj_width(expr.obj)
    if isinstance(expr, Del):
        return _obj_width(expr.obj)
    if isinstance(expr, Swap):
        return _obj_width(expr.left) + _obj_width(expr.right)
    if isinstance(expr, Box):
        opdef = sig.get(expr.op)
        return _obj_width(opdef.dom)
    if isinstance(expr, Seq):
        return _expr_in_width(expr.first, sig)
    if isinstance(expr, Par):
        return _expr_in_width(expr.left, sig) + _expr_in_width(expr.right, sig)
    if isinstance(expr, Iter):
        return _expr_in_width(expr.body, sig)
    raise NotImplementedError(f"Unsupported expr for input width: {type(expr)}")


def lower_to_fx(expr: Expr, ctx: FXContext):
    """Lower a TENSORGRAPH string diagram back to an executable `torch.fx.GraphModule`.

    Symbolically evaluates `Seq`, `Par`, `Id`, `Dup`, `Del`, `Swap`, `Iter`, and `Box`
    over FX graph nodes. All categorical routing (`Swap`, `Dup`, `Del`, `Id`) is
    resolved at compile time with zero runtime overhead.
    """
    _require_torch()
    import torch.fx as fx

    graph = fx.Graph()
    default_ops = _default_op_table()

    # Create input placeholders
    wires: list[fx.Node] = [graph.placeholder(name) for name in ctx.input_names]

    def eval_expr(e: Expr, cur_wires: list[fx.Node]) -> list[fx.Node]:
        if isinstance(e, Id):
            return cur_wires

        if isinstance(e, Dup):
            w = _obj_width(e.obj)
            if len(cur_wires) != w:
                raise ValueError(f"Dup expected {w} wires, got {len(cur_wires)}")
            return cur_wires + cur_wires

        if isinstance(e, Del):
            return []

        if isinstance(e, Swap):
            lw = _obj_width(e.left)
            return cur_wires[lw:] + cur_wires[:lw]

        if isinstance(e, Seq):
            mid = eval_expr(e.first, cur_wires)
            return eval_expr(e.second, mid)

        if isinstance(e, Par):
            lw = _expr_in_width(e.left, ctx.sig)
            left_out = eval_expr(e.left, cur_wires[:lw])
            right_out = eval_expr(e.right, cur_wires[lw:])
            return left_out + right_out

        if isinstance(e, Iter):
            w = cur_wires
            for _ in range(e.count):
                w = eval_expr(e.body, w)
            return w

        if isinstance(e, Box):
            attrs = dict(e.attrs)
            fx_kind = attrs.get("fx_kind")
            raw_kwargs = attrs.get("fx_kwargs", ())
            kwargs = {k: _unfreeze_const(v) for k, v in raw_kwargs} if raw_kwargs else {}

            if "fx_args" in attrs:
                call_args = _instantiate_args(attrs["fx_args"], cur_wires)
            else:
                call_args = tuple(cur_wires)

            if fx_kind == "call_module":
                target = attrs["target"]
                node = graph.call_module(target, args=call_args, kwargs=kwargs)
                return [node]

            if fx_kind == "call_module_split":
                import torch

                target = attrs["target"]
                split_sizes = list(attrs["split_sizes"])
                fused_node = graph.call_module(target, args=call_args, kwargs=kwargs)
                splits_node = graph.call_function(
                    torch.split, args=(fused_node, split_sizes), kwargs={"dim": -1}
                )
                return [
                    graph.call_function(operator.getitem, args=(splits_node, idx))
                    for idx in range(len(split_sizes))
                ]

            if fx_kind == "call_function":
                fn_key = attrs["fn_key"]
                fn = ctx.fn_registry[fn_key]
                node = graph.call_function(fn, args=call_args, kwargs=kwargs)
                return [node]

            if fx_kind == "call_method":
                method = attrs["method"]
                node = graph.call_method(method, args=call_args, kwargs=kwargs)
                return [node]

            if fx_kind == "get_attr":
                target = attrs["target"]
                node = graph.get_attr(target)
                return [node]

            # Fallback for rewrite-synthesized Boxes without explicit fx_kind
            if e.op in default_ops:
                node = graph.call_function(default_ops[e.op], args=call_args, kwargs=kwargs)
                return [node]

            raise ValueError(
                f"Cannot lower Box(op={e.op!r}, attrs={attrs!r}) to FX: "
                "no fx_kind metadata and not in default op table."
            )

        raise NotImplementedError(f"Unsupported Expr in lower_to_fx: {type(e)}")

    out_wires = eval_expr(normalize(expr), wires)

    if ctx.output_is_tuple:
        graph.output(tuple(out_wires))
    elif len(out_wires) == 1:
        graph.output(out_wires[0])
    else:
        graph.output(tuple(out_wires))

    graph.lint()
    gm = fx.GraphModule(ctx.root_module, graph)
    gm.graph.eliminate_dead_code()
    gm.recompile()
    return gm


def lift_fx_graph(gm, sig: Signature, tensor_obj: Obj) -> Expr:
    """Convenience function to lift an FX GraphModule to TENSORGRAPH IR."""
    lifter = FrontierLifter(sig=sig, tensor_obj=tensor_obj)
    return lifter.lift(gm)


def lift_fx_with_context(gm, sig: Signature, tensor_obj: Obj) -> tuple[Expr, FXContext]:
    """Lift an FX GraphModule to TENSORGRAPH IR and return the executable FXContext."""
    lifter = FrontierLifter(sig=sig, tensor_obj=tensor_obj)
    return lifter.lift_with_context(gm)


# Backwards compatibility alias
DAGLifter = FrontierLifter

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from typing import cast

from ..rewrite.pattern import Pattern, PBox, PDup, PIter, PPar, PSeq, PSwap, ematch_at
from ..rewrite.rule import Rewrite, instantiate_pattern
from .egraph import EGraph
from .trace import Trace


def saturate(
    eg: EGraph,
    rewrites: Sequence[Rewrite],
    iters: int = 8,
    max_applications: int = 10_000,
    trace: Trace | None = None,
    max_nodes: int = 50_000,
) -> None:
    """Apply typed rewrites until a fixed point or a configured bound."""

    for _ in range(iters):
        applied = 0
        representatives = sorted(eg.nodes)

        eclasses_by_head: dict[str, list[int]] = {}
        for representative in representatives:
            if representative not in eg.nodes:
                continue
            seen_keys: set[str] = set()
            for enode in eg.nodes[representative]:
                key = f"Box:{enode.data[0]}" if enode.tag == "Box" else enode.tag
                if key not in seen_keys:
                    eclasses_by_head.setdefault(key, []).append(representative)
                    seen_keys.add(key)

        for rewrite in rewrites:
            if applied >= max_applications or len(eg.memo) >= max_nodes:
                break

            head_key: str | None = None
            if isinstance(rewrite.lhs, PBox):
                head_key = f"Box:{rewrite.lhs.op}"
            elif isinstance(rewrite.lhs, PSeq):
                head_key = "Seq"
            elif isinstance(rewrite.lhs, PPar):
                head_key = "Par"
            elif isinstance(rewrite.lhs, PIter):
                head_key = "Iter"
            elif isinstance(rewrite.lhs, PDup):
                head_key = "Dup"
            elif isinstance(rewrite.lhs, PSwap):
                head_key = "Swap"

            target_reps = eclasses_by_head.get(head_key, []) if head_key is not None else representatives

            for representative in target_reps:
                if applied >= max_applications or len(eg.memo) >= max_nodes:
                    break
                if representative not in eg.nodes:
                    continue

                matches = ematch_at(eg, representative, rewrite.lhs, {}, {}, {})
                for expression_env, object_env, data_env in matches:
                    if applied >= max_applications or len(eg.memo) >= max_nodes:
                        break

                    if isinstance(rewrite.rhs, Pattern):
                        rhs_id = instantiate_pattern(
                            eg,
                            rewrite.rhs,
                            expression_env,
                            object_env,
                            data_env,
                        )
                    else:
                        builder = cast(Callable[..., int], rewrite.rhs)
                        parameter_count = len(inspect.signature(builder).parameters)
                        if parameter_count == 4:
                            rhs_id = builder(eg, representative, expression_env, object_env)
                        elif parameter_count == 5:
                            rhs_id = builder(
                                eg,
                                representative,
                                expression_env,
                                object_env,
                                data_env,
                            )
                        else:
                            raise TypeError(
                                f"rewrite builder {rewrite.name!r} must accept four or five arguments"
                            )

                    root_before = eg.uf.find(representative)
                    rhs_before = eg.uf.find(rhs_id)
                    if root_before == rhs_before:
                        continue

                    merged_rep = eg.merge(representative, rhs_id, reason=rewrite.name)

                    if trace is not None:
                        trace.record(
                            rule_name=rewrite.name,
                            root_eclass=root_before,
                            rhs_eclass=rhs_before,
                            merged_from=root_before if merged_rep != root_before else rhs_before,
                            merged_to=merged_rep,
                            expr_env=expression_env,
                            obj_env=object_env,
                            origin_mate=rewrite.origin,
                        )
                    applied += 1

        eg.rebuild()
        if applied == 0 or len(eg.memo) >= max_nodes:
            break

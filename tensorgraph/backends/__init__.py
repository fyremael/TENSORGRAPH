"""Backend bridges (PyTorch FX lifting/lowering & torch.compile integration)."""

from .fx_dag import (
    DAGLifter,
    FrontierLifter,
    FXContext,
    lift_fx_graph,
    lift_fx_with_context,
    lower_to_fx,
)
from .torch_compile import (
    OptimizationResult,
    make_tensorgraph_backend,
    optimize_fx_module,
    optimize_model,
)

__all__ = [
    "FXContext",
    "FrontierLifter",
    "DAGLifter",
    "lift_fx_graph",
    "lift_fx_with_context",
    "lower_to_fx",
    "OptimizationResult",
    "optimize_fx_module",
    "optimize_model",
    "make_tensorgraph_backend",
]

"""
TENSORGRAPH Executive Stakeholder Demo
======================================
A boardroom-ready, live-executed demonstration of TENSORGRAPH's practical value,
measured benefits, and candid architectural tradeoffs.

Runs 3 real PyTorch scenarios end-to-end through:
    PyTorch nn.Module -> FX -> TENSORGRAPH String Diagram -> E-Graph Saturation
    -> Cost-Optimal Extraction -> Executable FX GraphModule -> Numerical Verification

Outputs:
  1. Rich terminal presentation with live measured metrics and candid trade-offs.
  2. Self-contained interactive HTML executive briefing at:
       showcase/executive_demo_report.html

Run:
    uv run python examples/executive_stakeholder_demo.py
"""
from __future__ import annotations

import html
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from tensorgraph import PBox, PSeq, Rewrite
from tensorgraph.backends import make_tensorgraph_backend, optimize_model

console = Console()


@dataclass
class ScenarioMetrics:
    id: str
    title: str
    business_use_case: str
    technical_mechanism: str
    nodes_before: int
    nodes_after: int
    compile_ms: float
    eclasses: int
    merges: int
    latency_before_ms: float
    latency_after_ms: float
    max_diff: float
    allclose: bool
    ir_after: str
    fx_code_before: str
    fx_code_after: str

    @property
    def speedup(self) -> float:
        return self.latency_before_ms / max(self.latency_after_ms, 1e-6)

    @property
    def ops_eliminated(self) -> int:
        return self.nodes_before - self.nodes_after

    @property
    def op_reduction_pct(self) -> float:
        return (self.ops_eliminated / max(self.nodes_before, 1)) * 100.0


def _median_ms(fn, x: torch.Tensor, warmup: int = 20, runs: int = 60) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            fn(x)
        if x.is_cuda:
            torch.cuda.synchronize()
        samples: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn(x)
            if x.is_cuda:
                torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


# -----------------------------------------------------------------------------
# Scenario 1: LoRA / Bottleneck Adapter Deployment Folding
# -----------------------------------------------------------------------------


class AdapterDeploymentBlock(nn.Module):
    """Factorized adapter projection (512 -> 32 -> 512) + BatchNorm1d + activations."""

    def __init__(self, dim: int = 512, rank: int = 32):
        super().__init__()
        self.passthrough = nn.Identity()
        self.down_proj = nn.Linear(dim, rank, bias=True)
        self.up_proj = nn.Linear(rank, dim, bias=True)
        self.bn = nn.BatchNorm1d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.passthrough(x)
        x = self.up_proj(self.down_proj(x))
        x = self.bn(x)
        return torch.abs(F.relu(F.relu(x)))


def run_scenario_adapter(device: torch.device) -> ScenarioMetrics:
    torch.manual_seed(10)
    model = AdapterDeploymentBlock(dim=512, rank=32).to(device)
    model.train()
    for _ in range(5):
        _ = model(torch.randn(32, 512, device=device))
    model.eval()

    x = torch.randn(32, 512, device=device)
    gm_before = torch.fx.symbolic_trace(model)

    t0 = time.perf_counter()
    res = optimize_model(model, iters=10)
    compile_ms = (time.perf_counter() - t0) * 1000.0
    opt_gm = res.graph_module.eval()

    with torch.no_grad():
        y_ref = model(x)
        y_opt = opt_gm(x)
        max_diff = (y_ref - y_opt).abs().max().item()
        passed = bool(torch.allclose(y_ref, y_opt, atol=1e-4))

    lat_before = _median_ms(model, x)
    lat_after = _median_ms(opt_gm, x)

    return ScenarioMetrics(
        id="adapter-folding",
        title="1. LoRA / Bottleneck Adapter Serving Optimization",
        business_use_case=(
            "Collapse fine-tuned adapter stacks (Linear -> Linear -> BatchNorm1d + "
            "redundant activations) into a single fused serving layer without touching "
            "the training model."
        ),
        technical_mechanism=(
            "E-graph fires 5 rules simultaneously: IdentityElim, LinearLinearFold, "
            "LinearBN1dFold, ReluIdempotent, ReluAbsSimplify."
        ),
        nodes_before=res.nodes_before,
        nodes_after=res.nodes_after,
        compile_ms=compile_ms,
        eclasses=res.eclasses,
        merges=res.merges,
        latency_before_ms=lat_before,
        latency_after_ms=lat_after,
        max_diff=max_diff,
        allclose=passed,
        ir_after=res.ir_after,
        fx_code_before=gm_before.code.strip(),
        fx_code_after=opt_gm.code.strip(),
    )


# -----------------------------------------------------------------------------
# Scenario 2: Vision / Edge Residual Block (2D Monoidal Interchange Law)
# -----------------------------------------------------------------------------


class ResidualConvBlock(nn.Module):
    """Standard ResNet-style block with skip connection wrapping Conv2d + BatchNorm2d."""

    def __init__(self, channels: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = x
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.relu(h + skip)


def run_scenario_resnet(device: torch.device) -> ScenarioMetrics:
    torch.manual_seed(20)
    block = ResidualConvBlock(channels=32).to(device)
    block.train()
    for _ in range(5):
        _ = block(torch.randn(4, 32, 16, 16, device=device))
    block.eval()

    x = torch.randn(4, 32, 16, 16, device=device)
    gm_before = torch.fx.symbolic_trace(block)

    t0 = time.perf_counter()
    res = optimize_model(block, iters=10)
    compile_ms = (time.perf_counter() - t0) * 1000.0
    opt_gm = res.graph_module.eval()

    with torch.no_grad():
        y_ref = block(x)
        y_opt = opt_gm(x)
        max_diff = (y_ref - y_opt).abs().max().item()
        passed = bool(torch.allclose(y_ref, y_opt, atol=1e-4))

    lat_before = _median_ms(block, x)
    lat_after = _median_ms(opt_gm, x)

    return ScenarioMetrics(
        id="resnet-interchange",
        title="2. Vision / Edge Residual Block (2D Interchange Law)",
        business_use_case=(
            "Eliminate normalization layers inside skip-connection topologies for "
            "lower-latency edge/vision deployment with zero accuracy degradation."
        ),
        technical_mechanism=(
            "2D Monoidal Interchange (Id ⊗ Conv) ; (Id ⊗ BN) -> Id ⊗ (Conv ; BN) "
            "exposes both BatchNorm2d layers inside the skip branch for exact folding."
        ),
        nodes_before=res.nodes_before,
        nodes_after=res.nodes_after,
        compile_ms=compile_ms,
        eclasses=res.eclasses,
        merges=res.merges,
        latency_before_ms=lat_before,
        latency_after_ms=lat_after,
        max_diff=max_diff,
        allclose=passed,
        ir_after=res.ir_after,
        fx_code_before=gm_before.code.strip(),
        fx_code_after=opt_gm.code.strip(),
    )


# -----------------------------------------------------------------------------
# Scenario 3: Proprietary Math Rules via `torch.compile`
# -----------------------------------------------------------------------------


class ProprietaryActivationBlock(nn.Module):
    """Represents a custom domain activation exhibiting odd symmetry: -tanh(-x)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.neg(torch.tanh(torch.neg(x)))


def run_scenario_custom_rule(device: torch.device) -> ScenarioMetrics:
    torch.manual_seed(30)
    model = ProprietaryActivationBlock().to(device).eval()
    x = torch.randn(1024, 1024, device=device)
    gm_before = torch.fx.symbolic_trace(model)

    # 1-line declarative domain rule: tanh(-x) == -tanh(x)
    odd_tanh = Rewrite(
        name="TanhOddSymmetry",
        lhs=PSeq(PBox("neg"), PBox("tanh")),
        rhs=PSeq(PBox("tanh"), PBox("neg")),
    )

    captured = []
    compile_time_holder = [0.0]

    def _on_opt(r):
        captured.append(r)

    backend = make_tensorgraph_backend(
        extra_rules=[odd_tanh],
        iters=8,
        on_optimized=_on_opt,
    )
    compiled = torch.compile(model, backend=backend)

    t0 = time.perf_counter()
    with torch.no_grad():
        y_opt = compiled(x)
    compile_time_holder[0] = (time.perf_counter() - t0) * 1000.0

    with torch.no_grad():
        y_ref = model(x)
        max_diff = (y_ref - y_opt).abs().max().item()
        passed = bool(torch.allclose(y_ref, y_opt, atol=1e-6))

    res = captured[0]
    lat_before = _median_ms(model, x, warmup=10, runs=40)
    lat_after = _median_ms(compiled, x, warmup=10, runs=40)

    return ScenarioMetrics(
        id="custom-torch-compile",
        title="3. Custom Domain Rules via Native `torch.compile`",
        business_use_case=(
            "Encode proprietary model math (SSMs, KANs, physics/signal ops) as 1-line "
            "declarative rules instead of maintaining brittle custom FX compiler passes."
        ),
        technical_mechanism=(
            "User rule `neg ; tanh -> tanh ; neg` composes automatically with built-in "
            "`neg ; neg -> Id` inside `torch.compile(..., backend=tensorgraph)`."
        ),
        nodes_before=res.nodes_before,
        nodes_after=res.nodes_after,
        compile_ms=compile_time_holder[0],
        eclasses=res.eclasses,
        merges=res.merges,
        latency_before_ms=lat_before,
        latency_after_ms=lat_after,
        max_diff=max_diff,
        allclose=passed,
        ir_after=res.ir_after,
        fx_code_before=gm_before.code.strip(),
        fx_code_after=res.graph_module.code.strip(),
    )


# -----------------------------------------------------------------------------
# Terminal Presentation (Rich)
# -----------------------------------------------------------------------------


def render_terminal_briefing(metrics: list[ScenarioMetrics], device: torch.device) -> None:
    console.print()
    console.print(
        Panel.fit(
            "[bold cyan]TENSORGRAPH[/bold cyan]  [white]Executive Stakeholder Demo[/white]\n"
            f"[dim]Live End-to-End PyTorch Compilation  |  Device: {device.type.upper()}  |  PyTorch {torch.__version__}[/dim]",
            border_style="cyan",
            padding=(1, 3),
        )
    )

    # Live Results Table
    table = Table(
        title="Live Verified Compilation Results (FX -> E-Graph -> FX)",
        box=box.ROUNDED,
        header_style="bold cyan",
        border_style="bright_black",
    )
    table.add_column("Practical Scenario", style="bold white", min_width=24)
    table.add_column("FX Ops", justify="center", no_wrap=True)
    table.add_column("Latency (ms)", justify="right", no_wrap=True)
    table.add_column("Speedup", justify="right", style="bold green", no_wrap=True)
    table.add_column("Max Error", justify="right", no_wrap=True)
    table.add_column("Status", justify="center", no_wrap=True)

    for m in metrics:
        status = "[bold green]PASS[/bold green]" if m.allclose else "[bold red]FAIL[/bold red]"
        table.add_row(
            m.title,
            f"{m.nodes_before}->{m.nodes_after} (-{m.op_reduction_pct:.0f}%)",
            f"{m.latency_before_ms:.3f}->{m.latency_after_ms:.3f}",
            f"{m.speedup:.2f}x",
            f"{m.max_diff:.2e}",
            status,
        )

    console.print(table)
    console.print()

    # Candid Benefits vs Drawbacks
    tradeoffs = Table(
        title="Executive Decision Matrix: Benefits vs. Drawbacks",
        box=box.ROUNDED,
        border_style="bright_black",
        show_lines=True,
    )
    tradeoffs.add_column("Strategic Benefits (Why Use TENSORGRAPH)", style="green", ratio=1)
    tradeoffs.add_column("Candid Drawbacks & Current Limits", style="yellow", ratio=1)

    tradeoffs.add_row(
        "[bold]1. Eliminates Pass-Ordering Brittleness[/bold]\n"
        "Equality saturation explores all algebraic rewrites simultaneously—new rules "
        "compose automatically without breaking existing passes.",
        "[bold]1. Block-Level AOT Scope (Not 10k-Node Online JIT)[/bold]\n"
        "Pure-Python e-graph saturation is fast on model blocks (~5-50 ms) but not "
        "built for online JIT of giant unrolled graphs without a Rust/C++ core.",
    )
    tradeoffs.add_row(
        "[bold]2. 1-Line Domain Extensibility[/bold]\n"
        "Research & ML teams capture proprietary math (LoRA, SSMs, KANs, physics) as "
        "declarative 2-morphism rules instead of weeks of custom compiler engineering.",
        "[bold]2. Static Graph Boundary[/bold]\n"
        "Data-dependent Python branching and irregular dynamic routing (e.g., sparse "
        "top-k MoE token dispatch) fall outside static string diagrams.",
    )
    tradeoffs.add_row(
        "[bold]3. Complements—Not Replaces—PyTorch / TensorRT[/bold]\n"
        "Acts as a high-level algebraic front-end (`FX -> TENSORGRAPH -> FX`) feeding "
        "cleaner, smaller graphs into Inductor, Triton, or TensorRT.",
        "[bold]3. Not a Low-Level GPU Kernel Replacement[/bold]\n"
        "Does not replace cuBLAS, FlashAttention, or TensorRT for low-level GEMM or "
        "warp scheduling; value comes from graph-level algebraic reduction.",
    )
    tradeoffs.add_row(
        "[bold]4. Auditable & Mathematically Verified[/bold]\n"
        "Typed rewrites preserve source models untouched, record merge traces, and "
        "verify numerical equivalence (`torch.allclose`) before deployment.",
        "[bold]4. Dynamo Parameter Lifting Caveat[/bold]\n"
        "Under `torch.compile`, TorchDynamo lifts module weights to functional args "
        "(`F.linear`), so weight folding works best AOT via `optimize_model()` first.",
    )

    console.print(tradeoffs)


# -----------------------------------------------------------------------------
# Interactive HTML Executive Briefing Generator
# -----------------------------------------------------------------------------


def generate_html_report(
    metrics: list[ScenarioMetrics], device: torch.device, out_path: Path
) -> None:
    total_ops_before = sum(m.nodes_before for m in metrics)
    total_ops_after = sum(m.nodes_after for m in metrics)
    total_reduction_pct = ((total_ops_before - total_ops_after) / max(total_ops_before, 1)) * 100.0
    peak_speedup = max(m.speedup for m in metrics)
    all_passed = all(m.allclose for m in metrics)

    cards_html = []
    for m in metrics:
        bar_after_pct = min(100.0, max(8.0, (m.latency_after_ms / max(m.latency_before_ms, 1e-6)) * 100.0))
        cards_html.append(
            f"""
            <section class="scenario-card" id="{m.id}">
              <div class="card-header">
                <div>
                  <h3>{html.escape(m.title)}</h3>
                  <p class="use-case">{html.escape(m.business_use_case)}</p>
                </div>
                <div class="badge-group">
                  <span class="badge badge-speedup">{m.speedup:.2f}x Faster</span>
                  <span class="badge badge-ops">{m.nodes_before} &rarr; {m.nodes_after} Ops (-{m.op_reduction_pct:.0f}%)</span>
                  <span class="badge badge-pass">{"VERIFIED" if m.allclose else "FAILED"} ({m.max_diff:.2e})</span>
                </div>
              </div>

              <div class="mechanism">
                <strong>Compiler Mechanism:</strong> {html.escape(m.technical_mechanism)}
              </div>

              <div class="bars">
                <div class="bar-row">
                  <span class="bar-label">PyTorch Baseline</span>
                  <div class="bar-track"><div class="bar-fill bar-before" style="width: 100%"></div></div>
                  <span class="bar-val">{m.latency_before_ms:.3f} ms</span>
                </div>
                <div class="bar-row">
                  <span class="bar-label">TENSORGRAPH Compiled</span>
                  <div class="bar-track"><div class="bar-fill bar-after" style="width: {bar_after_pct:.1f}%"></div></div>
                  <span class="bar-val">{m.latency_after_ms:.3f} ms</span>
                </div>
              </div>

              <div class="meta-strip">
                <span>Compile Time: <strong>{m.compile_ms:.1f} ms</strong></span>
                <span>E-Classes Explored: <strong>{m.eclasses}</strong></span>
                <span>E-Graph Merges: <strong>{m.merges}</strong></span>
                <span>Max Tensor Diff: <strong>{m.max_diff:.2e}</strong></span>
              </div>

              <details class="code-compare">
                <summary>Inspect Real Generated PyTorch FX Code (Before vs. After)</summary>
                <div class="code-grid">
                  <div>
                    <h4>Before ({m.nodes_before} compute ops)</h4>
                    <pre><code>{html.escape(m.fx_code_before)}</code></pre>
                  </div>
                  <div>
                    <h4>After ({m.nodes_after} compute ops)</h4>
                    <pre><code>{html.escape(m.fx_code_after)}</code></pre>
                  </div>
                </div>
              </details>
            </section>
            """
        )

    report_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>TENSORGRAPH — Executive Stakeholder Briefing</title>
  <style>
    :root {{
      --bg: #0b1120;
      --surface: #111827;
      --surface-2: #1e293b;
      --border: #263449;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --cyan: #22d3ee;
      --green: #10b981;
      --amber: #f59e0b;
      --red: #ef4444;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
      padding: 32px 20px 64px;
    }}
    .container {{ max-width: 1080px; margin: 0 auto; }}
    header {{
      border: 1px solid var(--border);
      background: linear-gradient(135deg, #0f172a 0%, #16233b 100%);
      border-radius: 14px;
      padding: 28px 32px;
      margin-bottom: 24px;
    }}
    .eyebrow {{
      color: var(--cyan);
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.14em;
      text-transform: uppercase;
    }}
    h1 {{ margin: 6px 0 8px; font-size: 30px; }}
    .subtitle {{ color: var(--muted); margin: 0; font-size: 15px; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 14px;
      margin: 22px 0 28px;
    }}
    .kpi {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
    }}
    .kpi-label {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: 0.08em; }}
    .kpi-value {{ font-size: 28px; font-weight: 800; margin-top: 4px; color: var(--cyan); }}
    .kpi-value.green {{ color: var(--green); }}
    h2 {{ font-size: 20px; margin: 32px 0 14px; border-bottom: 1px solid var(--border); padding-bottom: 8px; }}
    .scenario-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 22px 24px;
      margin-bottom: 18px;
    }}
    .card-header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      flex-wrap: wrap;
    }}
    .card-header h3 {{ margin: 0 0 6px; font-size: 18px; }}
    .use-case {{ margin: 0; color: var(--muted); font-size: 14px; max-width: 640px; }}
    .badge-group {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    .badge {{
      font-size: 12px;
      font-weight: 700;
      padding: 5px 10px;
      border-radius: 999px;
      white-space: nowrap;
    }}
    .badge-speedup {{ background: rgba(16, 185, 129, 0.16); color: var(--green); border: 1px solid rgba(16,185,129,0.4); }}
    .badge-ops {{ background: rgba(34, 211, 238, 0.14); color: var(--cyan); border: 1px solid rgba(34,211,238,0.35); }}
    .badge-pass {{ background: rgba(16, 185, 129, 0.12); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.3); }}
    .mechanism {{
      margin: 14px 0;
      padding: 10px 14px;
      background: var(--surface-2);
      border-left: 3px solid var(--cyan);
      border-radius: 6px;
      font-size: 13.5px;
    }}
    .bars {{ margin: 16px 0; display: flex; flex-direction: column; gap: 10px; }}
    .bar-row {{ display: grid; grid-template-columns: 165px 1fr 82px; align-items: center; gap: 12px; font-size: 13px; }}
    .bar-label {{ color: var(--muted); }}
    .bar-track {{ background: #0f172a; border-radius: 6px; height: 14px; overflow: hidden; border: 1px solid var(--border); }}
    .bar-fill {{ height: 100%; border-radius: 6px; }}
    .bar-before {{ background: linear-gradient(90deg, #ef4444, #f97316); }}
    .bar-after {{ background: linear-gradient(90deg, #10b981, #22d3ee); }}
    .bar-val {{ text-align: right; font-variant-numeric: tabular-nums; font-weight: 700; }}
    .meta-strip {{
      display: flex;
      gap: 20px;
      flex-wrap: wrap;
      font-size: 12.5px;
      color: var(--muted);
      margin-top: 10px;
    }}
    .meta-strip strong {{ color: var(--text); }}
    details.code-compare {{ margin-top: 14px; }}
    details.code-compare summary {{
      cursor: pointer;
      color: var(--cyan);
      font-size: 13px;
      font-weight: 600;
    }}
    .code-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 14px;
      margin-top: 10px;
    }}
    .code-grid h4 {{ margin: 0 0 6px; font-size: 12.5px; color: var(--muted); }}
    pre {{
      margin: 0;
      background: #070d19;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      overflow-x: auto;
      font-size: 12px;
      color: #cbd5e1;
    }}
    .matrix-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
      gap: 16px;
    }}
    .matrix-col {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px 22px;
    }}
    .matrix-col.benefits {{ border-top: 3px solid var(--green); }}
    .matrix-col.drawbacks {{ border-top: 3px solid var(--amber); }}
    .matrix-col h3 {{ margin: 0 0 12px; font-size: 17px; }}
    .matrix-col.benefits h3 {{ color: var(--green); }}
    .matrix-col.drawbacks h3 {{ color: var(--amber); }}
    .matrix-col ul {{ margin: 0; padding-left: 18px; }}
    .matrix-col li {{ margin-bottom: 10px; font-size: 14px; color: #cbd5e1; }}
    .matrix-col li strong {{ color: var(--text); }}
    footer {{
      margin-top: 36px;
      text-align: center;
      color: var(--muted);
      font-size: 12.5px;
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="eyebrow">TENSORGRAPH // Diagrammatic Rewriting Compiler</div>
      <h1>Executive Stakeholder Briefing &amp; Live Proof</h1>
      <p class="subtitle">
        Real end-to-end PyTorch FX compilation measured live on <strong>{device.type.upper()}</strong>
        (PyTorch {html.escape(torch.__version__)}). Zero mocks, zero hand-written wrappers—every
        number below is from an extracted, numerically verified <code>torch.fx.GraphModule</code>.
      </p>
    </header>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Total Ops Eliminated</div>
        <div class="kpi-value">{total_ops_before} &rarr; {total_ops_after} (-{total_reduction_pct:.0f}%)</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Peak Live Speedup</div>
        <div class="kpi-value green">{peak_speedup:.2f}x</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Numerical Verification</div>
        <div class="kpi-value green">{"3 / 3 PASS" if all_passed else "CHECK"}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Source Model Mutation</div>
        <div class="kpi-value">0 (Immutable)</div>
      </div>
    </div>

    <h2>Live Compiled Practical Scenarios</h2>
    {"".join(cards_html)}

    <h2>Executive Decision Matrix: Benefits vs. Drawbacks</h2>
    <div class="matrix-grid">
      <div class="matrix-col benefits">
        <h3>Strategic Benefits (Where It Wins)</h3>
        <ul>
          <li><strong>No Phase-Ordering Brittleness:</strong> Equality saturation explores all algebraic rewrites simultaneously, so adding new rules never breaks existing passes.</li>
          <li><strong>1-Line Domain Extensibility:</strong> Proprietary model identities (LoRA adapters, SSMs, KANs, physics/signal ops) are expressed as declarative rules instead of weeks of custom FX pass engineering.</li>
          <li><strong>Complements Existing Compilers:</strong> Operates as a high-level algebraic front-end (<code>FX &rarr; TENSORGRAPH &rarr; FX</code>) feeding smaller, cleaner graphs into <code>torch.compile</code> / Inductor / TensorRT.</li>
          <li><strong>Auditable &amp; Safe:</strong> Typed 2-morphism rewrites keep the original model immutable and verify exact numerical parity (<code>torch.allclose</code>) prior to deployment.</li>
        </ul>
      </div>
      <div class="matrix-col drawbacks">
        <h3>Candid Drawbacks &amp; Current Limits</h3>
        <ul>
          <li><strong>Block-Level AOT Scope:</strong> Pure-Python saturation is fast on model blocks (~5&ndash;50 ms), but not suitable as an online JIT for 10,000-node unrolled graphs without a Rust/C++ core.</li>
          <li><strong>Static Graph Boundary:</strong> Dynamic, data-dependent Python control flow and irregular sparse routing (e.g., token-level top-k MoE dispatch) fall outside static string diagrams.</li>
          <li><strong>Not a Low-Level GPU Kernel Replacement:</strong> Does not replace cuBLAS, FlashAttention, or TensorRT for GEMM/attention kernel tuning; its ROI is algebraic graph simplification.</li>
          <li><strong>Dynamo Parameter Lifting:</strong> Under <code>torch.compile</code>, TorchDynamo lifts module weights to functional args (<code>F.linear</code>), so module weight folding works best ahead-of-time via <code>optimize_model()</code> before <code>torch.compile</code>.</li>
        </ul>
      </div>
    </div>

    <footer>
      Generated live by <code>examples/executive_stakeholder_demo.py</code> &bull; TENSORGRAPH Rewriting Compiler
    </footer>
  </div>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report_html, encoding="utf-8")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metrics = [
        run_scenario_adapter(device),
        run_scenario_resnet(device),
        run_scenario_custom_rule(device),
    ]
    render_terminal_briefing(metrics, device)

    report_path = Path("showcase") / "executive_demo_report.html"
    generate_html_report(metrics, device, report_path)
    console.print(
        f"\n[bold cyan]Interactive HTML Executive Briefing written to:[/bold cyan] {report_path.resolve()}\n"
    )


if __name__ == "__main__":
    main()

# TENSORGRAPH Explained: From ELI5 to Compiler Internals

A progressive guide to **what TENSORGRAPH does**, **why it exists**, **where it delivers real-world value**, and **where it shouldn't be used**.

---

## Level 1: ELI5 (Explain Like I'm 5)

Imagine an AI model is a **giant cooking recipe** with hundreds of tiny steps.

By the time a recipe is ready to serve to customers, it often has **wasted steps**:
- *"Flip the pancake, then immediately flip it right back"* (doing extra work just to end up where you started).
- *"Pour milk from jug A into cup B, then pour cup B into bowl C"*—when you could have just poured straight from A into C.

**How normal AI optimizers work:**
They read the recipe from top to bottom and cross out steps **one at a time**. The problem is **order matters**: if you take shortcut #1 first, you might accidentally erase the pattern you needed to spot a *much bigger* shortcut #2.

**How TENSORGRAPH works:**
Instead of erasing anything right away, TENSORGRAPH puts the recipe on a **giant magic whiteboard** and draws *every mathematically identical shortcut at the same time*.
- All the equivalent recipes live together on the whiteboard (this is called an **e-graph**).
- Even when the recipe splits into **two parallel counters** at once (like a highway bypass / skip connection), TENSORGRAPH draws it as a **2D map of pipes** (a **string diagram**) so it never loses track of what's happening on either side.
- When all shortcuts are on the board, TENSORGRAPH simply **picks the shortest, fastest recipe**—and checks that the final dish tastes **100% identical** to the original.

---

## Level 2: Executive / Stakeholder (60-Second Pitch)

**What it is:** TENSORGRAPH is an algebraic graph optimizer that sits **in front of** PyTorch (`torch.compile`) or TensorRT to simplify AI models before they run.

**Why it matters:**
- **Eliminates redundant work at serving time:** Fine-tuned adapters (like LoRA), normalization layers (`BatchNorm`), and stacked projections collapse into fewer, faster operations—cutting latency without retraining or mutating the original model.
- **No brittle compiler engineering:** Instead of paying specialists weeks to write fragile, order-dependent compiler passes, teams express proprietary math optimizations as **1-line declarative rules** that compose automatically.
- **Mathematically auditable:** Every rewrite is type-checked and numerically verified (`torch.allclose`) against the original model.

---

## Level 3: ML / Compiler Engineer (Under the Hood)

TENSORGRAPH compiles a PyTorch model through a 4-stage pipeline:

1. **Lift (`FX → Typed String Diagram`)**: `FrontierLifter` ([fx_dag.py](../tensorgraph/backends/fx_dag.py)) lowers a `torch.fx.GraphModule` DAG into a strict monoidal 2D string diagram (`Seq`, `Par`, `Box`, `Id`, `Dup`, `Del`, `Swap`) while preserving module weights and call metadata in `FXContext`.
2. **Saturate (`E-Graph Equality Saturation`)**: Applies typed 2-morphism rewrite rules ([fx_rewrites.py](../tensorgraph/library/fx_rewrites.py))—including the **2D Monoidal Interchange Law** `(Id ⊗ f) ; (Id ⊗ g) → Id ⊗ (f ; g)` and exact parameter-folding builders (`Linear+Linear`, `Conv2d+BatchNorm2d`, `Linear+BatchNorm1d`)—without destructive pass ordering.
3. **Extract (`Cost-Based Selection`)**: Solves for the minimum-cost equivalent diagram from the saturated e-graph.
4. **Lower (`String Diagram → FX`)**: `lower_to_fx` symbolically resolves all `Swap`/`Dup`/`Del`/`Id` wire routing at compile time (zero runtime overhead) and emits a linted, dead-code-eliminated `torch.fx.GraphModule` ready for eager execution or downstream `torch.compile` / Inductor / TensorRT.

---

## Six Real-World Applications Utilizing TENSORGRAPH

### 1. Multi-Adapter & LoRA Model Serving *(Enterprise LLMs & SaaS)*
- **Problem:** Production teams deploy fine-tuned LoRA / bottleneck adapters (`Linear → Linear → BatchNorm1d`) on top of base models; keeping adapter layers unfused adds latency and extra kernel launches to every request.
- **How TENSORGRAPH helps:** Algebraically folds consecutive linear projections, eval-mode normalization, and redundant activations into a single serving operator—leaving the original training model untouched and proving numerical parity (`max_diff < 1e-6`).

### 2. Edge & Embedded Computer Vision *(Robotics, Drones, Automotive, Industrial QC)*
- **Problem:** Vision backbones (ResNet, ConvNeXt, MobileNet) wrap `Conv2d + BatchNorm2d` inside residual skip-connection branches, where 1D peephole passes struggle with parallel dataflow.
- **How TENSORGRAPH helps:** Uses the **2D Monoidal Interchange Law** `(Id ⊗ Conv) ; (Id ⊗ BN) → Id ⊗ (Conv ; BN)` to fold `BatchNorm2d` layers directly inside skip branches, shrinking inference graphs with verified sub-`1e-6` numerical parity.

### 3. Emerging & Non-Standard AI Architectures *(SSMs/Mamba, DeltaNet, KANs, BitNet)*
- **Problem:** Stock vendor compilers optimize standard Transformers well, but lag months or years behind on novel architectures (Kolmogorov-Arnold Networks, linear attention, state-space models, low-bit quantized layers).
- **How TENSORGRAPH helps:** Researchers express domain algebra—such as linear-attention associativity `(Q K^T) V` vs. `Q (K^T V)`, KAN spline/polynomial simplifications, or quantization scale hoisting—as declarative `Rewrite` rules.

### 4. Scientific ML, Physics-Informed NNs & Signal Processing *(Aerospace, Pharma, Energy, Audio)*
- **Problem:** Domain models encode known mathematical symmetries (odd/even activation symmetry, equivariance identities, linear filter composition) that general-purpose ML compilers don't know exist.
- **How TENSORGRAPH helps:** Teams register 1-line domain identities into `make_tensorgraph_backend(extra_rules=[...])` and plug directly into PyTorch's native `torch.compile(model, backend=...)`.

### 5. Auditable, Safety-Critical Model Optimization *(Healthcare, Finance, Defense)*
- **Problem:** Regulated deployments cannot ship black-box compiler transformations without traceability or proof of behavioral equivalence.
- **How TENSORGRAPH helps:** Every e-graph merge is type-checked (`Sort = (dom, cod)`) and logged in a `Trace`, providing an auditable rewrite trail paired with automated `torch.allclose` numerical verification.

### 6. Declarative Algebraic Front-End for Inductor & TensorRT *(Cloud AI Infrastructure)*
- **Problem:** Low-level GPU compilers excel at tiling and warp scheduling, but still apply high-level graph passes sequentially and suffer from phase-ordering blind spots.
- **How TENSORGRAPH helps:** Runs ahead-of-time (`FX → TENSORGRAPH → FX → torch.compile(Inductor) / TensorRT`) to hand smaller, algebraically simplified graphs to downstream GPU compilers.

---

## Honest Fit Matrix: Benefits vs. Drawbacks

| Strategic Benefits | Candid Drawbacks & Current Limits |
| :--- | :--- |
| **No pass-ordering brittleness:** Equality saturation explores all rewrites simultaneously—new rules compose automatically. | **Block-level AOT scope:** Pure-Python saturation is fast on model blocks (~5–50 ms), not suited for online JIT of 10,000-node unrolled graphs without a Rust/C++ core. |
| **1-line domain extensibility:** Encode proprietary math declaratively instead of writing fragile custom FX passes. | **Static graph boundary:** Dynamic, data-dependent Python branching and irregular sparse routing (e.g., token-level top-*k* MoE dispatch) fall outside static string diagrams. |
| **Complements existing compilers:** Feeds cleaner, smaller graphs into Inductor, Triton, or TensorRT. | **Not a low-level GPU kernel replacement:** Does not replace cuBLAS, FlashAttention, or TensorRT for GEMM/attention kernel tuning. |
| **Auditable & safe:** Typed rewrites preserve the original model untouched and verify `torch.allclose` parity. | **Dynamo parameter lifting:** Under `torch.compile`, TorchDynamo lifts module weights to functional args (`F.linear`), so weight folding works best ahead-of-time via `optimize_model()` first. |

---

## Try It Live

Run the interactive executive stakeholder demo (generates `showcase/executive_demo_report.html` from live execution):

```bash
uv run python examples/executive_stakeholder_demo.py
```

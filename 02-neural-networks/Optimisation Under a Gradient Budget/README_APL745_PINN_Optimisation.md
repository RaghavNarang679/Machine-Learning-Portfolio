# PINN Optimisation Under a Gradient Budget

## Project Overview

This project was completed as Practical 2 of **APL 745: Deep Learning for Mechanics** at IIT Delhi. It investigates the design of custom optimisation algorithms for training a Physics-Informed Neural Network (PINN) to approximate the solution of the viscous Burgers equation.

Unlike conventional deep learning projects, the network architecture, initial parameters, collocation points and loss functions are fixed. The objective is to develop an effective parameter-update rule under a strict budget of **1,500 gradient-oracle evaluations**.

Three approaches were investigated, culminating in a hybrid Adam and Limited-memory BFGS (L-BFGS) optimiser implemented without any pre-built optimisation library.

## Problem Formulation

The governing equation is the one-dimensional viscous Burgers equation:

**∂u/∂t + u(∂u/∂x) − ν(∂²u/∂x²) = 0**

where ν = 0.01/π, x ranges from −1 to 1, and t ranges from 0 to 1.

The initial and boundary conditions are:

- Initial condition: u(x, 0) = −sin(πx)
- Boundary conditions: u(−1, t) = u(1, t) = 0

The PINN is trained by minimising three mean-squared residual terms:

| Loss | Description | Collocation points |
|---|---|---:|
| L₁ | Governing PDE residual | 10,000 |
| L₂ | Initial-condition error | 256 |
| L₃ | Boundary-condition error | 256 |

The gradient oracle returns the three losses and their individual parameter gradients. Each invocation consumes one unit of the budget, including evaluations at rejected trial points.

The true solution is not supplied. Final performance is measured by RMSE against a hidden reference solution at 25,250 test points, rather than by the training losses alone.

## Fixed Network Architecture

The supplied PINN is a fully connected network with five hidden layers:

```text
(x, t) → 48 → 48 → 48 → 48 → 48 → u(x, t)
```

- Hidden activation: tanh
- Output activation: linear
- Trainable parameters: 9,601
- Initialisation: Xavier uniform weights and zero biases
- Numerical precision: float64
- Fixed initialisation and collocation seeds: 745 and 1745, respectively

The network and gradient oracle are provided by the practical's frozen harness. The contribution of this project is the optimisation algorithm, not the architecture or automatic differentiation implementation.

## Methodology

### 1. Custom Adam with Static Gradient Weighting

The first approach combines the three gradients using fixed weights:

**g = α₁∇L₁ + α₂∇L₂ + α₃∇L₃**

The weights are (1, 5, 1), giving additional emphasis to the initial condition.

Adam is implemented explicitly using first- and second-moment estimates:

- m ← β₁m + (1 − β₁)g
- v ← β₂v + (1 − β₂)g²
- m̂ = m / (1 − β₁ᵏ)
- v̂ = v / (1 − β₂ᵏ)
- θ ← θ − ηm̂ / (√v̂ + ε)

Here k is the update index, β₁ = 0.9, β₂ = 0.999 and ε = 10⁻⁸. Operations on the moment estimates are element-wise.

The initial learning rate is 0.005 and is halved every 400 steps. This approach reduced the initial-condition error but left the PDE residual as the dominant loss term.

### 2. Custom Adam with EMA-Based Dynamic Weighting

The second approach retains Adam and the step-decay schedule but replaces the fixed weights with adaptive weights derived from exponentially smoothed losses.

For each loss term, the moving average is updated as:

**EMAᵢ ← 0.9 × EMAᵢ + 0.1 × Lᵢ**

The corresponding weight is:

**αᵢ = 3 × EMAᵢ / (EMA₁ + EMA₂ + EMA₃)**

This gives larger weights to objectives with larger smoothed losses without requiring additional oracle calls.

Despite its intuitive motivation, this approach produced oscillatory loss trajectories and a higher final combined loss. Changing weights also changes the combined gradient over time, which may interfere with Adam's moment estimates.

### 3. Hybrid Adam and Safeguarded L-BFGS (Final Approach)

The final approach uses equal, fixed weights throughout and divides the gradient budget between two complementary optimisation methods.

#### Phase A: Adam Warm Start

The first 825 oracle calls (55% of the budget) are allocated to Adam. The combined objective is:

**F = L₁ + L₂ + L₃**

The learning rate increases linearly to 0.008 over the first 20 steps and then follows cosine decay to zero over the remainder of the Adam phase.

The purpose of this phase is to exploit Adam's adaptive per-coordinate scaling before transitioning to curvature-based optimisation.

#### Phase B: Limited-memory BFGS

The remaining 675 oracle calls are allocated to safeguarded L-BFGS, including the initial evaluation at the phase transition.

L-BFGS approximates inverse-Hessian information using parameter and gradient differences:

- sₖ = θₖ₊₁ − θₖ
- yₖ = gₖ₊₁ − gₖ

The search direction is computed using the standard two-loop recursion over the most recent 15 curvature pairs, without explicitly constructing a Hessian matrix.

For p parameters and memory size m, the storage and direction-computation costs scale as O(mp), rather than the O(p²) storage of a dense inverse Hessian.

Fixed objective weights ensure that the gradient differences represent changes in the gradient of the same objective function.

#### Safeguarded Step Selection

The implementation limits the search-direction norm to 1.0 and uses a budget-aware backtracking procedure:

- Try step lengths of 1, 0.5 and 0.25, subject to the remaining oracle budget.
- Accept a trial if its combined loss does not exceed the current loss.
- If all trials fail and budget remains, take a gradient step of size 0.0001. This fallback is not subject to the same acceptance test.
- Store curvature pairs only when sᵀy > 10⁻¹⁰.

Every trial evaluation counts toward the gradient budget, whether accepted or rejected.

## Experimental Results

The following final losses are recorded in the notebook and accompanying report.

| Metric | Static-weight Adam | EMA-weighted Adam | Adam → L-BFGS |
|---|---:|---:|---:|
| PDE loss | 8.703e-3 | 1.425e-2 | 2.785e-4 |
| Initial-condition loss | 4.605e-4 | 1.499e-2 | 8.212e-5 |
| Boundary-condition loss | 4.668e-5 | 1.482e-3 | 1.748e-6 |
| Total loss | 9.21e-3 | 3.07e-2 | **3.63e-4** |
| Oracle calls | 1,500 | 1,500 | 1,500 |

The hybrid optimiser achieved approximately 25.4 times lower total loss than static-weight Adam and 84.6 times lower total loss than EMA-weighted Adam.

The loss trajectories in the report show a smoother decline following the transition from Adam to L-BFGS at approximately query 825.

### Gradient Budget Accounting

The final implementation records:

- Total oracle calls: 1,500
- Calls counted as kept: 1,430 (95.3%)
- Rejected trial evaluations: 70 (4.7%)

The kept-call counter includes the initial L-BFGS evaluation at the phase transition, so it is not strictly a count of parameter updates.

### Kaggle Performance

**Public leaderboard RMSE: 0.00914**

The final hybrid optimiser was submitted to the Kaggle competition. The public leaderboard evaluates 30% of the test points; the remaining 70% determine the private score.

Public RMSE values for the first two experiments and the private leaderboard score are not documented in the supplied materials. Consequently, the improvements reported above refer to local training loss, not measured improvements in leaderboard RMSE.

## Key Findings

- Loss-proportional dynamic weighting did not improve convergence in the documented Adam experiments.
- The hybrid optimiser achieved the lowest observed combined training loss under the same gradient budget.
- Deterministic, full-batch gradients make this problem suitable for limited-memory quasi-Newton curvature estimation.
- Budget-aware backtracking trades a small number of rejected evaluations for more controlled step selection.
- Low collocation loss does not establish a proportionally low solution RMSE. Accuracy between collocation points remains important, particularly near steep gradients.

The experiments suggest that optimiser structure was an important lever on this instance. Because the final approach changes both weighting and update rule, the comparison does not isolate their individual causal effects.

## Repository Structure

```text
pinn-gradient-budget-optimisation/
├── README.md
├── Practical2DL.ipynb
└── APL745_Practical2_Report_final.docx
```

The notebook contains the supplied harness, three optimiser implementations, loss-trajectory visualisations and submission-generation code. The report provides the mathematical motivation, experimental comparison and budget analysis.

## Running the Project

### Requirements

- Python 3
- PyTorch
- pandas
- Matplotlib
- Jupyter Notebook or Google Colab

### Execution

1. Obtain `test.csv` from the [APL745 Practical 2 Kaggle competition](https://www.kaggle.com/competitions/apl745-p2-optimisation) and place it in the notebook's working directory.
2. Open `Practical2DL.ipynb`.
3. Run the first cell to write the supplied `pinn_harness.py` file.
4. Run the cell labelled `Approach 3 - The Final Submission` to execute the final optimiser. The first two approaches can be run separately to reproduce the experimental comparisons.
5. The notebook generates loss-trajectory plots and writes `submission.csv` containing 25,250 predictions with columns `id` and `u`.

Each approach writes to the same submission filename, so retain the desired output before running another experiment.

The original PyTorch version is not recorded in the supplied notebook or report. Exact numerical reproducibility has not been independently verified.

## Implementation Constraints

All parameter updates are implemented manually using PyTorch tensor operations. Automatic differentiation is used internally by the supplied gradient oracle, as permitted by the practical. No library optimiser is used in the three documented approaches. The reference solution is not used during optimisation.

## References

- APL 745: Deep Learning for Mechanics, Practical 2 — Optimisation in Deep Learning.
- Accompanying experimental report — Optimisation Under a Gradient Budget.
- Kingma and Ba, Adam: A Method for Stochastic Optimization.
- Nocedal and Wright, Numerical Optimization — limited-memory quasi-Newton methods.

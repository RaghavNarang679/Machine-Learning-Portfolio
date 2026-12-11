# Basis Functions, Random Features and Universal Approximation

## Problem Statement (Homework 1 --- Question 1, Part B)

Given a scalar input x, approximate its target t using a fixed feature representation:

**y(x) = wᵀφ(x)**

The assignment investigates three computational problems:

### B(i) --- Basis functions and direct solution

Given x = (−1, 0, 2) and the personalized targets t = (3.83, 3.69, 1.54), fit the following three basis families:

-   Polynomial: φ(x) = \[1, x, x²\]
-   Trigonometric: φ(x) = \[1, sin(x), cos(x)\]
-   RBF: φ(x) = \[exp(−(x + 1)²/2), exp(−x²/2), exp(−(x − 2)²/2)\]

Compute the output weights using the ridge-regularized normal equations:

**w = (ΦᵀΦ + λI)⁻¹Φᵀt**

Use λ = 0 for the interpolation experiment, verify the coefficients against the reference solutions within 10⁻⁶, and evaluate each model at the held-out point x = 1.

### B(ii) --- Fixed random hidden layer

Construct the fixed hidden representation:

**h(x) = σ(W₁x + b₁)**

**y(x) = wᵀh(x)**

Fit only the output weights using the direct ridge solution. Compare step, sigmoid, ReLU, tanh and poly2 (σ(z) = z²) over hidden widths H = 2, 4, 8, 16, 32 and 64.

The seeded regression-data generator defines the underlying function as:

**f(x) = a₁ sin(a₂x) + a₃x²**

**t = f(x) + ε, where ε follows N(0, 0.15²).**

The task is to plot test MSE against width and explain the limitations of the quadratic activation.

### B(iii) --- Direct versus iterative solution

For a selected activation and width, minimize the specified ridge objective:

**L(w) = \|\|t − Φw\|\|₂² / (2N) + λ\|\|w\|\|₂² / 2**

Starting from w = 0, implement gradient descent and compare its weights with the matching direct solution. Examine convergence, sweep at least four learning rates spanning at least two orders of magnitude (including an unstable rate), and relate the results to the Hessian-based stability condition:

**0 \< η \< 2 / λ_max(ΦᵀΦ / N + λI)**

Compare the runtime of both methods at H = 8, 32, 128 and 512, and explain why iterative optimization remains important in deep learning.

Source: HW1.pdf, Question 1, Part B (pages 2--3); the personalized targets and synthetic regression expression are obtained from the supplied seeded data-generation code.

## Project Overview

This project implements Question 1, Part B of Homework 1 for APL745/AML7800: Deep Learning for Mechanics at IIT Delhi. It investigates how feature representations influence regression accuracy, the limitations of fixed-degree polynomial activations, and the computational trade-offs between closed-form and iterative optimization.

All models are implemented using NumPy. Hidden-layer parameters remain fixed; only the output weights are fitted. No automatic differentiation or pre-built machine learning models are used.

## 1. Basis Functions and Direct Solution

Three feature representations are implemented:

-   Polynomial: φ(x) = \[1, x, x²\]
-   Trigonometric: φ(x) = \[1, sin(x), cos(x)\]
-   Gaussian radial basis functions: φⱼ(x) = exp(−(x − cⱼ)² / 2), with centers at −1, 0 and 2.

The design matrix Φ contains the feature vectors for all input samples. The ridge-regression solution is:

**w = (ΦᵀΦ + λI)⁻¹ Φᵀt**

The implementation uses `numpy.linalg.solve` instead of explicitly computing a matrix inverse.

### Exact interpolation experiment

The seeded targets are (3.83, 3.69, 1.54), corresponding to x = (−1, 0, 2). Regularization is disabled for this experiment.

  ----------------------------------------------------------------------------------------------------
  Basis           Fitted weights                       Maximum training residual   Prediction at x = 1
  --------------- ---------------------------------- --------------------------- ---------------------
  Polynomial      (3.690000, −0.451667, −0.311667)                  2.22 × 10⁻¹⁵              2.926667

  Trigonometric   (2.645138, −0.737186, 1.044862)                   8.88 × 10⁻¹⁶              2.589358

  RBF             (2.658960, 1.907783, 1.252271)                    1.78 × 10⁻¹⁵              2.276521
  ----------------------------------------------------------------------------------------------------

The fitted coefficients agree with the independent reference calculations to within 10⁻⁶.

Despite interpolating the same training samples exactly, the models produce different held-out predictions. This demonstrates that training error alone cannot establish generalization quality: the choice of basis imposes a different inductive bias.

## 2. Fixed Random-Feature Neural Networks

### Dataset

A reproducible synthetic regression dataset is generated using the assignment's seeded utilities:

-   50 training samples and 200 test samples.
-   Inputs uniformly sampled between −3 and 3.
-   Underlying function: f(x) = a₁ sin(a₂x) + a₃x².
-   Independent Gaussian observation noise with standard deviation 0.15 in both datasets.

### Architecture and methodology

A single hidden layer maps each scalar input to H random features:

**hⱼ(x) = σ(wⱼx + bⱼ)**

Hidden weights and biases are sampled from a standard normal distribution and remain fixed. For each width, the same hidden parameters are shared across the five activation functions. New parameters are sampled for different widths.

The output is a linear combination of these features, fitted using the ridge solver with λ = 0.001.

Five activations are compared: step, sigmoid, ReLU, tanh and quadratic (poly2).

### Test MSE results

    Hidden width      Step   Sigmoid      ReLU          Tanh     Poly2
  -------------- --------- --------- --------- ------------- ---------
               2   1.52078   1.49581   0.89552       1.30283   0.88693
               4   0.60066   0.81851   1.00733       0.46769   0.94684
               8   0.96244   0.65363   0.37883       0.04317   0.94684
              16   0.84059   0.15880   0.20231       0.03483   0.94684
              32   0.24836   0.04917   0.22014   **0.02695**   0.94684
              64   0.10258   0.03613   0.05015       0.02782   0.94684

Tanh at H = 32 achieves the lowest observed test MSE. The activation comparison plot on page 2 of the results report illustrates the overall improvement of non-polynomial activations with width, although the improvement is not monotonic.

### Why quadratic activation saturates

Each quadratic hidden unit produces:

**(wx + b)² = w²x² + 2wbx + b²**

Any linear combination of such units remains a polynomial of degree at most two. Increasing width therefore cannot expand the representation beyond the three-dimensional space spanned by 1, x and x².

This explains the observed MSE plateau and illustrates why the density of polynomials of unrestricted degree does not imply universal approximation by a single hidden layer with a fixed-degree polynomial activation.

## 3. Direct versus Iterative Optimization

The optimization experiment uses tanh features with H = 32 and a separately seeded fixed hidden layer.

The mean-normalized ridge objective is:

**L(w) = \|\|Φw − t\|\|₂² / (2N) + λ\|\|w\|\|₂² / 2**

Its gradient is:

**∇L(w) = Φᵀ(Φw − t) / N + λw**

Gradient descent starts from zero weights and repeatedly applies:

**w ← w − η∇L(w)**

The matching direct solution is computed by solving:

**(ΦᵀΦ / N + λI)w = Φᵀt / N**

Both methods in this experiment minimize the same objective.

### Convergence and learning-rate stability

The Hessian is A = ΦᵀΦ / N + λI. For this positive-definite quadratic, constant-step gradient descent converges when 0 \< η \< 2 / λ_max(A).

-   Largest Hessian eigenvalue: 12.817619.
-   Theoretical stability limit: 0.156035.
-   Selected learning rate: 0.070216.
-   Final distance to direct weights after 10,000 iterations: 1.631383.
-   Final objective: 0.084728.

The convergence plot on page 5 of the report shows a decreasing weight distance, but the run does not reach a near-zero distance within 10,000 iterations.

    Learning rate   Iterations   Final weight distance Status
  --------------- ------------ ----------------------- ---------------
            0.001        5,000                  8.7730 Not converged
             0.01        5,000                  7.2910 Not converged
              0.1        5,000                  2.5572 Not converged
              1.0           13           2.1249 × 10¹² Divergent

The divergence at η = 1 is consistent with the theoretical stability bound. Smaller stable learning rates can still require many iterations because different Hessian eigendirections converge at different rates.

### Runtime comparison

The timing experiment uses a weight-distance tolerance of 0.0001 and a maximum of 200,000 gradient descent iterations.

  ---------------------------------------------------------------------------------------------------
     Width   Direct solve (s)   Gradient descent (s)   GD iterations   Final distance GD converged?
  -------- ------------------ ---------------------- --------------- ---------------- ---------------
         8           0.000124               0.529526          31,189    9.9988 × 10⁻⁵ Yes

        32           0.000089               1.335929          81,678    9.9995 × 10⁻⁵ Yes

       128           0.066005               3.638980         200,000        0.0047096 No

       512           0.038022               4.384632         200,000          0.22698 No
  ---------------------------------------------------------------------------------------------------

The direct solver is faster in all four recorded experiments. At widths 128 and 512, the gradient descent timings represent incomplete runs, not time to convergence. Timings are hardware-dependent and include gradient descent diagnostic logging and stopping checks.

Forming the dense normal equations costs O(NH²), and a general dense solve costs O(H³). Each gradient descent iteration costs O(NH), but the total cost depends on the number of iterations required. In large nonlinear neural networks, closed-form solutions are generally unavailable, making iterative gradient-based optimization essential.

## Implementation Notes and Limitations

-   Part B(ii) uses unnormalized normal equations with λ = 0.001, whereas Part B(iii) uses a mean-normalized objective with the same numerical λ. These conventions imply different effective regularization strengths: the normalized objective corresponds to Nλ in the unnormalized equations.
-   The direct and iterative solvers in Part B(iii) are internally consistent, but the direct reference is not the exact fitted model from Part B(ii), because both the hidden features and regularization convention differ.
-   The activation-width sweep uses one seeded realization per width. The reported best test MSE is a descriptive comparison, not an independently validated estimate after model selection.
-   The script implements gradient descent through `optimize_by_gd` rather than the exact `gradient_descent` interface specified by the assignment. Compatibility with the original grading interface is therefore not claimed.

## Repository Structure

``` text
basis-functions-and-universal-approximation/
├── README.md
├── 1b.py
└── Part B results.pdf
```

## Running the Project

Requirements: Python 3.10 or later, NumPy and Matplotlib.

``` bash
pip install numpy matplotlib
python 1b.py
```

The script generates the synthetic datasets internally, prints the numerical results and saves four plots:

-   `bii_activation_comparison.png`
-   `biii_a_tanh_convergence.png`
-   `biii_b_learning_rate_sweep.png`
-   `biii_c_runtime_comparison.png`

The results report contains the original numerical outputs, plots and interpretation. Runtime measurements may vary between systems.

## Key Takeaways

-   Exact interpolation does not guarantee accurate predictions on unseen inputs.
-   Activation choice determines the expressive capacity of a fixed-feature model.
-   Increasing width cannot overcome the degree restriction of a quadratic activation.
-   Gradient descent stability depends on the curvature of the objective.
-   Closed-form optimization is particularly effective for small fixed-feature regression problems, whereas gradient-based methods enable training of large nonlinear networks.

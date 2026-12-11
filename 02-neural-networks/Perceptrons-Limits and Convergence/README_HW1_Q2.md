# Perceptrons: Convergence, Limits, and Escaping Them by Hand

## Problem Statement

**APL745/AML7800 — Homework 1, Question 2 (Part B, with the numerical experiment from A(ii)).**

Given a personalized, linearly separable binary dataset of N two-dimensional inputs x with labels y ∈ {−1, +1}, implement the classical perceptron and investigate its convergence and representational capabilities.

The perceptron uses a linear score s = wᵀx + b and a hard-threshold decision. With the bias absorbed into the augmented input x̃ = [x₁, x₂, 1] and parameter vector θ = [w₁, w₂, b], the assignment's mistake-driven learning rule becomes:

**θ ← θ + yx̃ whenever y(θᵀx̃) ≤ 0, starting from θ = 0.**

### B(i) — Train and verify the mistake bound

For a linearly separable dataset, define R as the maximum input norm and γ as a positive separating margin measured using a unit-norm separator. Novikoff's theorem bounds the total number of mistakes M by:

**M ≤ (R/γ)²**

Implement `train_perceptron(X, y, max_epochs)`, train on the seeded dataset, compare the observed mistake count with the theoretical bound from A(ii), and discuss its tightness.

### B(ii) — Multiclass classification via one-vs-rest

Using `generate_multiclass_data(seed)`, train one binary perceptron per class on a seeded 80%/20% training-validation split. Report validation accuracy and explain why successful classification does not contradict the impossibility of representing XOR using a single threshold unit.

### B(iii) — Hand-constructing a network without training

Implement `forward_fcn(X, weights, biases, activations)` to evaluate a fully connected network on a batch of inputs. Derive and hard-code a two-layer threshold network with two hidden units implementing the compound safety condition:

**y = (x₁ ∨ x₂) ∧ ¬x₃**

Here x₁, x₂ and x₃ are binary inputs, representing, for example, overstressed, fatigued and reinforced states. Verify the network against all eight possible input combinations.

**Constraints:** No automatic differentiation or gradient-descent training. Parts B(i) and B(ii) must use the mistake-driven perceptron update; B(iii) must use manually derived parameters without training.

Source: HW1.pdf, Question 2. The requirements above are summarized with the original mathematical problem expressions retained.

## Project Overview

This project implements binary and multiclass perceptrons from scratch in NumPy, experimentally verifies a classical convergence guarantee, and constructs a feedforward threshold network using Boolean logic rather than optimization.

## 1. Binary Perceptron and Convergence

### Dataset and implementation

The seeded generator creates 60 two-dimensional points with labels −1 and +1. Points are generated on opposite sides of a randomly oriented separating line, with random spread along the perpendicular direction. A constant feature of 1 is appended to incorporate the bias.

The implementation initializes all parameters to zero, visits the samples sequentially, and updates only when the signed score is non-positive. Training terminates after a complete epoch without updates or after 1,000 epochs.

A mistake-driven update increases the signed score of the current example by ||x̃||₂². For linearly separable data, the convergence theorem guarantees finitely many updates; this guarantee does not apply to non-separable data.

### Estimating the mistake bound

The implementation uses the learned separating vector to calculate a valid positive margin in augmented feature space:

- R = maxᵢ ||x̃ᵢ||₂
- θ_unit = θ / ||θ||₂
- γ = minᵢ yᵢ(θ_unitᵀx̃ᵢ)
- Bound = (R/γ)²

This is the margin of the learned separator, not necessarily the maximum achievable margin.

### Results

| Metric | Value |
|---|---:|
| Number of samples | 60 |
| Maximum augmented norm R | 4.0769 |
| Estimated margin γ | 0.1342 |
| Theoretical mistake bound | 922.51 |
| Rounded-up bound | 923 |
| Observed mistakes | 2 |
| Epochs until convergence | 2 |
| Bound satisfied | Yes |

The rounded-up bound is over 461 times the observed mistake count. This illustrates the conservative nature of a worst-case convergence guarantee, particularly when the estimated margin is small. The calculation uses full-precision values rather than the rounded values displayed in the table.

## 2. Multiclass One-vs-Rest Perceptron

### Dataset

The multiclass generator produces four Gaussian clusters with 40 samples per class. Cluster centers are arranged around a circle of radius 6, and the coordinate noise has standard deviation 0.7. The generator shuffles the dataset using the personalized seed before splitting it.

### Methodology

For each class c, construct binary labels equal to +1 for members of c and −1 for all other samples. Train an independent perceptron using the same mistake-driven update as in the binary experiment.

For a validation input x̃, calculate the raw linear score for each class:

**s_c(x̃) = θ_cᵀx̃**

Predict the class with the largest score: **ŷ = argmax_c s_c(x̃)**.

### Results

| Metric | Value |
|---|---:|
| Total samples | 160 |
| Training samples | 128 |
| Validation samples | 32 |
| Number of classes | 4 |
| Correct validation predictions | 32/32 |
| Validation accuracy | **100.00%** |

The result is consistent with the well-separated cluster geometry. It demonstrates successful one-vs-rest classification on this split, not guaranteed perfect accuracy on arbitrary datasets.

### Relationship to XOR

XOR assigns positive labels to (0, 1) and (1, 0), and negative labels to (0, 0) and (1, 1). The convex hulls of the two classes intersect, so no single linear boundary separates them. The multiclass experiment does not contradict this limitation: its clusters admit one-vs-rest linear separators.

## 3. Hand-Constructed Feedforward Network

The generic forward evaluator applies an affine transformation followed by the requested activation at each layer:

**Z = HW + b**

The supplied implementation supports step and linear activations. For the step activation, S(z) = 1 when z ≥ 0 and 0 otherwise.

### Architecture and parameter derivation

The network has three inputs, two hidden threshold units and one output threshold unit (3 → 2 → 1).

The first hidden unit computes OR:

**h₁ = S(x₁ + x₂ − 0.5)**

The second hidden unit computes NOT:

**h₂ = S(−x₃ + 0.5)**

The output unit computes AND:

**ŷ = S(h₁ + h₂ − 1.5)**

Using the row-vector convention of the code, the parameters are:

```text
W_hidden = [[1,  0],
            [1,  0],
            [0, -1]]
b_hidden = [-0.5, 0.5]

W_output = [[1],
            [1]]
b_output = [-1.5]
```

All weights and biases are manually specified. No training is performed.

### Exhaustive truth-table verification

| x₁ | x₂ | x₃ | Predicted | Expected | Match |
|---:|---:|---:|---:|---:|---|
| 0 | 0 | 0 | 0 | 0 | Yes |
| 0 | 0 | 1 | 0 | 0 | Yes |
| 0 | 1 | 0 | 1 | 1 | Yes |
| 0 | 1 | 1 | 0 | 0 | Yes |
| 1 | 0 | 0 | 1 | 1 | Yes |
| 1 | 0 | 1 | 0 | 0 | Yes |
| 1 | 1 | 0 | 1 | 1 | Yes |
| 1 | 1 | 1 | 0 | 0 | Yes |

**Result: 8/8 correct outputs.**

### Interpretation and mathematical clarification

The network demonstrates how hidden units can decompose a compound Boolean expression into simpler logical operations. However, unlike XOR, this particular compound function is itself linearly separable. A single threshold unit can also implement it:

**y = S(x₁ + x₂ − 2x₃ − 0.5)**

When x₃ = 0, this reduces to OR; when x₃ = 1, the score is always negative. Thus the two-layer construction satisfies the assignment's architecture requirement, but does not establish that a hidden layer is necessary for this specific function. The broader expressivity claim is correctly illustrated by XOR, as discussed in Part A.

## Implementation Notes and Limitations

- The binary bound is calculated consistently in augmented feature space to account for the bias update. It is not the maximum-margin bound.
- The validation accuracy is based on a single seeded split of a synthetic dataset.
- The forward evaluator supports arbitrary compatible layer widths and depths, with step and linear activations; other activation names are rejected.
- The accompanying report incorrectly claims that the compound safety condition cannot be represented by a single perceptron. The counterexample above corrects this interpretation without altering the original implementation.

## Repository Structure

```text
perceptron-learning-and-convergence/
├── README.md
├── Problem2.py
└── Problem2 PartB report.pdf
```

## Running the Project

Requirements: Python 3.9 or later and NumPy.

```bash
pip install numpy
python Problem2.py
```

The script generates its datasets internally using the personalized seed, prints the mistake-bound comparison, evaluates multiclass validation accuracy, and verifies all eight Boolean inputs. No external dataset is required. The reported numerical outputs were reproduced by executing the supplied script.

## Key Takeaways

- The perceptron converges on linearly separable data, with a mistake count bounded by the input norms and separating margin.
- Worst-case theoretical guarantees can be substantially looser than observed performance.
- One-vs-rest classification extends binary perceptrons to multiclass problems.
- Hidden layers enable modular composition of logical operations, although not every compound Boolean function requires a hidden layer.

## References

- APL745/AML7800: Deep Learning for Mechanics, Homework 1, Question 2.
- Novikoff's perceptron convergence theorem (1962), as introduced in the assignment.
- `Problem2 PartB report.pdf` — original experimental results.

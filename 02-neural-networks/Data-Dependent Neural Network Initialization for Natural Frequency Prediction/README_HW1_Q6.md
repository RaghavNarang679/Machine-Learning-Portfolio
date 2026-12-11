# Deep Network Initialization for Natural Frequency Prediction

## Problem Statement — Homework 1, Question 6

Predict the first three bending natural frequencies (f₁ < f₂ < f₃, in Hz) of a rotating, tapered cantilever blade from 14 input features. The blade has a rectangular cross-section, linearly varying thickness and pretwist, and is clamped to a rotating hub. Centrifugal tension increases its natural frequencies.

The objective is to minimize prediction RMSE under a fixed training budget by modifying only the initialization function `init(shapes, rng, X, Y, fwd)` in the supplied harness.

The prescribed network is:

- Input: 14 standardized features.
- Hidden layers: 24 layers, each with 64 neurons.
- Hidden activation: φ(z) = z × sigmoid(1.5z), where sigmoid(u) = 1 / (1 + exp(−u)).
- Output: three linear units predicting standardized frequencies.

For hidden layer l, the forward computation is zₗ = Wₗhₗ₋₁ + bₗ and hₗ = φ(zₗ). The final layer is linear. Training minimizes the mean squared error between standardized predictions and targets. Evaluation uses physical frequencies after reversing target standardization:

**RMSE = sqrt(mean((f_pred − f_true)²))**, in Hz, across specimens, modes and all three runs.

| Frozen training parameter | Value |
|---|---:|
| Optimizer | SGD with momentum |
| Learning rate | 0.05 |
| Momentum | 0.9 |
| Batch size | 128 |
| Global gradient norm clip | 1.0 |
| Maximum gradient updates per run | 800 |
| Seeds | 11, 22, 33 |
| Initialization time cap | 60 seconds |

No model-loss gradients, automatic differentiation or finite-difference gradient substitutes are allowed inside initialization. All random draws must use the supplied generator. Architecture, parameter shapes and the training harness must remain unchanged.

The assignment also requests initialization justification, activation-scale statistics across all 24 layers, training curves against the supplied baseline, validation evidence for individual design decisions and public leaderboard results. The private leaderboard determines the competition marks. Its specimens are enriched in high rotor speeds relative to the training and public sets.

## Project Overview

This project explores how data-dependent initialization can improve a very deep network when architecture and optimization cannot be tuned. Five successive strategies investigate signal propagation, analytical output-layer fitting and domain-informed nonlinear features. The final strategy uses existing first-layer neurons to encode blade-length and low-density hinge features, achieving a reported Kaggle RMSE of approximately 10.5 Hz.

## Dataset

The competition supplies 20,000 labelled training specimens and 8,000 unlabelled test specimens.

| Feature group | Columns |
|---|---|
| Geometry | blade_length_m, chord_cm, thickness_root_mm, thickness_tip_mm, hub_radius_cm, pretwist_deg |
| Material properties | E_GPa, density_g_cm3, poisson_ratio |
| Operating condition | rotor_speed_rev_s |
| Manufacturing and quality | cure_temperature_c, fibre_volume_fraction, balance_sensor_reading, surface_quality_index |
| Targets | f1_hz, f2_hz, f3_hz |

The harness standardizes inputs and targets using training-set means and standard deviations. The public/private leaderboard split is 30/70.

## Theoretical Background

### Signal propagation in deep networks

Repeated affine transformations and nonlinear activations can cause activation scales to shrink or grow substantially with depth. QR-based initialization and data-dependent preactivation scaling aim to control this behavior. The frozen activation is smooth and approximately linear for sufficiently positive inputs, while suppressing sufficiently negative inputs.

### Physics-informed representation

For an ideal uniform stationary cantilever, bending frequencies scale with sqrt(EI/(ρA)) / L², where E is Young's modulus, I is the area moment of inertia, ρ is density, A is cross-sectional area and L is length. This is intuition rather than an exact model for the tapered rotating blades in this dataset. It motivates nonlinear features for length and density.

## Methodology: Five Initialization Attempts

| Attempt | Main strategy | Reported Kaggle RMSE (Hz) |
|---:|---|---:|
| 1 | Gaussian weights, layerwise normalization, analytical regularized least-squares readout | 17.5 |
| 2 | QR-based orthogonal initialization, preactivation scaling, bias jitter and ridge readout | ≈18.59 |
| 3 | Supervised linear directions, rotor-speed direction and speed-weighted ridge | 20.08 |
| 4 | 16 blade-length hinge units | 14.33 |
| 5 | Blade-length hinges plus six low-density hinges and target-specific ridge | **≈10.5** |

Attempt 1 controls the scale of hidden representations but leaves them largely random. Attempt 2 uses orthogonal directions and regularization; its recorded score is worse than Attempt 1, despite the conditioning motivation. Attempt 3 adds supervised directions from least-squares coefficients and weights high-speed observations more heavily, but does not improve the reported score. Attempts 4 and 5 provide nonlinear features directly through initialization rather than requiring the limited SGD budget to discover them.

## Final Implementation

### 1. Orthogonal initialization and preactivation normalization

For each hidden layer, a Gaussian random matrix is factorized using QR decomposition. Signs of the diagonal of R are used to adjust Q; the rectangular first-layer matrix has orthonormal columns before subsequent modifications.

Given the current hidden representation H, compute P = HWᵀ. For each neuron j, rescale its weight row using:

**sⱼ = 0.425 / max(std(Pⱼ), 10⁻¹²)**

After scaling, recompute P and initialize the bias as:

**bⱼ = −mean(Pⱼ) + 0.1125 × εⱼ**, where εⱼ is standard normal noise.

This targets a preactivation standard deviation of 0.425 for ordinary neurons. It is a data-dependent scaling rule, not a single theoretical activation gain. The later hinge overrides intentionally do not preserve that target scale.

### 2. Blade-length hinge initialization

Repurpose the first 16 neurons in the first hidden layer. For each percentile threshold q of standardized blade length x_L, set every weight except the length coefficient to zero:

**z = 1.5(x_L − q)**

**h = z / (1 + exp(−1.5z))**

Percentile knees: 1, 3, 6, 10, 15, 20, 26, 33, 40, 50, 60, 70, 75, 80, 85 and 90.

These smooth hinge-like functions provide different transition locations, helping represent steep nonlinear frequency changes with length.

### 3. Low-density hinge initialization

Repurpose six more neurons (zero-based rows 16–21) using standardized density x_ρ. Threshold percentiles are concentrated in the lower tail:

**pᵢ = 2 + 38 × (i / 5)¹·⁵**, for i = 0, 1, 2, 3, 4, 5.

For each corresponding threshold q, use:

**z = 1.5(q − x_ρ)**

The reversed sign emphasizes densities below each threshold. The report motivates this choice through the observed low-density material group and the approximate frequency dependence on sqrt(E/ρ).

The first layer retains 42 ordinary initialized neurons. No units or layers are added. After the overrides, preactivations are recomputed before propagating to the next layer.

### 4. Analytical output-layer initialization

Propagate the standardized training inputs through all 24 initialized hidden layers. Let H be the final hidden feature matrix and A = [H, 1] the matrix augmented with a bias column.

Min-max normalize standardized rotor speed to uᵢ in [0, 1], then compute sample weights:

**wᵢ = (1 + 2uᵢ) / mean(1 + 2u)**

Let D = diag(w) and R = diag(1, ..., 1, 0). For each target j, solve the weighted ridge system:

**(AᵀDA + λⱼR)cⱼ = AᵀDyⱼ**

This minimizes weighted squared residuals plus an L2 penalty on output coefficients, excluding the intercept. The target-specific ridge coefficients are λ₁ = 1.0, λ₂ = 1.0 and λ₃ = 0.75. The solution is obtained with `numpy.linalg.solve`, not an explicit inverse.

The analytically fitted readout is only an initialization; the frozen harness subsequently trains all layers using SGD on its original unweighted standardized MSE objective.

## Results and Interpretation

The final reported score of approximately 10.5 Hz is about 40% lower than Attempt 1 and 26.7% lower than Attempt 4. The report also describes a mean hold-out improvement of about 5.8 Hz for low-density hinges across three replica seed sets. It does not supply the absolute per-seed validation RMSE values for that comparison.

The experiments suggest that feature representation matters more than simply tuning the readout. Specialized neurons can supply useful nonlinear structure before training begins, but each replaces a generic direction. The report notes that increasing the number of length hinges did not always improve performance and that several other candidate hinge features were indistinguishable from seed variability.

## Validation and Reproducibility

The supplied `--validate` mode uses the first 80% of training rows for fitting and the remaining 20% for hold-out evaluation, without an additional shuffle in the driver. It reports RMSE in Hz separately for seeds 11, 22 and 33. The submission mode fits on all labelled rows and writes predictions for every test specimen, target and seed; it does not average the three runs.

## Implementation Notes and Limitations

- The final script still computes supervised first-layer directions and a rotor-speed direction, but the blade-length hinges overwrite rows 0–15, including all four of those directions. Thus they do not survive in the final initialized network. Rotor-speed weighting remains active in the readout.
- The report's summary gives approximately 10.5 Hz, while its conclusion rounds this to approximately 10 Hz. This README uses the more specific reported figure. The leaderboard split associated with the reported score is not explicitly identified in the report.
- The supplied report does not include baseline-versus-final training curves, complete 24-layer activation statistics, an absolute validation RMSE table or the PyTorch version. These assignment requirements cannot be verified from the supplied materials; no missing values are invented.
- Earlier attempts are described in the report; only the final implementation is included here. The recorded scores are not a controlled single-variable ablation in every case.
- The script header calls the task Question 2, reflecting the starter naming, but the assignment identifies it as Question 6.
- Results are reported from the supplied report, not independently reproduced: the competition CSV files are not included. Compliance with the frozen original starter and the initialization time cap has not been independently tested.

## Repository Structure

```text
deep-network-weight-initialisation/
├── README.md
├── q2_attempt5.py
└── Problem6 Report Final.pdf
```

## Running the Project

Install Python 3, NumPy and PyTorch:

```bash
pip install numpy torch
```

Obtain `train.csv` and `test.csv` from the competition and place them in the working directory.

Local hold-out evaluation:

```bash
python q2_attempt5.py --validate
```

Generate a submission:

```bash
python q2_attempt5.py --train train.csv --test test.csv --out submission.csv
```

The submission contains `id,frequency_hz`, with IDs formatted as specimenID_mode_run. For 8,000 test specimens, three modes and three runs, the expected number of prediction rows is 72,000.

## Key Takeaways

- Initialization can encode domain knowledge without changing network architecture.
- Data-dependent scaling controls the initial preactivation regime in a deep network.
- Analytical ridge fitting provides a useful starting point for the output layer.
- Targeted nonlinear features can outperform generic initialization and readout tuning under a limited training budget.
- Repeated validation and subgroup analysis are important when the evaluation distribution differs from training.

## References

- APL745/AML7800 Homework 1, Question 6: Initialising a Deep Network Under a Fixed Training Budget.
- [Kaggle competition: APL745 HW1 Initialisation](https://www.kaggle.com/competitions/apl745-hw1-initialisation).
- `Problem6 Report Final.pdf` — technical report on five initialization attempts.

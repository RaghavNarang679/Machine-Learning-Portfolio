# AdamW vs. Muon: Update Geometry and Width Transfer

## Problem Statement --- Homework 1, Question 4

APL745/AML7800: Deep Learning for Mechanics, IIT Delhi.

Implement the hidden-layer Muon optimizer from scratch and compare it with AdamW on a controlled synthetic regression problem. Investigate optimization geometry, generalization under label noise, and whether learning rates calibrated at one network width transfer to a larger network.

### A. Dataset and model scaling

Draw independent 20-dimensional standard normal inputs using a single PyTorch generator seeded with 123, in the order training, validation, test, then training noise. The dataset sizes are 256, 512 and 2,048 respectively.

The exact latent regression function is:

\*\*g\*(x) = sin(x₁ + 0.7x₂) + 0.5x₃x₄ + 0.25(x₅² − 1) + 0.15x₆\*\*

Add independent Gaussian noise ε with mean zero and standard deviation 0.35 to training labels only. Define μᵧ and sᵧ as the mean and population standard deviation of the clean training targets.

-   Noisy training target: (g\*(x) + ε − μᵧ) / sᵧ
-   Clean validation and test target: (g\*(x) − μᵧ) / sᵧ

Use the bias-free network:

**f(x) = W₃ ReLU(W₂ ReLU(W₁x))**

W₁ has shape m × 20, W₂ has shape m × m, and W₃ has shape 1 × m. Consider m = 64 and 128 and initialization seeds 0, 1 and 2. Initialize the hidden matrices using Kaiming normal initialization and the output matrix using a normal distribution with variance 1/m.

### B. Implement and verify Muon

Use momentum μ = 0.95, decoupled weight decay λ = 0.01, and five Newton--Schulz iterations with ε = 10⁻⁷ and coefficients (a, b, c) = (3.4445, −4.7750, 2.0315).

Normalize the working matrix by its Frobenius norm plus ε, transposing tall matrices before iteration and transposing back afterward. The iteration is:

**X ← aX + b(XXᵀ)X + c(XXᵀ)²X**

Verify the matrix iteration against five applications of the scalar polynomial φ(s) = as + bs³ + cs⁵ on the normalized singular values of diag(1, 0.1, 0.01, 0.001), with maximum absolute error below 10⁻⁵.

For gradient Gₜ, the specified hidden-layer update is:

-   Mₜ = 0.95Mₜ₋₁ + 0.05Gₜ
-   Nₜ = 0.05Gₜ + 0.95Mₜ
-   Oₜ = NS5(Nₜ)
-   Wₜ₊₁ = (1 − ηλ)Wₜ − 0.2η √max(d_out, d_in) Oₜ

Do not use SVD, eigendecomposition, matrix inversion or a pre-built Muon optimizer inside the update. Use AdamW for the output matrix in both methods, with learning rate 0.003, β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸ and weight decay 0.01. The AdamW baseline uses the same settings for hidden matrices except for the tuned learning rate.

### C. Learning-rate calibration and width transfer

Train for 300 full-batch updates, logging clean validation MSE at steps 0, 10, ..., 300. Select each run's checkpoint using minimum clean validation MSE. Tune hidden learning rates at width 64 using the mean best validation MSE across three seeds:

-   AdamW: 0.003, 0.01, 0.03, 0.05, 0.1
-   Muon: 0.01, 0.03, 0.05, 0.1

Transfer the selected rates to width 128 without retuning. Assign infinite score to divergent runs (non-finite values or training MSE above 10⁶). Do not use test data for learning-rate or checkpoint selection.

### D--E. Required outputs and interpretation

Report the learning-rate sweep, validation curves with mean ± sample standard deviation, step-50 W₂ singular-spectrum and stable-rank diagnostics, final checkpoint metrics and clean test MSE versus width. Interpret the update geometry, label-noise fitting, width transfer and limitations of the comparison.

## Implementation and Methodology

The notebook uses PyTorch autograd for gradients, built-in AdamW for the baseline and output layer, and a custom float32 Muon update for W₁ and W₂. Momentum buffers start at zero. The Newton--Schulz routine uses matrix multiplications rather than an explicit SVD; SVD is reserved for verification and diagnostics.

The parameter count is **P(m) = m² + 21m**, verified by counting tensor elements.

    Width   Parameters
  ------- ------------
       64        5,440
      128       19,072

The generated clean training statistics are μᵧ = 0.07126827 and sᵧ = 0.93590707. All reported MSE values are in standardized target units.

The Newton--Schulz unit test reports maximum absolute error **2.38 × 10⁻⁷**, below the required tolerance. This verifies agreement with the scalar polynomial, not exact orthogonalization.

## Experimental Results

### Learning-rate sweep at width 64

  ----------------------------------------------------------------------------------------
  Optimizer               Hidden LR   Best validation MSE (mean ± SD)   Mean selected step
  -------------- ------------------ --------------------------------- --------------------
  AdamW                       0.003               0.675012 ± 0.047750                70.00

  AdamW                        0.01               0.613580 ± 0.046385               200.00

  AdamW                    **0.03**           **0.576404 ± 0.085342**               123.33

  AdamW                        0.05               0.576690 ± 0.125851                80.00

  AdamW                         0.1               0.802044 ± 0.216871                33.33

  Muon                         0.01               0.695909 ± 0.076401               153.33

  Muon                         0.03               0.679766 ± 0.075787               210.00

  Muon                     **0.05**           **0.592787 ± 0.014058**               263.33

  Muon                          0.1               0.631740 ± 0.038548               170.00
  ----------------------------------------------------------------------------------------

The selected hidden learning rates are 0.03 for AdamW and 0.05 for Muon. The notebook plots validation MSE trajectories for both widths, with shaded one-sample-standard-deviation bands across seeds.

### Final checkpoint performance

All values are mean ± sample SD across three initialization seeds. Each checkpoint is selected using clean validation MSE.

  ---------------------------------------------------------------------------------------------------------------------
       Width Optimizer       Selected step   Noisy train MSE   Clean train MSE   Clean validation MSE    Clean test MSE
  ---------- ----------- ----------------- ----------------- ----------------- ---------------------- -----------------
          64 AdamW         123.33 ± 153.73   0.0938 ± 0.0876   0.1786 ± 0.0347        0.5764 ± 0.0853   0.6100 ± 0.0734

          64 Muon           263.33 ± 47.26   0.0077 ± 0.0008   0.1576 ± 0.0062        0.5928 ± 0.0141   0.6268 ± 0.0392

         128 AdamW           56.67 ± 20.82   0.3252 ± 0.2517   0.3593 ± 0.2225        0.6517 ± 0.1455   0.6876 ± 0.1204

         128 Muon           163.33 ± 11.55   0.0112 ± 0.0006   0.1609 ± 0.0035        0.5830 ± 0.0318   0.5990 ± 0.0175
  ---------------------------------------------------------------------------------------------------------------------

At width 64, AdamW has the lower mean clean test MSE. At width 128, Muon has the lower mean clean test MSE and smaller observed variation across seeds. Under the transferred rates, AdamW's mean test MSE increases by approximately 12.7%, while Muon's decreases by approximately 4.4%.

## Update Geometry: Singular Spectrum and Stable Rank

Stable rank is defined as **r(A) = \|\|A\|\|F² / \|\|A\|\|op² = Σᵢ σᵢ² / σ₁²**, where σ₁ is the largest singular value.

The notebook records the following diagnostic for W₂ at width 64, seed 0, step 50:

  Recorded matrix                   Stable rank
  ------------------------------- -------------
  N50 (captured momentum proxy)        1.159594
  NS5(N50)                            33.475037

The recorded spectrum becomes substantially flatter after NS5. Stable rank increases approximately 28.9-fold, indicating that the transformed update distributes energy across more singular directions rather than concentrating it in the dominant direction. The output singular values are not all one, so five tuned polynomial iterations should not be described as exact orthogonalization.

**Diagnostic implementation caveat:** the notebook captures N50 = 0.05G + 0.95M_old before updating the momentum buffer. The actual Muon step uses N = 0.05G + 0.95M_new, where M_new = 0.95M_old + 0.05G. Thus the saved matrices and stable ranks describe a proxy, not the exact applied update. The optimizer itself uses the correct sequence. To satisfy the diagnostic requirement exactly, compute M_new before capturing N50 and rerun the diagnostic. The values above are the original saved outputs, not corrected results.

## Interpretation and Limitations

-   Noisy training MSE measures fit to corrupted observations, whereas clean validation and test MSE measure recovery of the latent function. With thousands of parameters and only 256 training examples, fitting noise is possible. Muon's much smaller noisy training MSE at width 64 does not yield the best clean test MSE. Optimization geometry and implicit bias may affect generalization, but this experiment does not isolate their causal contributions.
-   Width transfer favors Muon in these recorded runs. This does not establish superiority over AdamW independently retuned at width 128, nor universal optimizer superiority.
-   Applying Muon to hidden matrices exploits their matrix geometry, while keeping AdamW on the output layer controls the comparison and avoids imposing the same matrix transformation on every parameter type.
-   The experiment uses one synthetic dataset, three initialization seeds, two widths and a fixed 300-step budget. It does not establish large-model pretraining performance or statistical significance. No wall-clock efficiency comparison is reported.

## Repository Structure

``` text
adamw-vs-muon-optimisation/
├── README.md
└── HW1_DL_Prob_4.ipynb
```

## Running the Project

Install Python, Jupyter and the dependencies:

``` bash
pip install torch numpy pandas matplotlib jupyter
jupyter notebook HW1_DL_Prob_4.ipynb
```

Run the cells in order. No external dataset is required. The notebook generates the dataset, verifies NS5, performs the learning-rate sweep and transfer experiments, displays tables and plots, and saves the diagnostic tensors `N50_W2_seed0.pt` and `O50_W2_seed0.pt`. The notebook repeats the sweep in its final reporting workflow; this is redundant but preserves the original implementation.

## Key Takeaways

Muon reshapes the geometry of matrix updates through a polynomial singular-value transformation. In this controlled experiment it transfers its selected learning rate more robustly to the larger width, while AdamW performs slightly better at the smaller width. Validation-based checkpoint selection is essential when training on noisy labels.

## Reference

APL745/AML7800, Homework 1, Question 4 --- Modern Optimisers Implementation: AdamW vs. Muon, Update Geometry, and Width Transfer. Numerical results are taken from the supplied notebook's stored outputs; training was not rerun for this README.

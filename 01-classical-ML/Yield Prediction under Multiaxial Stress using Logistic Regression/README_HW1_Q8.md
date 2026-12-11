# Yield Onset under Multiaxial Stress: Physics-Informed Logistic Regression

## Problem Statement (Homework 1 --- Question 8)

Given a multiaxial stress state and the material yield strength, predict whether the material has yielded (y = 1) or not (y = 0). The labels approximately follow the von Mises yield criterion:

**σ_vm ≥ σ_Y**

where the equivalent von Mises stress is defined by:

**σ_vm² = σ_xx² + σ_yy² + σ_zz² − σ_xxσ_yy − σ_yyσ_zz − σ_zzσ_xx + 3(τ_xy² + τ_yz² + τ_zx²)**

The dataset includes measurement noise and some mislabelled examples, so perfect classification is not expected.

The assignment consists of four parts:

-   **A --- Logistic regression (10 marks):** Implement seeded gradient-descent training with binary cross-entropy and L2 regularization on weights only, together with probability and class prediction methods.
-   **B --- Feature engineering (6 marks):** Implement the prescribed ten-dimensional quadratic feature map: φ(x) = \[σ_xx², σ_yy², σ_zz², τ_xy², τ_yz², τ_zx², σ_xxσ_yy, σ_yyσ_zz, σ_zzσ_xx, σ_Y²\]. Learn the coefficients rather than hard-coding the yield criterion.
-   **C --- Comparison (6 marks):** Compare raw and engineered features on a train-validation split for at least two regularization strengths, and discuss the higher mean yield strength in the test set.
-   **D --- Submission (3 marks):** Train the final model on the complete training dataset and generate `submission_q8.csv` with exactly the columns `id,yielded`.

The model must be implemented without automatic differentiation or pre-built classifiers. The assignment permits NumPy, pandas and Matplotlib; this implementation uses NumPy only.

## Project Overview

Completed as part of APL745/AML7800: Deep Learning for Mechanics, Homework 1, at IIT Delhi, this project investigates how physical knowledge can improve the expressive capacity of a simple classifier. Instead of adding hidden layers, it transforms stress variables into features that reflect the mechanics of yielding.

## Dataset

The assignment provides `q8_yield_train.csv` (15,000 labelled samples) and `q8_yield_test.csv` (hidden labels). The seven physical inputs are three normal stresses, three shear stresses and the material yield strength. The process columns `temperature_c`, `strain_rate` and `batch_id` are excluded from both models. The target is `yielded`.

## Theoretical Background

### Von Mises yielding and feature representation

The von Mises criterion describes yielding in terms of distortional stress. Its ideal decision function is g(x) = σ_vm² − σ_Y², with yielding when g(x) ≥ 0. In the prescribed feature ordering, the ideal coefficient vector is proportional to \[1, 1, 1, 3, 3, 3, −1, −1, −1, −1\], with zero bias. This is a theoretical reference only; the implementation learns all coefficients and the bias from data.

Raw-feature logistic regression has a linear decision boundary in the seven original variables. Logistic regression on the engineered features remains linear in feature space but represents a quadratic boundary in the original variables. This supplies the necessary squared and interaction terms without introducing a neural network.

### Logistic regression and optimization

For a feature matrix X, weights w and bias b:

-   Logits: z = Xw + b
-   Probabilities: p = sigmoid(z) = 1 / (1 + exp(−z))
-   Prediction: y_hat = 1 if p ≥ 0.5, otherwise 0.

The mean regularized binary cross-entropy objective is:

**L(w,b) = −(1/N) Σᵢ \[yᵢ log(pᵢ) + (1 − yᵢ) log(1 − pᵢ)\] + (λ/2)\|\|w\|\|₂²**

The derivative of binary cross-entropy with respect to each logit, including the mean reduction, is (pᵢ − yᵢ)/N. Applying the chain rule gives:

**grad_w = Xᵀ(p − y)/N + λw**

**grad_b = mean(p − y)**

Full-batch gradient descent updates w ← w − η grad_w and b ← b − η grad_b. The bias is not regularized.

## Implementation and Methodology

The implementation exposes `featurize`, `LogisticRegression.fit`, `predict_proba`, `predict` and `_loss_and_grad`. The last method evaluates the objective and gradients at supplied parameters independently of the stored model state, enabling finite-difference checks. The report records successful public tests.

The sigmoid uses separate expressions for positive and negative logits to avoid exponential overflow. Probabilities are clipped to \[10⁻¹², 1 − 10⁻¹²\] for loss evaluation. The feature map returns an N × 10 NumPy array.

### Training configuration

  Parameter                  Value
  -------------------------- -------------------------------------------
  Train-validation split     80:20 (12,000 / 3,000)
  Split seed                 0
  Weight initialization      Gaussian, mean 0, standard deviation 0.01
  Initial bias               0
  Initialization seed        0
  Learning rate              0.0001
  Iterations                 5,000
  Optimizer                  Full-batch gradient descent
  Regularization strengths   0, 0.0001, 0.001, 0.01, 0.1

Both feature representations use identical split indices and training hyperparameters. No feature standardization is applied in the supplied implementation.

## Experimental Results

The following validation accuracies are reported in the table in `Q8_Report.docx`:

         λ   Raw features   Engineered features   Gain (percentage points)
  -------- -------------- --------------------- --------------------------
         0         76.27%                87.87%                      11.60
    0.0001         76.27%            **88.03%**                      11.76
     0.001         76.27%                86.73%                      10.46
      0.01         76.27%                86.73%                      10.46
       0.1         76.27%            **88.03%**                      11.76

The best observed validation accuracy improves by 11.76 percentage points, corresponding to approximately 49.6% relative reduction in classification error. The engineered representation outperforms the raw representation at every tested regularization strength. The best settings are tied at λ = 0.0001 and λ = 0.1.

## Distribution Shift

  Statistic                           Value
  ------------------------------ ----------
  Training mean yield strength     220.1731
  Test mean yield strength         259.6389
  Absolute increase                 39.4658
  Relative increase                  17.92%

The higher mean yield strength indicates a shift in the distribution of a physically important input. Validation on a random subset of the training data does not directly measure generalization to this shifted test distribution. Including σ_Y² allows the classifier to express the correct quadratic dependence, but does not guarantee robustness to distribution shift. Hidden test accuracy is not reported.

## Final Submission

The final model uses the ten engineered features and λ = 0.0001, one of the two best validation settings. It is retrained on all labelled training samples, then predicts the test labels using a probability threshold of 0.5. The script writes `submission_q8.csv` with integer IDs and binary predictions. Successful generation is reported in the project report.

## Implementation Notes and Limitations

-   The squared stress features are unscaled and may have large magnitudes. A fixed learning rate can lead to saturation or unstable gradient descent; the reported accuracies do not establish convergence. Feature scaling fitted on training data and learning-rate tuning would be useful follow-up experiments.
-   The clipped probability loss and the analytical gradient of unclipped binary cross-entropy can disagree for saturated logits. A stable logit-space loss, such as mean(logaddexp(0, z) − yz), would preserve consistency with the implemented gradient.
-   `loss_history` is initialized but not populated by the training loop, so no convergence curves are claimed.
-   The raw model's constant accuracy does not establish that it predicts a majority class or that regularization has no effect on its weights; those claims would require additional diagnostics.
-   The supplied report provides validation results and public-test status, but the original CSV datasets and public-test scripts are not included here. Results have not been independently reproduced.

## Repository Structure

``` text
physics-informed-yield-prediction/
├── README.md
├── Problem8_implementation.py
└── Q8_Report.docx
```

## Running the Project

Requirements: Python 3 and NumPy. Place the original `q8_yield_train.csv` and `q8_yield_test.csv` files in the working directory, then run:

``` bash
pip install numpy
python Problem8_implementation.py
```

The script prints the raw-versus-engineered validation accuracies, compares the mean yield strengths and generates `submission_q8.csv`. The original assignment expects the implementation filename `q8_logreg_starter.py` for grading; the portfolio retains the supplied filename.

## Key Takeaways

-   Domain-informed feature engineering can substantially improve a linear classifier.
-   The quadratic structure of the von Mises criterion can be represented exactly in the engineered feature space.
-   Learned coefficients accommodate deviations from the ideal physical rule, including noisy labels.
-   Validation performance and robustness to a shifted test distribution are distinct questions.

## References

-   APL745/AML7800 Homework 1, Question 8 --- Yield Onset under Multiaxial Stress: Feature Engineering for Logistic Regression.
-   `Q8_Report.docx` --- implementation and reported experimental results.

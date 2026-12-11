# First-Ply Failure Mode Classification of Composite Laminates

## Project Overview

This project was completed as **Practical 1 for APL 745: Deep Learning
for Mechanics**. The objective was to build a multi-layer perceptron
(MLP) from scratch in NumPy and use it to predict the first failure
mechanism of a composite laminate subjected to in-plane loading.

Each specimen is an eight-ply symmetric laminate. The model classifies
the specimen into one of five possible failure modes:

-   `fibre_tension`
-   `fibre_compression`
-   `matrix_cracking`
-   `delamination`
-   `buckling`

The task is a five-class classification problem. The model predicts
class probabilities using a Softmax output layer and is trained by
minimizing categorical cross-entropy.

## Dataset

The Kaggle competition dataset contains:

-   **20,000 labelled training specimens**
-   **8,000 unlabelled test specimens**
-   **26 original input features**

The released features describe laminate stacking geometry, plate
dimensions, ply elastic constants, applied in-plane loads, and
manufacturing or process measurements.

The five failure labels are determined by the first failure mechanism
reached as the applied load is increased. The strength allowables needed
to calculate these failure thresholds directly were not available in the
released dataset, so the task was approached as a supervised
classification problem.

## Methodology

The model was developed incrementally, with validation performance used
to guide the main design choices.

### 1. NumPy MLP and manual backpropagation

The neural network was implemented using NumPy rather than a pre-built
neural-network framework. The implementation includes:

-   Dense layers implementing the affine transformation Z = XW + b.
-   LeakyReLU activation functions in the hidden layers.
-   A Softmax output layer.
-   Cross-entropy loss.
-   A manually derived backward pass for every layer.

Automatic differentiation was not used. The gradients for the dense,
activation, and Softmax-cross-entropy layers were derived and
implemented explicitly.

### 2. Gradient verification

The analytical gradients were checked against central finite-difference
approximations using the `check_gradient` utility supplied with the
practical.

For the final four-hidden-layer architecture, the maximum relative
errors recorded in the report were:

  Parameter     Maximum relative error
  ----------- ------------------------
  W1                      1.158 × 10⁻⁵
  b1                      1.084 × 10⁻⁴
  W2                      2.582 × 10⁻⁴
  b2                      3.228 × 10⁻⁷
  W3                      2.504 × 10⁻⁶
  b3                      3.258 × 10⁻⁸
  W4                      1.922 × 10⁻⁵
  b4                      6.099 × 10⁻⁸
  W5                      3.077 × 10⁻⁵
  b5                      2.119 × 10⁻⁸

The overall maximum relative error was **2.582 × 10⁻⁴**.

### 3. Feature selection and physics-informed feature engineering

Initial experiments used all 26 released features. Nine process and
manufacturing measurements were subsequently removed, leaving 17
selected inputs.

The feature-engineering stage incorporated quantities motivated by
laminate mechanics and the geometry/loading configuration:

-   Plate aspect ratio.
-   Total laminate thickness.
-   Normal and shear stresses obtained by dividing the corresponding
    in-plane loads by total thickness.
-   Maximum and minimum principal in-plane loads.
-   Trigonometric representations of ply orientation using cos(2θ) and
    sin(2θ).

The four raw ply-angle columns were replaced by their trigonometric
representations. The final engineered input contained **28 features**.

All features were standardized using statistics calculated from the
training data.

### 4. Invariance-based data augmentation

The project used two transformations intended to preserve the
failure-mode label:

-   **Mirroring:** reverse the sign of the in-plane shear load and the
    four ply angles.
-   **90-degree rotation:** exchange the two normal loads, exchange
    plate length and width, reverse the shear load, and shift the ply
    angles by −90 degrees.

The original specimen and its transformed versions were combined to
create a fourfold augmented training set. For the final model, this
produced **80,000 training examples** from the 20,000 labelled
specimens.

Augmentation was applied to the training data, while validation
specimens were kept separate.

### 5. Final neural-network architecture

The final model is a four-hidden-layer MLP with a funnel-shaped
architecture:

  Layer              Number of units
  ---------------- -----------------
  Input                           28
  Hidden layer 1                 256
  Hidden layer 2                 128
  Hidden layer 3                  64
  Hidden layer 4                  32
  Output                           5

LeakyReLU is used in the hidden layers, followed by a five-class Softmax
output.

The network contains **50,821 trainable parameters**.

### 6. Optimization and regularization

A custom Adam optimizer was implemented from scratch. It maintains
first- and second-moment estimates for the gradients and applies bias
correction before updating the parameters.

The final training configuration used:

-   Initial learning rate: 0.001.
-   Learning-rate reduction to 0.0001 after epoch 60.
-   L2 regularization coefficient: 0.0025.
-   Adam parameters: β1 = 0.9, β2 = 0.999, and ε = 10⁻⁸.
-   Mini-batch training.

The L2 penalty was incorporated by adding the regularization gradient to
the weight gradients before the optimizer update.

## Validation Strategy and Results

A material-based validation split was used to reduce leakage between
specimens belonging to the same material system. A material identifier
was constructed from the combination of E1, E2, G12, and nu12.
Approximately 20% of the distinct material groups were held out for
validation.

The notebook records a peak validation accuracy of **84.05%** for the
four-hidden-layer model in this grouped validation experiment. The
accompanying report summarizes the internal validation performance as
approximately **84.5%**.

The report records a **public Kaggle leaderboard accuracy of 83.5%**.
The private leaderboard, rather than the public score, determined the
competition result.

For the final Kaggle submission, the selected architecture was retrained
using the full labelled training dataset and its fourfold augmented
version. The notebook's final full-data training log reaches 89.36%
accuracy; this is training-set accuracy, not an independent validation
estimate.

## Repository Structure

``` text
first-ply-failure-classification/
│
├── README.md
├── Code.ipynb
└── Report.pdf
```

The notebook contains the model implementation, feature processing,
training experiments, gradient checks, and final submission-generation
workflow. The report documents the modelling decisions, validation
strategy, gradient verification, optimizer, and backpropagation
derivation.

## Running the Project

### Requirements

-   Python 3
-   NumPy
-   pandas
-   Matplotlib
-   Jupyter Notebook

### Dataset files

Obtain `train.csv` and `test.csv` from the APL 745 Practical 1 Kaggle
competition and place them in the working directory used by the
notebook.

### Execution

1.  Open `Code.ipynb` in Jupyter Notebook.
2.  Ensure `train.csv` and `test.csv` are available in the notebook's
    working directory.
3.  Run the notebook cells in order.
4.  The final inference cell generates `submission_master_final.csv`,
    containing the test IDs and predicted failure-mode labels.

The notebook uses seeded initializations and a seeded material-group
validation split. For exact reproducibility, use the same data files and
execute the cells in their original order.

## Constraints and Implementation Notes

The practical explicitly prohibited automatic differentiation and
pre-built neural-network libraries. The network, loss gradients,
backward pass, and Adam optimizer were therefore implemented manually
using NumPy.

The project was developed under the APL 745 Practical 1 requirements.
The Kaggle display name used for the competition was **2023AM11165**.

## References

-   APL 745: Deep Learning for Mechanics, Practical 1 ---
    *Backpropagation and Computation Graphs in Deep Learning*.
-   Project report: *APL745 Practical 1 Report*.
-   Kaggle competition: `apl745-p1-laminate`.

# Weld Radiograph Defect Classification --- NumPy CNN from Scratch

## Problem Statement

APL 745: Deep Learning for Mechanics, Practical 3 (IIT Delhi) requires a convolutional neural network that maps a 48 × 48 grayscale weld radiograph to a probability distribution over five defect classes. The objective is to recover the original full-resolution inspection label from the low-resolution digitisation alone.

For an image x, the network produces five logits z = fθ(x). The predicted probability of class k is:

**pₖ = exp(zₖ) / Σⱼ exp(zⱼ)**

For N labelled images, minimize the mean categorical cross-entropy:

**L = −(1/N) Σᵢ Σₖ yᵢₖ log(pᵢₖ)**

Here yᵢₖ is the one-hot target. The predicted class is the index of the largest probability. Evaluation uses classification accuracy.

The practical requires at least one convolution layer and dropout, hand-derived backward passes for every layer, finite-difference gradient verification, seeded NumPy preprocessing and augmentation, training curves, validation results, parameter counts and a study of architectural and regularization choices. Automatic differentiation, pre-built neural-network models and external image-processing libraries are prohibited. The submission must contain `id,defect_class` for all 6,000 test films. Public and private leaderboard partitions contain 30% and 70% of test rows respectively; grading is based on private accuracy relative to the best student entry.

## Project Overview

A custom CNN was developed incrementally to distinguish manufacturing defects from harmless film grain, scratches and dust. The central challenge is distribution shift: training radiographs originate from three fabrication shops, while test films originate from a newer production line. The project combines domain-specific preprocessing, manually differentiated convolutional layers, grouped validation and multi-seed ensembling.

**Final results:** 73.6% leave-one-shop-out validation accuracy, 76.415% public Kaggle accuracy and 81,413 trainable parameters per model.

## Dataset and Physical Background

The competition provides 3,500 labelled training images and 6,000 unlabelled test images. Each image is a 48 × 48 grayscale film. Labels were assigned from original full-resolution radiographs, so some defects are difficult or impossible to distinguish after digitisation.

  Class              Physical appearance                        Training count
  ------------------ ---------------------------------------- ----------------
  `no_defect`        Sound weld, possibly with benign marks                724
  `porosity`         Rounded dark spots within the bead                    773
  `crack`            Thin irregular dark fracture line                     738
  `inclusion`        Compact bright foreign-particle spot                  647
  `lack_of_fusion`   Elongated dark band along bead edge                   618

Exploratory analysis found that brightness, contrast and grain varied across the training shops and correlated with class frequencies. The estimated bead centre also varied from approximately column 12 to 34. These observations motivated the validation and preprocessing strategies.

## Validation Strategy: Leave-One-Shop-Out (LOSO)

A random split can reward a classifier for learning shop-specific appearance rather than defect morphology. The shallow baseline achieved 43.1% on a random split but only 28.9% under LOSO.

Because true shop identifiers are not released, the notebook estimates groups using NumPy k-means with k = 3. Each image is represented by its mean intensity, standard deviation and standard deviation of horizontal pixel differences. These three statistics are standardized across the training images. Ten seeded initializations are compared using within-cluster squared distance.

For each estimated shop, train on the other two and evaluate on the held-out group. Report the unweighted mean of the three accuracies. This is a proxy for generalization to a new acquisition environment, not a verified reconstruction of the actual shops.

## Physics-Informed Image Preprocessing

1.  Convert uint8 pixels to float32 in \[0, 1\].
2.  Standardize each image independently: Z = (X − mean(X)) / (std(X) + 10⁻⁶).
3.  Average across rows to obtain a column-wise intensity profile; smooth using a nine-pixel box filter and search for the maximum excluding the outer six columns on either side.
4.  Shift horizontally to align the estimated bead centre at column 24, padding with edge pixels rather than wrapping.
5.  Add a channel dimension, yielding tensors of shape (N, 1, 48, 48).

Standardization suppresses global exposure differences. Alignment makes defect position relative to the weld bead more consistent and helps distinguish defects from unrelated marks outside the bead.

## CNN Architecture

Every convolution uses a 3 × 3 kernel, stride 1 and padding 1, followed by channel-wise BatchNorm and LeakyReLU with negative slope 0.01.

  ------------------------------------------------------------------------------------------------------------------
  Stage                   Layers                                                          Output shape (per image)
  ----------------------- --------------------------------------------------------------- --------------------------
  Input                   Standardized, aligned radiograph                                1 × 48 × 48

  Block 1                 Conv 1→16, BN, LeakyReLU, MaxPool                               16 × 24 × 24

  Block 2                 Conv 16→32, Conv 32→32 (each with BN and activation), MaxPool   32 × 12 × 12

  Block 3                 Conv 32→64, Conv 64→64 (each with BN and activation), MaxPool   64 × 6 × 6

  Head                    Flatten, Dropout 0.2, Dense 2304→5                              5
  ------------------------------------------------------------------------------------------------------------------

Max pooling uses 2 × 2 windows with stride 2. He initialization uses weight variance 2/fan-in; biases and BatchNorm shifts start at zero, and BatchNorm scales start at one.

Parameter breakdown: convolution layers 69,472; BatchNorm 416; dense layer 11,525; total **81,413**.

## Manual Forward and Backward Passes

All gradients are implemented explicitly in NumPy. Let G denote the upstream gradient of the loss with respect to a layer's output.

### Convolution

For padded input xp and kernel W, the forward cross-correlation is:

`y[n,f,i,j] = b[f] + sum(c,u,v) W[f,c,u,v] × xp[n,c,i+u,j+v]`

The kernel gradient sums G times the corresponding input over batch and spatial positions; the bias gradient sums G over those positions. The input gradient accumulates G times the kernel entries at every receptive field containing the input pixel, then removes padding.

The optimized implementation uses sliding-window extraction (im2col). With windows arranged as rows of C and kernels arranged as columns of K:

-   Forward: Y = CK + b
-   Kernel gradient: dK = CᵀG
-   Bias gradient: db = column sums of G
-   Window gradient: dC = GKᵀ

Overlapping window gradients are accumulated back into the input tensor. This replaces the expensive nested-loop forward pass with matrix multiplication.

### Max pooling

The forward pass takes the maximum of each 2 × 2 window. The backward pass routes G to the maximum position, splitting it equally among tied maxima. Other positions receive zero gradient.

### Inverted dropout

For dropout rate r and keep probability q = 1 − r, draw a Bernoulli(q) mask m during training.

-   Training: y = x × m / q; dx = G × m / q.
-   Inference: y = x, without random masking or extra scaling.

The scaling preserves the expected activation during training. The same mask is reused in the backward pass.

### Batch normalization

For each channel, compute mean μ and variance v over the batch and spatial dimensions. Let s = sqrt(v + ε), xhat = (x − μ)/s, and y = γ × xhat + β.

-   dγ = sum(G × xhat)
-   dβ = sum(G)
-   H = G × γ
-   dx = \[M × H − sum(H) − xhat × sum(H × xhat)\] / (M × s)

M is the number of values per channel. Running statistics are used during inference.

### Remaining layers

LeakyReLU passes G unchanged for positive inputs and scales it by 0.01 otherwise. Flatten reshapes the gradient to the original tensor dimensions. For dense output Y = XW + b, dW = XᵀG, db = column sums of G, and dX = GWᵀ. Softmax combined with mean cross-entropy gives dZ = (P − Y_true)/N.

## Training and Regularization

  Setting                 Final configuration
  ----------------------- ------------------------------------------
  Optimizer               Custom Adam with decoupled weight decay
  Initial learning rate   0.003
  Schedule                Cosine decay per mini-batch
  Adam β₁, β₂, ε          0.9, 0.999, 10⁻⁸
  Weight decay            0.01, convolution and dense weights only
  Dropout                 0.2 before dense head
  Batch size              64
  Epochs                  25
  Precision               float32
  Loss                    Cross-entropy, no label smoothing

The learning rate at step t is ηₜ = 0.003 × 0.5 × \[1 + cos(πt/T)\], where T is the total number of updates. Adam uses bias-corrected first and second gradient moments. The code applies weight decay after the adaptive update, so it differs slightly from the conventional simultaneous AdamW update.

Training-only augmentation uses independently sampled horizontal and vertical flips (probability 0.5 each), circular shifts of up to two pixels per axis, contrast factors between 0.9 and 1.1 and brightness offsets between −0.1 and 0.1. All transformations are seeded and implemented in NumPy.

## Gradient Verification

Central finite differences with step 10⁻⁵ in float64 are used to compare analytical and numerical derivatives. The dropout random generator is reset before each evaluation to keep its mask fixed.

Relative error = \|numerical − analytical\| / max(\|numerical\| + \|analytical\|, 10⁻¹²).

  Check                                Reported error
  ------------------------------------ ----------------------------------------------
  Dense parameters                     Approximately 10⁻⁸ to 10⁻⁵
  BatchNorm parameters                 Approximately 10⁻⁶
  Convolution kernels, plain network   Approximately 7 × 10⁻⁷
  Input gradients                      Typically 10⁻⁶ to 10⁻⁵; one probe 3.5 × 10⁻⁴
  Fast vs. loop convolution            Approximately 10⁻¹³
  Fast vs. loop max pooling            Exact agreement
  DeepCNN parameter check              **8.68026 × 10⁻⁶**

The saved notebook output confirms the DeepCNN check. It uses a smaller instance of the architecture, randomly probes parameter entries, and excludes convolution biases preceding BatchNorm because their training-mode gradients are theoretically zero. Other checks are reported in the accompanying report, not all reproduced by the final notebook. Nonsmooth activation and pooling boundaries can affect finite differences.

## Experimental Progression

The report documents the following cumulative design experiments. These are not independent ablations.

  --------------------------------------------------------------------------------------------------------
  Step      Configuration change                             Shop 0       Shop 1       Shop 2    Mean LOSO
  --------- ------------------------------------------ ------------ ------------ ------------ ------------
  A         Shallow CNN, raw pixels                           0.173        0.323        0.372        0.289

  B         Per-image standardization                         0.299        0.344        0.345        0.329

  C         Three convolution blocks                          0.406        0.448        0.512        0.455

  E         BatchNorm, higher LR, longer training             0.463        0.603        0.621        0.562

  F         Bead alignment                                    0.534        0.677        0.667        0.626

  G         Augmentation and stronger regularization          0.528        0.692        0.712        0.644

  H         Second convolution in block 2                     0.584        0.708        0.751        0.681

  I         Second convolution in block 3                     0.677        0.741        0.782        0.733

  K         Lighter regularization, earlier run               0.708        0.754        0.818        0.760
  --------------------------------------------------------------------------------------------------------

Depth and the combined BatchNorm/training changes produced the largest gains. Bead alignment improved all three held-out groups in its reported experiment. Early augmentation alone reduced performance; its usefulness depended on model capacity and training configuration.

## Final Results

  Held-out group     Validation accuracy   Training accuracy
  ---------------- --------------------- -------------------
  Shop 0                           66.0%               80.5%
  Shop 1                           74.4%               81.4%
  Shop 2                           80.2%               80.4%
  Mean                         **73.6%**               80.8%

The final saved run improves LOSO accuracy by 44.7 percentage points over the shallow baseline. The earlier 76.0% run is reported separately; it is not the final validation estimate. The heavier and lighter regularization configurations have similar final reported performance (73.3% and 73.6%), so the evidence does not establish a reliable advantage for either.

## Final Submission and Leaderboard

Five models are trained on all 3,500 labelled images with seeds 1000--1004. Their class probabilities are summed and the largest sum determines the prediction (equivalent to taking the argmax of their mean). Dropout and augmentation are disabled during inference; BatchNorm uses running statistics.

The saved notebook reports final training accuracies of 83.2%, 83.9%, 83.9%, 83.7% and 83.1%, and confirms generation of `submission.csv` with 6,000 rows.

  Metric                                      Accuracy
  -------------------------------------- -------------
  Final single-model LOSO estimate               73.6%
  Public Kaggle leaderboard (reported)     **76.415%**

The public score is 2.815 percentage points above the validation estimate. More training data, ensembling and differences between the held-out clusters and test line are plausible explanations, not experimentally isolated causes. The private leaderboard score is not supplied.

## Repository Structure

``` text
weld-radiograph-defect-classification/
├── README.md
├── Code_final.ipynb
└── APL 745 Practical 3 Report Final.pdf
```

## Running the Project

Requirements: Python 3, NumPy and Jupyter Notebook. The original NumPy version is not recorded in the supplied materials; exact version-level reproducibility is therefore not claimed.

Obtain the competition data from [APL745 Practical 3](https://www.kaggle.com/competitions/apl745-practical-3-cn-ns-and-dropout). Place `train.npz`, `test_images_a.npz` and `test_images_b.npz` in the notebook working directory. The starter loader and submission writer are embedded in the notebook.

Run the notebook cells in order. The final cell calls `check_deepcnn()`, `loso(X_train, y_train)` and `final_submission(...)`. It produces `submission.csv` with columns `id,defect_class`. Training five NumPy CNNs and three validation models can be computationally expensive.

## Limitations and Reproducibility

-   Shop identities are estimated from image statistics rather than provided as ground truth.
-   The experiments are cumulative, with several changes made together. Independent one-at-a-time ablations requested by the practical remain incomplete.
-   Validation is based on individual runs, and the ensemble's incremental benefit was not measured separately.
-   Training histories are collected by the code, but a complete final training-curve plot and submission-by-submission budget log are not documented in the supplied report.
-   The final notebook does not reproduce every intermediate architecture experiment described in the report. Spatial dropout was explored but is not part of the final implementation.
-   The supplied competition data were not available for a fresh training run; results are from saved notebook outputs and the report.
-   The model is an academic experiment, not a validated industrial inspection system.

## Key Takeaways

Domain-aware preprocessing and validation are as important as model capacity when acquisition conditions change. Efficient vectorized convolution makes deeper NumPy-only networks practical, while finite-difference checks provide evidence that manually implemented gradients are correct. The improvement from 28.9% to 73.6% LOSO accuracy demonstrates the value of iterative model development under a distribution-aware validation protocol.

## References

-   APL 745 Practical 3: Convolutional Neural Networks and Dropout (`P3.pdf`).
-   APL 745 Practical 3 Report Final, especially architecture (p. 3), gradient checks (p. 6), experimental progression (p. 7) and final results (p. 8).
-   Kaggle competition: `apl745-practical-3-cn-ns-and-dropout`.

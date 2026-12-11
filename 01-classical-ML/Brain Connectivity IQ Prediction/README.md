# Predicting Fluid Intelligence from Brain Connectivity

**Functional Connectivity \| Tangent Space Embedding \| Feature
Selection \| Ridge Regression \| Cross-Validation \| Neuroimaging**

A machine learning framework for predicting Fluid Intelligence (FIQ)
from resting-state functional connectivity (RSFC) data, with particular
emphasis on extracting reliable biological signals from noisy,
multi-site neuroimaging datasets.

**Course:** COL786 -- Advanced Functional Brain Imaging, IIT Delhi

------------------------------------------------------------------------

## 1. Project Overview

Fluid Intelligence (FIQ) refers to the ability to reason, solve novel
problems and identify patterns independently of previously acquired
knowledge. Understanding its relationship with functional brain
connectivity is an important problem in computational neuroscience.

Resting-state functional MRI (fMRI) provides a way to study interactions
between different brain regions through correlations in their Blood
Oxygen Level Dependent (BOLD) signals.

However, predicting intelligence from functional connectivity presents
several challenges:

-   **High dimensionality:** Brain connectivity matrices contain
    thousands of potential connections, while the number of subjects is
    relatively small.
-   **Scanner-site variability:** Data acquired at different imaging
    centers exhibit systematic differences due to scanner hardware,
    acquisition protocols and preprocessing.
-   **Confounding effects:** Variables such as age, sex, head motion and
    scanner site can introduce misleading associations with
    intelligence.
-   **Weak biological signals:** Genuine relationships between
    functional connectivity and cognitive ability can be difficult to
    distinguish from acquisition-related noise.

This project develops a machine learning pipeline to predict FIQ from
resting-state functional connectivity while addressing these challenges
through appropriate feature representations, dimensionality reduction
and strict site harmonization.

## 2. Dataset

The project uses data from the **ABIDE-I (Autism Brain Imaging Data
Exchange I)** dataset, focusing on the typically developing control
cohort.

  Characteristic         Description
  ---------------------- ----------------------------------
  Dataset                ABIDE-I
  Population             Typically developing controls
  Number of subjects     432
  Acquisition centers    18
  Input modality         Resting-state fMRI
  Prediction target      Fluid Intelligence (FIQ)
  Input representation   Functional connectivity matrices

The multi-site nature of ABIDE-I makes it particularly useful for
investigating the effects of scanner variability on machine learning
models trained using neuroimaging data.

## 3. Methodology

### 3.1 Baseline Regression Models

The initial experiments benchmarked several standard regression
algorithms using functional connectivity features derived from
correlation matrices, without explicit site harmonization.

The following models were evaluated:

-   Linear Support Vector Regression (SVR)
-   Ridge Regression
-   Random Forest Regression
-   Elastic Net Regression

Connectome Predictive Modeling (CPM), a commonly used approach in
connectome-based neuroscience, was also included as a reference
benchmark.

The initial results highlighted the difficulty of predicting FIQ
directly from high-dimensional connectivity features, motivating the
exploration of improved feature representations.

### 3.2 Hyperparameter Optimization

Random Forest was further optimized using nested cross-validation.

The tuned model improved the Pearson correlation from 0.086 to 0.105,
but its performance remained limited.

This motivated a shift towards a more structured representation of
functional connectivity using tangent-space embedding.

### 3.3 Tangent Space Embedding

Functional connectivity matrices are symmetric positive-definite (SPD)
matrices. Treating their entries as ordinary Euclidean feature vectors
ignores the underlying geometry of the SPD manifold.

To address this, tangent-space embedding was employed to transform
functional connectivity matrices into Euclidean feature representations.

The procedure involves:

1.  Estimating a reference covariance/connectivity matrix from the
    training data.
2.  Representing individual connectivity matrices relative to this
    reference.
3.  Mapping the resulting matrices into tangent space using a matrix
    logarithm.
4.  Vectorizing the upper triangular components to obtain feature
    vectors.

For a connectivity matrix Cᵢ and a reference matrix C_ref, the tangent-space representation is:

Tᵢ = log(C_ref⁻¹/² × Cᵢ × C_ref⁻¹/²)

The upper-triangular entries of this transformed matrix are then extracted and converted into a feature vector for machine learning.

For 201 brain regions:
- Including diagonal entries: 201 × 202 / 2 = 20,301 features.
- Excluding diagonal entries: 201 × 200 / 2 = 20,100 features.

The project uses the off-diagonal connectivity representation.

This transformation enables conventional regression models to operate on
connectivity data while accounting for its non-Euclidean matrix
structure.

### 3.4 FDR-Based Feature Selection

The tangent-space representation is high-dimensional relative to the
number of available subjects. Using all connectivity features directly
can lead to overfitting.

To address this, False Discovery Rate (FDR) based feature selection was
incorporated.

The procedure involves:

-   Evaluating the association between individual connectivity features
    and FIQ.
-   Correcting for multiple hypothesis testing using FDR.
-   Retaining a restricted set of predictive connectivity features.
-   Performing feature selection within the training folds to avoid
    information leakage.

Hyperparameter experiments identified a configuration retaining the top
500 selected features.

This substantially reduces the dimensionality of the learning problem
while preserving potentially informative brain connectivity patterns.

### 3.5 Ridge Regression

Ridge Regression was selected as the primary predictive model after
experimenting with several alternatives.

Its objective function is:

L(w) = ||y − Xw||₂² + λ||w||₂²

Where:
- X is the feature matrix.
- y contains the FIQ scores.
- w represents the regression coefficients.
- λ controls the strength of regularization.
The optimal configuration used:
- Tangent-space connectivity features.
- FDR-based selection of the top 500 features.
- Ridge regularization with α = 1000.

The strong regularization helps control overfitting in the
high-dimensional, relatively small-sample setting.

The resulting model achieved an average Pearson correlation of
approximately **0.298** before site correction.

### 3.6 Leave-One-Site-Out (LOSO) Validation

An important objective was to evaluate whether the learned connectivity
representations could generalize beyond the scanner sites used during
training.

For this purpose, Leave-One-Site-Out validation was performed.

In each iteration:

1.  All subjects from one acquisition center were held out.
2.  The model was trained using subjects from the remaining centers.
3.  Predictions were generated for the completely unseen acquisition
    center.
4.  Performance was evaluated using Pearson correlation and Mean
    Absolute Error.

This provides a more challenging assessment of generalization than
randomly splitting subjects into training and testing sets.

**Reported results:**

  Metric                                LOSO Performance
  ----------------------------------- ------------------
  Global pooled Pearson correlation                0.297
  Global MAE                                        9.38

The model demonstrated predictive signal across multiple held-out
acquisition centers, although performance varied between sites.

### 3.7 Site Harmonization and Confound Regression

A critical methodological issue emerged during the analysis.

The relatively high pre-harmonization correlation of 0.298 could partly
reflect scanner-site signatures rather than genuine biological
relationships between connectivity and intelligence.

Because different acquisition centers can have systematic differences in
their imaging data, a model may inadvertently learn site-specific
patterns that correlate with the target variable.

To investigate this, a stricter site-harmonization procedure was
implemented.

Confound regression was used to account for:

-   Age
-   Sex
-   Head motion
-   Scanner Site ID

Importantly, confound estimation and regression were performed within
the cross-validation folds to prevent information leakage from
validation or test subjects.

The resulting site-harmonized model achieved:

  Metric                       Performance
  -------------------------- -------------
  Mean Pearson correlation           0.211
  Mean MAE                            9.58

Although the correlation decreased compared with the uncorrected model,
the result provides a more defensible estimate of the biological
predictive signal after accounting for scanner-related confounding.

## 4. Results and Key Findings

### 4.1 Baseline Model Comparison

The initial regression models produced the following results on raw
correlation-based connectivity features without site harmonization.

  Model                                MAE   Pearson r
  -------------------------------- ------- -----------
  Linear SVR                         11.27       0.037
  Ridge Regression                   11.71       0.040
  Random Forest                       9.80       0.086
  Elastic Net                        10.32       0.077
  Connectome Predictive Modeling     10.42       0.092

Random Forest provided the strongest baseline Pearson correlation among
the evaluated standard regressors.

### 4.2 Effect of Tangent Space Representation

The introduction of tangent-space embedding substantially improved
predictive performance.

The best pre-harmonization Ridge Regression configuration achieved:

-   Pearson correlation: **0.298**
-   MAE: **9.28**
-   Selected features: 500
-   Ridge regularization parameter: 1000

This demonstrated the value of incorporating the geometry of functional
connectivity matrices into the learning pipeline.

### 4.3 Effect of Site Harmonization

An important finding was that the apparent predictive performance was
influenced by scanner-site variability.

  Configuration                                       Pearson r    MAE
  ------------------------------------------------- ----------- ------
  Tangent Space + FDR + Ridge (pre-harmonization)         0.298   9.28
  Site-harmonized model                                   0.211   9.58

The reduction in correlation highlights the importance of controlling
for acquisition-related confounding when interpreting machine learning
results in multi-site neuroimaging studies.

### 4.4 Predictive Brain Regions

Feature-importance analysis was also performed to investigate the
anatomical distribution of predictive connectivity features.

The analysis identified prominent contributions from regions associated
with the Frontoparietal Network.

Regions highlighted in the analysis included:

-   Region 142
-   Region 112
-   Region 188

These findings were considered in the context of the Parieto-Frontal
Integration Theory (P-FIT) of intelligence, which emphasizes
interactions between distributed frontal and parietal brain regions.

This provides a neuroscientific interpretation of the predictive
features rather than treating the model as an entirely black-box
regression system.

## 5. Technology Stack

  Category                  Tools
  ------------------------- ---------------------
  Programming Language      Python
  Numerical Computing       NumPy, SciPy
  Data Processing           Pandas
  Machine Learning          Scikit-learn
  Neuroimaging              Nilearn, NiBabel
  Statistical Analysis      SciPy, Statsmodels
  Visualization             Matplotlib, Seaborn
  Development Environment   Jupyter Notebook

## 6. Repository Structure

``` text
brain-connectivity-fiq-prediction/
│
├── README.md
├── COL786_Project_Code.ipynb
└── IQ Prediction Final PPT.pdf
```

## 7. Key Contributions

The main contributions of this project can be summarized as follows:

1.  **Geometry-aware feature representation:** Applied tangent-space
    embedding to represent functional connectivity matrices in a
    Euclidean feature space suitable for conventional regression
    algorithms.

2.  **High-dimensional feature selection:** Incorporated FDR-based
    feature selection to identify informative connectivity features
    while controlling for multiple comparisons.

3.  **Regularized regression:** Demonstrated the effectiveness of
    strongly regularized Ridge Regression in predicting FIQ from
    high-dimensional connectivity representations.

4.  **Cross-site generalization:** Evaluated model performance using
    Leave-One-Site-Out validation to assess generalization to previously
    unseen MRI acquisition centers.

5.  **Confound-aware evaluation:** Investigated scanner-site bias and
    implemented fold-wise confound regression to obtain a more reliable
    estimate of biological predictive performance.

6.  **Neuroscientific interpretation:** Examined predictive connectivity
    features and their association with the Frontoparietal Network and
    established theories of intelligence.

## 8. Future Work

Several directions could further improve the framework:

-   Explore more sophisticated harmonization methods for multi-site
    neuroimaging data.
-   Investigate nonlinear models capable of capturing complex
    interactions between functional connectivity features.
-   Extend the analysis to additional neuroimaging datasets to evaluate
    external generalization.
-   Investigate network-level connectivity patterns using graph-based
    machine learning approaches.
-   Examine the stability of selected predictive brain connections
    across different validation splits.

## 9. References

1.  Di Martino, A., et al. (2014). The Autism Brain Imaging Data
    Exchange: Towards a large-scale evaluation of the intrinsic brain
    architecture in autism. *Molecular Psychiatry*.
2.  Dadi, K., et al. (2020). Benchmarking functional connectome-based
    predictive models for resting-state fMRI. *NeuroImage*.
3.  Varoquaux, G., et al. Relevant work on functional connectivity,
    covariance estimation and predictive modelling in neuroimaging.
4.  Abraham, A., et al. (2014). Machine learning for neuroimaging with
    scikit-learn. *Frontiers in Neuroinformatics*.
5.  UCI / ABIDE-I: Autism Brain Imaging Data Exchange.

------------------------------------------------------------------------

*Developed as part of COL786 -- Advanced Functional Brain Imaging, IIT
Delhi.*

# Machine Learning Portfolio

A collection of machine learning, deep learning and physics-informed modelling projects, with an emphasis on mathematical foundations, implementations from scratch, experimental validation and engineering applications.

The projects span classical regression and classification, neural network optimization, scientific machine learning, computer vision and biomedical data analysis. Individual project folders contain detailed READMEs, source code or notebooks, and supporting reports where available.

## Project Index

### Classical Machine Learning

  -----------------------------------------------------------------------------------------------------------------------------------------------------
  Project                                                 Focus
  ------------------------------------------------------- ---------------------------------------------------------------------------------------------
  Airfoil Self-Noise Prediction                           Physics-informed feature engineering, tree-based regression, stacking and inverse design

  Predicting Fluid Intelligence from Brain Connectivity   Functional connectivity, tangent-space features, Ridge regression and site-aware validation

  Physics-Informed Yield Prediction                       NumPy logistic regression and von Mises-inspired quadratic features
  -----------------------------------------------------------------------------------------------------------------------------------------------------

### Neural Networks and Scientific Machine Learning

  -----------------------------------------------------------------------------------------------------------------------------------
  Project                                       Focus
  --------------------------------------------- -------------------------------------------------------------------------------------
  Basis Functions and Universal Approximation   Random features, activation expressivity, ridge regression and gradient descent

  Perceptron Learning and Convergence           Mistake bounds, multiclass classification and Boolean networks

  First-Ply Failure Mode Classification         NumPy MLP, manual backpropagation and mechanics-informed augmentation

  PINN Gradient-Budget Optimization             Viscous Burgers equation and hybrid Adam--L-BFGS optimization

  AdamW vs. Muon                                Update geometry, Newton--Schulz iteration and learning-rate transfer

  Deep Network Weight Initialization            Data-dependent and physics-informed initialization for natural frequency prediction
  -----------------------------------------------------------------------------------------------------------------------------------

### Computer Vision

  -------------------------------------------------------------------------------------------------------------------------
  Project                                 Focus
  --------------------------------------- ---------------------------------------------------------------------------------
  Weld Radiograph Defect Classification   NumPy CNN, manual gradients, image alignment, dropout and domain generalization

  -------------------------------------------------------------------------------------------------------------------------

## Selected Results

  ----------------------------------------------------------------------------------------------------------------------------------------
  Project                                     Reported result
  ------------------------------------------- --------------------------------------------------------------------------------------------
  Airfoil self-noise prediction               R² = 0.9717 for the stacking ensemble

  Brain connectivity and fluid intelligence   Pearson r = 0.297 in pooled leave-one-site-out evaluation before strict site harmonization

  First-ply failure classification            83.5% public Kaggle accuracy

  PINN optimization                           0.00914 public Kaggle RMSE

  Multiclass perceptron                       100% accuracy on a 32-sample validation split

  Natural frequency prediction                Approximately 10.5 Hz Kaggle RMSE

  Yield prediction                            Validation accuracy improved from 76.27% to 88.03% using engineered features

  Weld radiograph classification              73.6% held-out estimated-shop validation accuracy and 76.415% public Kaggle accuracy
  ----------------------------------------------------------------------------------------------------------------------------------------

These results are specific to the respective datasets, evaluation protocols and experimental settings. They are not directly comparable across projects. Refer to the individual project READMEs for methodology, limitations and reproducibility details.

## Technical Skills

-   **Programming:** Python, NumPy, pandas, Jupyter Notebook
-   **Classical machine learning:** Logistic regression, Ridge regression, random forests, gradient boosting, ensemble learning and feature engineering
-   **Deep learning:** Multilayer perceptrons, convolutional neural networks, manual backpropagation, normalization and dropout
-   **Optimization:** Gradient descent, Adam, AdamW, Muon, L-BFGS and weight initialization
-   **Scientific machine learning:** Physics-informed neural networks, mechanics-informed features and engineering prediction problems
-   **Evaluation:** Gradient checking, cross-validation, grouped validation, distribution-shift analysis and comparative experiments

## Repository Organization

Projects are grouped by their primary machine learning domain. Browse the folders above to access individual implementations and reports. The portfolio will expand as additional projects are completed.

Each project README describes the problem formulation, methodology, results and execution instructions, where applicable. Mathematical expressions are written in readable plain text and Unicode notation.

## Getting Started

Clone this repository using the HTTPS URL available under the GitHub Code menu. Navigate to the project of interest and follow its individual README.

Dependencies and dataset requirements vary across projects. Some projects require datasets distributed through course materials or Kaggle competitions; these may not be included in the repository.

## Academic Context

Several projects were developed as part of coursework in applied mechanics, deep learning for mechanics and functional brain imaging at IIT Delhi. The portfolio emphasizes the underlying methods, implementation choices and experimental findings.

## Ongoing Development

This is an evolving portfolio. Additional projects and improvements will be added over time.

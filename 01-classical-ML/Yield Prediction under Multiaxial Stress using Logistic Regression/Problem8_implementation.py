"""
Q8 starter: Logistic Regression with Feature Engineering

Submit this file as q8_logreg_starter.py.

You may use NumPy only for the model implementation. Do not use
sklearn or automatic differentiation.

Required public interface:
    featurize(X_raw)
    LogisticRegression(...).fit(X, y)
    LogisticRegression(...).predict_proba(X)
    LogisticRegression(...).predict(X)
    LogisticRegression(...)._loss_and_grad(X, y, w, b)

_loss_and_grad evaluates the regularised loss and its gradients at an
arbitrary (w, b), independent of self.w / self.b. fit() should call this
in its gradient-descent loop; the public tests also call it directly with
finite differences to check your gradients, the same way Q2 does.
"""

import numpy as np


def sigmoid(z):
    """Numerically stable logistic sigmoid."""
    # TODO: implement
    z = np.asarray(z)
    out = np.empty_like(z, dtype=float)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))

    negative = ~positive
    exp_z = np.exp(z[negative])
    out[negative] = exp_z / (1.0 + exp_z)

    return out


def featurize(X_raw):
    """
    Convert the raw columns

        [sigma_xx, sigma_yy, sigma_zz,
         tau_xy, tau_yz, tau_zx, sigma_Y]

    into the 10 engineered features

        [sigma_xx^2, sigma_yy^2, sigma_zz^2,
         tau_xy^2, tau_yz^2, tau_zx^2,
         sigma_xx*sigma_yy, sigma_yy*sigma_zz,
         sigma_zz*sigma_xx, sigma_Y^2]

    X_raw may be an (N, 7) NumPy array or an equivalent array-like object.
    Return an (N, 10) NumPy array.

    Do not use temperature_c, strain_rate, or batch_id here.
    """
    # TODO: implement
    X_raw = np.asarray(X_raw, dtype=float)
    sigma_xx = X_raw[:, 0]
    sigma_yy = X_raw[:, 1]
    sigma_zz = X_raw[:, 2]
    tau_xy = X_raw[:, 3]
    tau_yz = X_raw[:, 4]
    tau_zx = X_raw[:, 5]
    sigma_Y = X_raw[:, 6]
    X = np.column_stack([
        sigma_xx ** 2,
        sigma_yy ** 2,
        sigma_zz ** 2,
        tau_xy ** 2,
        tau_yz ** 2,
        tau_zx ** 2,
        sigma_xx * sigma_yy,
        sigma_yy * sigma_zz,
        sigma_zz * sigma_xx,
        sigma_Y ** 2
    ])
    return X


class LogisticRegression:
    """
    Binary logistic regression trained by gradient descent.

    The model is

        p = sigmoid(X @ w + b)

    with binary cross-entropy and L2 regularisation on w only.

    Parameters
    ----------
    lr : float
        Learning rate.
    n_iter : int
        Number of gradient-descent iterations.
    lam : float
        L2 regularisation strength.
    seed : int
        Random seed for parameter initialisation.
    """

    def __init__(self, lr=1e-4, n_iter=5000, lam=0.0, seed=0):
        self.lr = lr
        self.n_iter = n_iter
        self.lam = lam
        self.seed = seed

        self.w = None
        self.b = None
        self.loss_history = None

    def _loss_and_grad(self, X, y, w, b):
        """
        Evaluate the mean regularised binary cross-entropy loss and its
        gradients at the given (w, b) -- NOT self.w / self.b.

        loss = mean BCE(sigmoid(X @ w + b), y) + (lam / 2) * ||w||^2

        L2 regularisation applies to w only, never to b.

        Parameters
        ----------
        X : array-like, shape (N, d)
        y : array-like, shape (N,)
        w : array-like, shape (d,)
        b : float

        Returns
        -------
        loss : float
        grad_w : ndarray, shape (d,)
        grad_b : float
        """
        # TODO: implement.
        # This is exactly the logistic-regression special case of the
        # dL/ds = p - y result from Q2: grad_w = X.T @ (p - y) / N + lam*w,
        # grad_b = mean(p - y).

        N = X.shape[0]
        # Forward Pass
        z = X @ w + b
        p = sigmoid(z)

        eps = 1e-12
        p_safe = np.clip(p, eps, 1 - eps)

        # Binary Cross Entropy
        bce = -np.mean(y*np.log(p_safe) + (1-y) * np.log(1-p_safe))

        # L2 regularization on weights only
        reg = (self.lam / 2.0) * np.sum(w ** 2)
        loss = bce + reg

        # Gradients
        error = p - y
        grad_w = (X.T @ error) / N + self.lam * w
        grad_b = np.mean(error)

        return loss, grad_w, grad_b

    def fit(self, X, y):
        """
        Fit the model using full-batch gradient descent.

        Use _loss_and_grad(X, y, self.w, self.b) inside the update loop
        so that your gradient descent and your gradient checker are
        guaranteed to use the same formula.

        Parameters
        ----------
        X : array-like, shape (N, d)
        y : array-like, shape (N,)
            Binary labels in {0, 1}.

        Returns
        -------
        self
        """
        # TODO: implement
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        # Initialize weights and biases
        rng = np.random.default_rng(self.seed)
        self.w = rng.normal(0.0, 0.01, size=X.shape[1])
        self.b = 0.0

        # Gradient Descent
        for i in range(self.n_iter):
            loss, grad_w, grad_b = self._loss_and_grad(X, y, self.w, self.b)
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
        return self

    def predict_proba(self, X):
        """
        Return P(y=1 | X), shape (N,).
        """
        # TODO: implement
        X = np.asarray(X, dtype=float)
        z = X @ self.w + self.b
        return sigmoid(z)

    def predict(self, X):
        """
        Return binary predictions using a threshold of 0.5.
        """
        # TODO: implement
        probabilities = self.predict_proba(X)
        return (probabilities >= 0.5).astype(int)


if __name__ == "__main__":
    # Part C
    train_data = np.genfromtxt("q8_yield_train.csv", delimiter=",", names=True)
    raw_columns = ["sigma_xx", "sigma_yy", "sigma_zz", "tau_xy", "tau_yz", "tau_zx", "sigma_Y"]
    X_raw = np.column_stack([train_data[col] for col in raw_columns])
    y = train_data["yielded"].astype(float)

    # Train/Validation Split
    rng = np.random.default_rng(0)
    indices = np.arange(len(y))
    rng.shuffle(indices)

    split = int(0.8 * len(y))
    train_idx = indices[:split]
    val_idx = indices[split:]

    X_raw_train = X_raw[train_idx]
    X_raw_val = X_raw[val_idx]
    y_train = y[train_idx]
    y_val = y[val_idx]

    # Engineered Features
    X_eng = featurize(X_raw)
    X_eng_train = X_eng[train_idx]
    X_eng_val = X_eng[val_idx]

    # Compare Different Regularization Strengths
    lambda_values = [1e-4, 1e-3, 1e-2, 1e-1, 0]
    print("\nPart C: Raw vs Engineered Features")

    for lam in lambda_values:
        raw_model = LogisticRegression(lr=1e-4, n_iter=5000, lam=lam, seed=0)
        raw_model.fit(X_raw_train, y_train)
        raw_pred = raw_model.predict(X_raw_val)
        raw_accuracy = np.mean(raw_pred == y_val)

        eng_model = LogisticRegression(lr=1e-4, n_iter=5000, lam=lam, seed=0)
        eng_model.fit(X_eng_train, y_train)
        eng_pred = eng_model.predict(X_eng_val)
        eng_accuracy = np.mean(eng_pred == y_val)

        print(f"\nlambda = {lam}")
        print(f"Raw-feature validation accuracy: {raw_accuracy:.4f}")
        print(f"Engineered-feature validation accuracy: {eng_accuracy:.4f}")

    test_data = np.genfromtxt("q8_yield_test.csv", delimiter=",", names=True)
    train_sigma_Y_mean = np.mean(train_data["sigma_Y"])
    test_sigma_Y_mean = np.mean(test_data["sigma_Y"])
    print("\nMean sigma_Y comparison")
    print(f"Training set mean sigma_Y: {train_sigma_Y_mean:.4f}")
    print(f"Test set mean sigma_Y: {test_sigma_Y_mean:.4f}")


    # Part D : Final Submission
    train_data = np.genfromtxt("q8_yield_train.csv", delimiter=",", names=True)
    test_data = np.genfromtxt("q8_yield_test.csv", delimiter=",", names=True)

    raw_columns = ["sigma_xx", "sigma_yy", "sigma_zz", "tau_xy", "tau_yz", "tau_zx", "sigma_Y"]
    X_train_raw = np.column_stack([train_data[col] for col in raw_columns])
    X_test_raw = np.column_stack([test_data[col] for col in raw_columns])
    y_train = train_data["yielded"].astype(float)

    # Apply engineered feature transformation
    X_train = featurize(X_train_raw)
    X_test = featurize(X_test_raw)

    final_model = LogisticRegression(lr=1e-4, n_iter=5000, lam=1e-4, seed=0)
    final_model.fit(X_train, y_train)
    test_predictions = final_model.predict(X_test)

    submission = np.column_stack([test_data["id"].astype(int), test_predictions])
    np.savetxt("submission_q8.csv", submission, delimiter=",", header="id,yielded", comments="", fmt="%d,%d")
    print("Submission saved as: submission_q8.csv")
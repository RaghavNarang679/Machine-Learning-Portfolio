"""
APL745/AML7800 -- Homework 1. Seeded data-generation utilities only; every
other function named in Questions 1-2 is yours to implement.
Do not modify this file.
"""

import numpy as np


def student_seed(entry_no: str) -> int:
    """Seed from the digits of your entry number, e.g. '2023AM11165' -> 202311165."""
    return int("".join(c for c in entry_no if c.isdigit()))


# ============================================================
# Question 1 -- Basis Functions, Universal Approximation, and
# the Limits of Fixed Representations
# ============================================================

def get_my_targets(seed: int) -> tuple[float, float, float]:
    """Your (t1, t2, t3) for Q1 (A)(i)(b), at x = (-1, 0, 2)."""
    rng = np.random.default_rng(seed)
    t1, t2, t3 = rng.uniform(-5, 5, size=3)
    return round(float(t1), 2), round(float(t2), 2), round(float(t3), 2)


def generate_regression_data(
    seed: int, n_train: int = 50, n_test: int = 200
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Your 1D noisy regression dataset for Q1 (B)(ii)-(iii).

    Returns x_train, y_train, x_test, y_test (1D arrays).
    """
    rng = np.random.default_rng(seed)
    a1 = rng.uniform(0.5, 1.5)
    a2 = rng.uniform(1.5, 2.5)
    a3 = rng.uniform(0.1, 0.4)
    noise_std = 0.15

    def f(x):
        return a1 * np.sin(a2 * x) + a3 * x**2

    x_train = rng.uniform(-3, 3, n_train)
    y_train = f(x_train) + rng.normal(0, noise_std, n_train)
    x_test = rng.uniform(-3, 3, n_test)
    y_test = f(x_test) + rng.normal(0, noise_std, n_test)
    return x_train, y_train, x_test, y_test


# ============================================================
# Question 2 -- Perceptrons: Convergence, Limits, and Escaping
# Them by Hand
# ============================================================

def generate_perceptron_data(
    seed: int, n: int = 60, margin: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Your 2D, linearly separable, two-class dataset for Q2 (A)/(B)(i).

    Guaranteed linearly separable with margin exactly `margin`. Returns
    X (shape (n, 2)) and y (shape (n,), values in {-1, +1}).
    """
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0, 2 * np.pi)
    u = np.array([np.cos(theta), np.sin(theta)])
    perp = np.array([-u[1], u[0]])
    y = rng.choice([-1, 1], size=n)
    proj = margin + rng.uniform(0, 2.0, size=n)
    spread = rng.uniform(-3.0, 3.0, size=n)
    X = np.outer(y * proj, u) + np.outer(spread, perp)
    perm = rng.permutation(n)
    return X[perm], y[perm]


def generate_multiclass_data(
    seed: int, n_per_class: int = 40, n_classes: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Your 2D, linearly separable, n_classes-class dataset for Q2 (B)(ii).

    Returns X (shape (n_per_class*n_classes, 2)) and y (integer labels
    0..n_classes-1).
    """
    rng = np.random.default_rng(seed)
    radius = 6.0
    angles = np.linspace(0, 2 * np.pi, n_classes, endpoint=False) + rng.uniform(0, 0.3)
    Xs, ys = [], []
    for c in range(n_classes):
        center = radius * np.array([np.cos(angles[c]), np.sin(angles[c])])
        Xs.append(rng.normal(0, 0.7, (n_per_class, 2)) + center)
        ys.append(np.full(n_per_class, c))
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]

seed = student_seed("2023AM11165")
X, y = generate_perceptron_data(seed)

# B(i) and A(ii)

X_aug = np.column_stack((X, np.ones(X.shape[0])))   # Append a constant feature to incorporate the bias

def train_perceptron(X_aug, y, max_epochs=1000):
    theta = np.zeros(X_aug.shape[1])
    total_mistakes = 0
    for epoch in range(max_epochs):
        epoch_mistakes = 0
        for i in range(len(y)):
            # Update only for a misclassified example or zero score
            if y[i] * np.dot(theta, X_aug[i]) <= 0:
                theta += y[i] * X_aug[i]
                total_mistakes += 1
                epoch_mistakes += 1
        # No updates in a complete epoch means convergence
        if epoch_mistakes == 0:
            return theta, total_mistakes, epoch + 1, True

    return theta, total_mistakes, max_epochs, False

# Calculate the maximum augmented input norm
R = np.max(np.linalg.norm(X_aug, axis=1))

# Train the perceptron to obtain a separating hyperplane
theta, mistakes, epochs, converged = train_perceptron(X_aug, y)

if not converged:
    raise RuntimeError(
        "Perceptron did not converge within the specified epoch limit."
    )
# Normalize the learned parameter vector
theta_norm = np.linalg.norm(theta)
if theta_norm == 0:
    raise RuntimeError("The learned parameter vector has zero norm.")
theta_unit = theta / theta_norm

# Estimate the margin of this separator over the dataset
signed_margins = y * (X_aug @ theta_unit)
gamma = np.min(signed_margins)

if gamma <= 0:
    raise RuntimeError("The learned vector does not separate all examples.")

# Calculate the Novikoff mistake bound
bound = (R / gamma) ** 2

print("Q2 (A)(ii): Perceptron Mistake Bound")
print(f"Entry number seed       : {seed}")
print(f"Number of data points   : {len(y)}")
print(f"Maximum norm R           : {R:.4f}")
print(f"Estimated margin gamma   : {gamma:.4f}")
print(f"Theoretical bound        : {bound:.2f}")
print(f"Rounded-up bound         : {int(np.ceil(bound))}")
print(f"Actual training mistakes : {mistakes}")
print(f"Epochs until convergence : {epochs}")
print(f"Bound >= actual mistakes : {bound >= mistakes}")


# B(ii)

X_multi, y_multi = generate_multiclass_data(seed)
# Split into training (80%) and validation (20%) sets
split_idx = int(0.8 * len(y_multi))
X_fit, y_fit = X_multi[:split_idx], y_multi[:split_idx]
X_check, y_check = X_multi[split_idx:], y_multi[split_idx:]

# Add a bias feature to both sets
X_fit_aug = np.column_stack((X_fit, np.ones(len(X_fit))))
X_check_aug = np.column_stack((X_check, np.ones(len(X_check))))

# Train one binary perceptron for each class
classes = np.unique(y_multi)
class_parameters = []
for label in classes:
    # Current class is positive; all remaining classes are negative
    binary_targets = np.where(y_fit == label, 1, -1)
    params, errors, epochs_used, converged = train_perceptron(X_fit_aug, binary_targets)

    if not converged:
        raise RuntimeError(f"Perceptron for class {label} did not converge.")

    class_parameters.append(params)

class_parameters = np.array(class_parameters)

# Calculate one margin score per class for each validation sample
scores = X_check_aug @ class_parameters.T

# Select the class with the highest score
predicted_labels = classes[np.argmax(scores, axis=1)]

# Evaluate validation performance
correct_predictions = np.sum(predicted_labels == y_check)
validation_accuracy = 100 * correct_predictions / len(y_check)

print("\nQ2 (B)(ii): Multiclass One-vs-Rest Perceptron")
print(f"Total samples       : {len(y_multi)}")
print(f"Training samples    : {len(y_fit)}")
print(f"Validation samples  : {len(y_check)}")
print(f"Number of classes   : {len(classes)}")
print(f"Correct predictions : {correct_predictions}/{len(y_check)}")
print(f"Validation accuracy: {validation_accuracy:.2f}%")

# B(iii)

def forward_fcn(X, weights, biases, activations):
    """Evaluate a feedforward network on a batch of inputs."""
    layer_output = np.asarray(X, dtype=float)

    for weight, bias, activation in zip(weights, biases, activations):
        pre_activation = layer_output @ weight + bias

        if activation == "step":
            layer_output = (pre_activation >= 0).astype(float)
        elif activation == "linear":
            layer_output = pre_activation
        else:
            raise ValueError(f"Unsupported activation: {activation}")

    return layer_output

hidden_weights = np.array([
    [1.0,  0.0],
    [1.0,  0.0],
    [0.0, -1.0]
])
hidden_bias = np.array([-0.5, 0.5])

output_weights = np.array([
    [1.0],
    [1.0]
])
output_bias = np.array([-1.5])

layer_weights = [hidden_weights, output_weights]
layer_biases = [hidden_bias, output_bias]
layer_activations = ["step", "step"]

# Generate every binary combination of the three inputs
test_inputs = np.array([
    [a, b, c]
    for a in (0, 1)
    for b in (0, 1)
    for c in (0, 1)
], dtype=float)

# Evaluate the network and calculate the expected Boolean outputs
network_outputs = forward_fcn(test_inputs, layer_weights, layer_biases, layer_activations).ravel()

expected_outputs = np.array([
    int((a or b) and (not c))
    for a, b, c in test_inputs
])

print("\nQ2 (B)(iii): Hand-Constructed Network")
print("x1 x2 x3 | Predicted | Expected | Match")

for inputs, prediction, expected in zip(test_inputs, network_outputs, expected_outputs):
    print(
        f" {int(inputs[0])}  {int(inputs[1])}  {int(inputs[2])} "
        f" |     {int(prediction)}     |    {expected}     "
        f"| {'Yes' if prediction == expected else 'No'}"
    )

print(
    f"\nCorrect cases: "
    f"{np.sum(network_outputs == expected_outputs)}/{len(test_inputs)}"
)


if __name__ == "__main__":
    seed = student_seed("2023AM11165")
    print("seed:", seed)

    print("\n-- Question 1 --")
    print("targets:", get_my_targets(seed))
    xtr, ytr, xte, yte = generate_regression_data(seed)
    print("regression data:", xtr.shape[0], "train /", xte.shape[0], "test points")

    print("\n-- Question 2 --")
    Xp, yp = generate_perceptron_data(seed)
    print("perceptron data:", Xp.shape[0], "points, classes", np.unique(yp))
    
    Xm, ym = generate_multiclass_data(seed)
    print("multiclass data:", Xm.shape[0], "points, classes", np.unique(ym))

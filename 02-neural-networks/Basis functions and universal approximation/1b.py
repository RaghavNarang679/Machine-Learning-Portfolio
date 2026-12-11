"""
APL745/AML7800 -- Homework 1. Seeded data-generation utilities only; every
other function named in Questions 1-2 is yours to implement.
Do not modify this file.
"""

import numpy as np
import matplotlib.pyplot as plt
import time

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


# B(i)

def phi_polynomial(x):
    x_values = np.asarray(x, dtype=float).reshape(-1)
    return np.stack((np.ones_like(x_values), x_values, x_values**2), axis=1)

def phi_trig(x):
    x_values = np.asarray(x, dtype=float).reshape(-1)
    return np.stack((np.ones_like(x_values), np.sin(x_values), np.cos(x_values)), axis=1)

def phi_rbf(x):
    x_values = np.asarray(x, dtype=float).reshape(-1)
    centers = np.array([-1.0, 0.0, 2.0])
    squared_distances = (x_values[:, None] - centers[None, :])**2
    return np.exp(-squared_distances / 2.0)

def fit_basis_model(X, t, phi_fn, lam=0.0):
    inputs = np.asarray(X, dtype=float).reshape(-1)
    targets = np.asarray(t, dtype=float).reshape(-1)
    design = phi_fn(inputs)
    if design.shape[0] != targets.size:
        raise ValueError("Number of inputs and targets must match.")
    if lam < 0:
        raise ValueError("Regularization parameter must be non-negative.")
    feature_count = design.shape[1]

    # Ridge-regularized normal equations
    lhs = design.T @ design + lam * np.eye(feature_count)
    rhs = design.T @ targets

    weights = np.linalg.solve(lhs, rhs)
    return weights

entry = "2023AM11165"
seed = student_seed(entry)
t1, t2, t3 = get_my_targets(seed)
print("seed =", seed)
print("targets =", (t1, t2, t3))

x_check = np.array([-1.0, 0.0, 2.0])
t_check = np.array([t1, t2, t3])

basis_functions = {
    "Polynomial": phi_polynomial,
    "Trigonometric": phi_trig,
    "RBF": phi_rbf
}
weights_found = {}

for model_name, basis_fn in basis_functions.items():
    design_matrix = basis_fn(x_check)
    # lam=0 because we want exact interpolation
    weights = fit_basis_model(
        x_check, t_check, basis_fn, lam=0.0
    )
    reconstructed_targets = design_matrix @ weights
    max_error = np.max(np.abs(reconstructed_targets - t_check))
    weights_found[model_name] = weights

    print(f"\n{model_name}")
    print("Design matrix:\n", design_matrix)
    print("Weights:", weights)
    print("Maximum training residual:", max_error)

    assert max_error < 1e-6

# Verify the polynomial weights against the hand-derived formula
w_poly_hand = np.array([
    t_check[1],
    (t_check[2] + 3*t_check[1] - 4*t_check[0]) / 6,
    (2*t_check[0] - 3*t_check[1] + t_check[2]) / 6
])
weight_error = np.max(np.abs(weights_found["Polynomial"] - w_poly_hand))
print("\nPolynomial weight verification error:", weight_error)
assert weight_error < 1e-6

# Verify trigonometric weights
x_trig = np.array([-1.0, 0.0, 2.0])
Phi_trig_hand = np.column_stack([
    np.ones(3),
    np.sin(x_trig),
    np.cos(x_trig)
])
w_trig_hand = np.linalg.solve(Phi_trig_hand, t_check)
trig_error = np.max(np.abs(weights_found["Trigonometric"] - w_trig_hand))
print("\nTrigonometric weight verification error:", trig_error)
assert trig_error < 1e-6

# Verify RBF weights
x_rbf = np.array([-1.0, 0.0, 2.0])
rbf_centers = np.array([-1.0, 0.0, 2.0])
Phi_rbf_hand = np.exp(-((x_rbf[:, None] - rbf_centers[None, :]) ** 2) / 2.0)
w_rbf_hand = np.linalg.solve(Phi_rbf_hand, t_check)
rbf_error = np.max(np.abs(weights_found["RBF"] - w_rbf_hand))
print("\nRBF weight verification error:", rbf_error)
assert rbf_error < 1e-6

x_held_out = np.array([1.0])
print("\nPredictions at the held-out point x=1:")

for model_name, basis_fn in basis_functions.items():
    predicted_value = (basis_fn(x_held_out) @ weights_found[model_name])[0]
    print(f"{model_name:15s}: {predicted_value:.6f}")

# B(ii)

def random_features(X, W1, b1, activation):
    sample_points = np.asarray(X, dtype=float).reshape(-1)
    hidden_slopes = np.asarray(W1, dtype=float).reshape(-1)
    offsets = np.asarray(b1, dtype=float).reshape(-1)

    # Each row corresponds to one input point
    pre_activation = (sample_points[:, None] * hidden_slopes[None, :] + offsets[None, :])
    activation_map = {
        "step": lambda z: (z >= 0).astype(float),
        "sigmoid": lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500))),
        "relu": lambda z: np.clip(z, 0.0, None),
        "tanh": np.tanh,
        "poly2": lambda z: np.square(z),
    }

    if activation not in activation_map:
        raise ValueError(f"Unsupported activation: {activation}")
    return activation_map[activation](pre_activation)

train_x, train_t, test_x, test_t = generate_regression_data(seed)
hidden_widths = [2, 4, 8, 16, 32, 64]
nonlinearities = ["step", "sigmoid", "relu", "tanh", "poly2"]
ridge_strength = 1e-3

feature_rng = np.random.default_rng(seed)
error_by_activation = {act: [] for act in nonlinearities}

for hidden_count in hidden_widths:
    # Draw hidden-layer parameters once per width
    weight = feature_rng.standard_normal(hidden_count)
    bias = feature_rng.standard_normal(hidden_count)
    # Cache feature matrices for reuse
    train_feature_sets = {}
    test_feature_sets = {}

    for act in nonlinearities:
        train_feature_sets[act] = random_features(train_x, weight, bias, act)
        test_feature_sets[act] = random_features(test_x, weight, bias, act)

    for act in nonlinearities:
        train_design = train_feature_sets[act]
        test_design = test_feature_sets[act]

        # Ridge regression on the output weights
        feature_function = lambda x: random_features(x, weight, bias, act)
        fitted_weights = fit_basis_model(train_x,train_t,feature_function,lam=ridge_strength)

        test_predictions = test_design @ fitted_weights
        average_squared_error = np.mean((test_t - test_predictions) ** 2)

        error_by_activation[act].append(average_squared_error)

print(f"Test MSE for ridge strength = {ridge_strength:g}\n")
print(f"{'Hidden units':>12}" + "".join(f"{act:>12}" for act in nonlinearities))

for pos, hidden_count in enumerate(hidden_widths):
    values = "".join(f"{error_by_activation[act][pos]:12.5f}" for act in nonlinearities)
    print(f"{hidden_count:12d}{values}")

plt.figure(figsize=(9, 5))
for act in nonlinearities:
    plt.plot(hidden_widths, error_by_activation[act], marker="s", label=act)

plt.xscale("log", base=2)
plt.xticks(hidden_widths, [str(v) for v in hidden_widths])
plt.xlabel("Hidden-layer width")
plt.ylabel("Test MSE")
plt.title("Random-feature regression: activation comparison")
plt.grid(True, linestyle=":", alpha=0.5)
plt.legend(title="Activation")
plt.tight_layout()
plt.savefig("bii_activation_comparison.png", dpi=200)
plt.show()


# B(iii)

def ridge_objective(design, targets, coeffs, penalty):
    """Evaluate the mean-normalized ridge objective."""
    residual = design @ coeffs - targets
    data_term = np.mean(residual ** 2) / 2
    penalty_term = penalty * np.dot(coeffs, coeffs) / 2
    return data_term + penalty_term

def solve_ridge_exact(design, targets, penalty):
    """Compute the direct solution for the normalized ridge objective."""
    n_samples, n_features = design.shape
    gram_matrix = (design.T @ design) / n_samples
    target_vector = (design.T @ targets) / n_samples

    return np.linalg.solve(gram_matrix + penalty * np.eye(n_features), target_vector)

def optimize_by_gd(design, targets, penalty, rate, max_iter=10000, reference=None, tol=None):
    """Minimize ridge loss by gradient descent from zero coefficients."""
    n_samples, n_features = design.shape
    coeffs = np.zeros(n_features)
    distance_log = []
    objective_log = []
    steps_taken = 0

    for k in range(max_iter):
        residual = design @ coeffs - targets

        grad = (design.T @ residual/n_samples + penalty * coeffs)
        coeffs -= rate * grad
        steps_taken = k + 1

        objective_log.append(ridge_objective(design, targets, coeffs, penalty))

        if reference is not None:
            distance = np.linalg.norm(coeffs - reference)
            distance_log.append(distance)

            if tol is not None and distance < tol:
                break

        # Safely stop if the step size causes numerical divergence
        if not np.all(np.isfinite(coeffs)):
            break
        if np.linalg.norm(coeffs) > 1e12:
            break

    return (coeffs, np.asarray(distance_log), np.asarray(objective_log),steps_taken)

def build_random_design(inputs, width, activation, rng):
    """Create one fixed random hidden layer and its feature matrix."""
    hidden_weights = rng.standard_normal(width)
    hidden_biases = rng.standard_normal(width)

    features = random_features(inputs, hidden_weights, hidden_biases, activation)
    return features, hidden_weights, hidden_biases

# a) Convergence Comparison

penalty = 1e-3
activation_choice = "tanh"
width_choice = 32

rng_convergence = np.random.default_rng(seed + 11)
design_32, hidden_w_32, hidden_b_32 = build_random_design(train_x, width_choice, activation_choice, rng_convergence)
direct_coeffs = solve_ridge_exact(design_32, train_t, penalty)

# A moderate learning rate; part (b) tests other rates
hessian_32 = (design_32.T @ design_32/len(train_t) + penalty * np.eye(width_choice))
largest_eigenvalue_32 = np.linalg.eigvalsh(hessian_32)[-1]
gd_rate = 0.9 / largest_eigenvalue_32

print("Largest eigenvalue:", largest_eigenvalue_32)
print("Learning rate:", gd_rate)
print("Stability limit:", 2.0 / largest_eigenvalue_32)

gd_coeffs, distances, losses, iterations = optimize_by_gd(design_32, train_t, penalty, rate=gd_rate, max_iter=10000, reference=direct_coeffs)

print("\nB(iii)(a): Convergence")
print("Activation:", activation_choice)
print("Hidden units:", width_choice)
print("Learning rate:", gd_rate)
print("Iterations:", iterations)

if len(distances) > 0:
    print("Final weight distance:", f"{distances[-1]:.6e}")
    print("Final objective:", f"{losses[-1]:.6f}")

plt.figure(figsize=(8, 5))
plt.plot(np.arange(1, len(distances) + 1), distances)
plt.xlabel("Gradient descent iteration")
plt.ylabel(r"$\|w_k-w_{\mathrm{direct}}\|_2$")
plt.title("Convergence to the direct solution: tanh, H=32")
plt.yscale("log")
plt.grid(True, which="both", linestyle=":")
plt.tight_layout()
plt.savefig("biii_a_tanh_convergence.png", dpi=200)
plt.show()

# b) Learning Rate Comparison

rates_to_test = [1e-3, 1e-2, 1e-1, 1.0]
sweep_limit = 5000

# Hessian of the quadratic objective
hessian = (design_32.T @ design_32/len(train_t) + penalty * np.eye(width_choice))

largest_curvature = np.linalg.eigvalsh(hessian)[-1]
theoretical_limit = 2.0 / largest_curvature

print("\nB(iii)(b): Learning-rate sweep")
print(f"Largest Hessian eigenvalue: {largest_curvature:.6f}")
print(f"Theoretical stability limit: {theoretical_limit:.6f}")

plt.figure(figsize=(9, 5))

for rate in rates_to_test:
    _, gap_trace, loss_trace, used_steps = optimize_by_gd(design_32, train_t, penalty, rate=rate, max_iter=sweep_limit, reference=direct_coeffs)

    if not np.all(np.isfinite(gap_trace)):
        status = "numerical divergence"
    elif gap_trace[-1] > 1e6:
        status = "diverging / unstable"
    elif gap_trace[-1] < 1e-4:
        status = "converged to tolerance"
    else:
        status = "not converged within iteration limit"
    print(f"lr={rate:g}: {status}")

    # Keep only finite, positive values for logarithmic plotting
    finite_gaps = gap_trace[np.isfinite(gap_trace) & (gap_trace > 0)]
    if finite_gaps.size:
        plt.plot(np.arange(1, len(finite_gaps) + 1), finite_gaps, label=f"learning rate = {rate:g}")

    if len(gap_trace) and np.isfinite(gap_trace[-1]):
        final_gap = gap_trace[-1]
    else:
        final_gap = float("inf")

    print(f"lr={rate:g} | iterations={used_steps} | "f"final distance={final_gap:.4e}")

plt.xlabel("Iteration")
plt.ylabel(r"$\|w_k-w_{\mathrm{direct}}\|_2$")
plt.title("Learning-rate effect: tanh, H=32")
plt.yscale("log")
plt.legend()
plt.grid(True, which="both", linestyle=":")
plt.tight_layout()
plt.savefig("biii_b_learning_rate_sweep.png", dpi=200)
plt.show()

# c) Timing Comparison across widths

widths_to_time = [8, 32, 128, 512]
target_tolerance = 1e-4
max_gd_steps = 200000
rng_timing = np.random.default_rng(seed + 22)

timing_rows = []

for width in widths_to_time:
    # Generate fixed features outside the timed region
    design, _, _ = build_random_design(train_x, width, "tanh", rng_timing)
    n_samples = design.shape[0]

    # Time the direct solve
    start_time = time.perf_counter()
    reference_weights = solve_ridge_exact(design, train_t, penalty)
    exact_seconds = time.perf_counter() - start_time

    # Compute a stable learning rate for this design matrix
    curvature = (design.T @ design/n_samples + penalty * np.eye(width))
    max_eigenvalue = np.linalg.eigvalsh(curvature)[-1]
    width_specific_rate = 0.9 / max_eigenvalue

    # Time gradient descent, including iterations and stopping checks
    start_time = time.perf_counter()
    approx_weights, gap_trace, _, used_steps = optimize_by_gd(design, train_t, penalty, rate=width_specific_rate, max_iter=max_gd_steps, reference=reference_weights, tol=target_tolerance)
    gd_seconds = time.perf_counter() - start_time

    final_distance = np.linalg.norm(approx_weights - reference_weights)
    converged = final_distance < target_tolerance

    timing_rows.append((width, exact_seconds, gd_seconds, used_steps, final_distance, converged, width_specific_rate))

print("\nB(iii)(c): Runtime comparison")
print(f"{'H':>5} {'Direct(s)':>12} {'GD(s)':>12} " f"{'GD steps':>10} {'Final distance':>16} {'GD rate':>10} {'Converged?':>12}")

for row in timing_rows:
    width, direct_s, gd_s, steps, gap, converged, rate = row
    status = "Yes" if converged else "No"
    print(f"{width:5d} {direct_s:12.6f} {gd_s:12.6f} " f"{steps:10d} {gap:16.4e} {rate:10.4g} " f"{status:>12}")

# Plot elapsed times
plt.figure(figsize=(8, 5))

tested_widths = [row[0] for row in timing_rows]
direct_times = [row[1] for row in timing_rows]
gd_times = [row[2] for row in timing_rows]

plt.plot(tested_widths, direct_times, marker="o", label="Direct solve")
plt.plot(tested_widths, gd_times, marker="s", label="Gradient descent")

plt.xscale("log", base=2)
plt.yscale("log")
plt.xticks(tested_widths, [str(h) for h in tested_widths])
plt.xlabel("Hidden-layer width (H)")
plt.ylabel("Elapsed time (seconds)")
plt.title("Direct solution vs. gradient descent")
plt.grid(True, which="both", linestyle=":")
plt.legend()
plt.tight_layout()
plt.savefig("biii_c_runtime_comparison.png", dpi=200)
plt.show()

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

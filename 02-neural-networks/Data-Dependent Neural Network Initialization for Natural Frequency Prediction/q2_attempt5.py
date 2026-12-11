"""
APL745 Homework 1, Question 2 - frozen harness.

You write exactly one function: init(...) below. Everything else in this file is
frozen. Editing anything outside init(), or the returned parameter shapes, scores
zero for this question.

Run:  python3 q2_starter.py            -> writes submission.csv
      python3 q2_starter.py --validate -> local hold-out estimate, no submission

Requires: numpy, torch. Nothing else.
"""
import argparse, csv, math, time
import numpy as np
import torch

# ============================================================================
#  FROZEN HARNESS - DO NOT EDIT ANYTHING IN THIS SECTION
# ============================================================================
FEATURES = ["blade_length_m","chord_cm","thickness_root_mm","thickness_tip_mm",
            "E_GPa","density_g_cm3","poisson_ratio","rotor_speed_rev_s",
            "hub_radius_cm","pretwist_deg","cure_temperature_c",
            "fibre_volume_fraction","balance_sensor_reading","surface_quality_index"]
TARGETS  = ["f1_hz","f2_hz","f3_hz"]

WIDTH, DEPTH   = 64, 24          # 24 hidden layers of 64 units, then a linear read-out
BATCH          = 128
LR, MOMENTUM   = 0.05, 0.9
CLIP           = 1.0             # global gradient-norm clip
STEPS          = 800             # gradient steps per run - a hard stop
SEEDS          = (11, 22, 33)    # three frozen runs; every run is scored
INIT_TIME_CAP  = 60.0            # seconds; init() must return within this
BETA           = 1.5

torch.set_num_threads(2)

def phi(z):
    """Frozen activation."""
    return z * torch.sigmoid(BETA * z)

def layer_shapes(d_in, d_out):
    """[(out_features, in_features), ...] from the first layer to the read-out."""
    d = [d_in] + [WIDTH] * DEPTH + [d_out]
    return [(d[i + 1], d[i]) for i in range(len(d) - 1)]

def forward(params, x):
    """params is a list of (W, b); W has shape (out, in)."""
    n = len(params)
    for i, (W, b) in enumerate(params):
        x = x @ W.t() + b
        if i < n - 1:
            x = phi(x)
    return x

def _load(path, cols):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    ids = np.array([int(r["id"]) for r in rows])
    A = np.array([[float(r[c]) for c in cols] for r in rows], dtype=np.float32)
    return ids, A

class Harness:
    def __init__(self, X_train, Y_train):
        self.xmu, self.xsd = X_train.mean(0), X_train.std(0)
        self.ymu, self.ysd = Y_train.mean(0), Y_train.std(0)
        self.Xs = torch.from_numpy((X_train - self.xmu) / self.xsd)
        self.Ys = torch.from_numpy((Y_train - self.ymu) / self.ysd)
        self.shapes = layer_shapes(X_train.shape[1], Y_train.shape[1])

    def _call_init(self, seed):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        t0 = time.time()
        with torch.no_grad():                       # init() may not use autograd
            params = init(self.shapes, rng, self.Xs.numpy(), self.Ys.numpy(), forward)
        dt = time.time() - t0
        if dt > INIT_TIME_CAP:
            raise RuntimeError(f"init() took {dt:.1f}s, over the {INIT_TIME_CAP}s cap")
        if len(params) != len(self.shapes):
            raise RuntimeError("init() returned the wrong number of layers")
        out = []
        for (W, b), (fo, fi) in zip(params, self.shapes):
            W = torch.as_tensor(W, dtype=torch.float32).reshape(fo, fi)
            b = torch.as_tensor(b, dtype=torch.float32).reshape(fo)
            out.append((W.clone().requires_grad_(True), b.clone().requires_grad_(True)))
        return out

    def run(self, seed):
        params = self._call_init(seed)
        flat = [t for p in params for t in p]
        opt = torch.optim.SGD(flat, lr=LR, momentum=MOMENTUM)
        g = torch.Generator().manual_seed(seed)
        for _ in range(STEPS):
            i = torch.randint(0, len(self.Xs), (BATCH,), generator=g)
            loss = ((forward(params, self.Xs[i]) - self.Ys[i]) ** 2).mean()
            if not torch.isfinite(loss):
                break
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(flat, CLIP)
            opt.step()
        return params

    def predict(self, params, X):
        with torch.no_grad():
            xs = torch.from_numpy((X - self.xmu) / self.xsd)
            p = forward(params, xs).numpy() * self.ysd + self.ymu
        return np.nan_to_num(p, nan=0.0, posinf=1e6, neginf=-1e6)

# ============================================================================
#  YOUR WORK STARTS HERE - this function is the whole of Question 2
# ============================================================================
def init(shapes, rng, X, Y, fwd):
    """Return the initial parameters of the frozen network.

    shapes : list of (out_features, in_features), first layer first.
    rng    : seeded numpy Generator. Use it for every random draw you make, so
             that your submission reproduces.
    X, Y   : the standardised training inputs and targets, float32 numpy arrays.
             You may inspect them freely.
    fwd    : the frozen forward function, fwd(params, x). You may call it.

    Return : list of (W, b) with W of shape (out_features, in_features) and b of
             shape (out_features,), as numpy arrays or torch tensors.

    Rules. No gradient of the model loss may be computed here - the harness calls
    this function under torch.no_grad(), so autograd is unavailable by
    construction. init() must return within the time cap. Everything else is
    yours: any distribution, any data-dependent scheme, any number of forward
    passes.

    The stub below is the naive answer. It is not a good one.
    """
    PRE_STD = 0.425
    BIAS_JITTER = 0.1125

    RIDGE_F1 = 1.0
    RIDGE_F2 = 1.0
    RIDGE_F3 = 0.75

    # Blade-length hinges
    HINGE_M = 16
    HINGE_K = 1.5
    HINGE_PCTS = (
        1, 3, 6, 10, 15, 20, 26, 33,
        40, 50, 60, 70, 75, 80, 85, 90
    )

    # Density hinges: low-tail configuration
    DENS_M = 6
    DENS_K = 1.5
    DENS_PCTS = [
        2 + 38 * (i / (DENS_M - 1)) ** 1.5
        for i in range(DENS_M)
    ]

    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)

    # --------------------------------------------------------
    # Orthogonal initialization
    # --------------------------------------------------------
    def orthogonal(fo, fi):
        if fo >= fi:
            A = rng.normal(size=(fo, fi))
            Q, R = np.linalg.qr(A, mode="reduced")

            d = np.sign(np.diag(R))
            d[d == 0] = 1.0

            return Q * d
        else:
            A = rng.normal(size=(fi, fo))
            Q, R = np.linalg.qr(A, mode="reduced")

            d = np.sign(np.diag(R))
            d[d == 0] = 1.0

            return (Q * d).T

    layers = []
    h = X

    # --------------------------------------------------------
    # Hidden layers
    # --------------------------------------------------------
    for layer_idx, (fo, fi) in enumerate(shapes[:-1]):

        W = orthogonal(fo, fi)

        # Preserve supervised first-layer initialization
        if layer_idx == 0:
            X_aug = np.concatenate(
                [X, np.ones((len(X), 1))],
                axis=1
            )

            B = np.linalg.lstsq(
                X_aug, Y, rcond=None
            )[0][:-1]

            for j in range(3):
                direction = B[:, j]
                norm = np.linalg.norm(direction)

                if norm > 1e-12:
                    W[j] = direction / norm

            # Standardized rotor-speed direction
            speed_direction = np.zeros(fi)
            speed_direction[7] = 1.0
            W[3] = speed_direction

        # Scale each neuron's pre-activation
        pre = h @ W.T
        current_std = pre.std(axis=0)
        scale = PRE_STD / np.maximum(current_std, 1e-12)
        W = W * scale[:, None]

        # Center biases and add jitter
        pre = h @ W.T
        b = -pre.mean(axis=0)
        b += BIAS_JITTER * rng.normal(size=fo)

        # ----------------------------------------------------
        # Specialized first-layer initialization
        # ----------------------------------------------------
        if layer_idx == 0:

            # 1. Blade-length hinges: rows 0-15
            for j in range(HINGE_M):
                knee = np.percentile(
                    X[:, 0], HINGE_PCTS[j]
                )

                W[j, :] = 0.0
                W[j, 0] = HINGE_K
                b[j] = -HINGE_K * knee

            # 2. Low-density hinges: rows 16-21
            # Density is standardized feature index 5.
            for i in range(DENS_M):
                r = HINGE_M + i

                knee = np.percentile(
                    X[:, 5], DENS_PCTS[i]
                )

                W[r, :] = 0.0
                W[r, 5] = -DENS_K
                b[r] = DENS_K * knee

            # Recompute after overriding weights and biases
            pre = h @ W.T

        # Frozen activation:
        # phi(z) = z * sigmoid(1.5*z)
        z = pre + b
        h = z / (1.0 + np.exp(-1.5 * z))

        layers.append((W, b))

    # --------------------------------------------------------
    # Output layer: target-specific weighted ridge regression
    # --------------------------------------------------------
    A = np.concatenate(
        [h, np.ones((len(h), 1))],
        axis=1
    )

    # Rotor-speed weighting, retained from attempt 3
    speed_range = X[:, 7].max() - X[:, 7].min()
    u = (
        (X[:, 7] - X[:, 7].min())
        / max(speed_range, 1e-12)
    )

    w = 1.0 + 2.0 * u
    w = w / w.mean()

    # Weighted normal equations
    Aw = A * w[:, None]
    lhs = Aw.T @ A
    rhs = Aw.T @ Y

    ridge_values = [RIDGE_F1, RIDGE_F2, RIDGE_F3]
    coef = np.empty((A.shape[1], Y.shape[1]))

    for j, ridge in enumerate(ridge_values):
        R = ridge * np.eye(A.shape[1])

        # Do not regularize output bias
        R[-1, -1] = 0.0

        coef[:, j] = np.linalg.solve(
            lhs + R,
            rhs[:, j]
        )

    Wout = coef[:-1].T
    bout = coef[-1]

    layers.append((Wout, bout))

    return layers

# ============================================================================
#  FROZEN DRIVER - DO NOT EDIT
# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--train", default="train.csv")
    ap.add_argument("--test",  default="test.csv")
    ap.add_argument("--out",   default="submission.csv")
    a = ap.parse_args()

    _, XY = _load(a.train, FEATURES + TARGETS)
    X, Y = XY[:, :len(FEATURES)], XY[:, len(FEATURES):]

    if a.validate:
        k = int(0.8 * len(X))
        h = Harness(X[:k], Y[:k])
        for s in SEEDS:
            p = h.predict(h.run(s), X[k:])
            print(f"  seed {s}: hold-out RMSE {np.sqrt(((p - Y[k:])**2).mean()):.3f} Hz")
        return

    h = Harness(X, Y)
    ids, Xt = _load(a.test, FEATURES)
    rows = []
    for si, s in enumerate(SEEDS, start=1):
        t0 = time.time()
        p = h.predict(h.run(s), Xt)
        print(f"  run {si} (seed {s}) done in {time.time()-t0:.0f}s")
        for i, rid in enumerate(ids):
            for m in range(3):
                rows.append([f"{rid}_{m+1}_{si}", f"{p[i, m]:.6f}"])
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "frequency_hz"]); w.writerows(rows)
    print(f"wrote {a.out}: {len(rows)} rows")

if __name__ == "__main__":
    main()

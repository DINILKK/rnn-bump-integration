"""Temporal weighting kernels ("psychophysical kernels", PK).

A PK answers: how much did each frame influence the final estimate?
We use the paper's circular regression model (Methods, "PK"):

    estimate angle  ~  angle( sum_i beta_i * e^{i phi_i} )      (phi_i = doubled frame angle)

and choose beta to maximize sum_trials cos(estimate - model prediction).
(This is the von Mises maximum-likelihood fit; the concentration kappa does not
change the best beta, so we drop it.) Because only the ANGLE of the weighted sum
matters, beta is defined up to a positive scale; we normalize so sum(beta) = 1.

Flat kernel (all 1/8) = uniform weighting. Rising = recency. Falling = primacy.

Deviation from the paper's code: their model has an extra multiplicative factor k on
the predicted angle (theta_hat = k * angle(...)). We fix k = 1 (it changes the overall
gain, not the shape of the kernel).

Run the self-test from the repo root:
    python -m src.kernels
"""
import numpy as np
from scipy.optimize import minimize

from src.task import make_trials
from src.pvi import pvi_estimate_deg


def fit_kernel(frames_deg, estimate_deg):
    """Fit the circular-regression PK.

    Args:
        frames_deg: (n_trials, n_frames) frame orientations, deg.
        estimate_deg: (n_trials,) final orientation estimates, deg.
    Returns:
        beta: (n_frames,) weights normalized to sum to 1.
    """
    X = np.exp(1j * np.deg2rad(2.0 * frames_deg))        # doubled-angle unit vectors as complex numbers
    y = np.exp(1j * np.deg2rad(2.0 * estimate_deg))      # estimate as a doubled-angle unit vector

    def neg_score(beta):
        z = X @ beta                                      # weighted vector sum per trial
        # cos(y_angle - z_angle) = Re(y * conj(z)) / |z|
        return -np.sum(np.real(y * np.conj(z)) / (np.abs(z) + 1e-12))

    # Start from ordinary least squares of y on X (real weights), then refine.
    A = np.vstack([X.real, X.imag])
    b = np.concatenate([y.real, y.imag])
    beta0 = np.linalg.lstsq(A, b, rcond=None)[0]
    beta0 = np.clip(beta0, 1e-3, None)
    res = minimize(neg_score, beta0 / beta0.sum(), method="L-BFGS-B", bounds=[(0.0, None)] * len(beta0))
    return res.x / res.x.sum()


def pk_slope(beta):
    """Normalized PK slope (paper Methods): fit PK(t) = b0 + k * b1 * t with k = 1 / (2 var(t)).

    t = frame index 1..n. Returns b1: negative = primacy, ~0 = uniform, positive = recency.
    Our reading of the paper's definition; it lies roughly in (-1, 1).
    """
    t = np.arange(1, len(beta) + 1, dtype=float)
    ols_slope = np.polyfit(t, beta, 1)[0]
    return ols_slope * 2.0 * t.var()


def _self_test():
    trials = make_trials(4000)

    # 1) Perfect integrator -> flat kernel (every frame counts the same).
    beta_pvi = fit_kernel(trials["frames_deg"], pvi_estimate_deg(trials["inputs"]))
    assert np.abs(beta_pvi - 1 / 8).max() < 0.01, beta_pvi
    assert abs(pk_slope(beta_pvi)) < 0.05

    # 2) A known weighted integrator -> the fit recovers its weights.
    w_true = np.linspace(1.0, 3.0, 8)
    w_true /= w_true.sum()
    z = np.exp(1j * np.deg2rad(2.0 * trials["frames_deg"])) @ w_true
    est = np.rad2deg(np.angle(z)) / 2.0
    beta_w = fit_kernel(trials["frames_deg"], est)
    assert np.abs(beta_w - w_true).max() < 0.005, (beta_w, w_true)
    assert abs(pk_slope(beta_w) - pk_slope(w_true)) < 0.01  # rising = recency; true slope = 0.1875

    # 3) Same with estimation noise: still recovered, approximately.
    rng = np.random.default_rng(2)
    beta_n = fit_kernel(trials["frames_deg"], est + rng.normal(0, 5.0, est.shape))
    assert np.abs(beta_n - w_true).max() < 0.03

    # 4) Slope sign conventions on extreme kernels.
    last_only, first_only = np.eye(8)[-1], np.eye(8)[0]
    assert pk_slope(last_only) > 0.8 and pk_slope(first_only) < -0.8

    print("kernels.py: all checks passed")
    print("  PVI kernel:      ", np.round(beta_pvi, 3), f" slope {pk_slope(beta_pvi):+.3f}")
    print("  true ramp:       ", np.round(w_true, 3))
    print("  recovered ramp:  ", np.round(beta_w, 3), f" slope {pk_slope(beta_w):+.3f}")
    print(f"  extreme slopes: last-frame-only {pk_slope(last_only):+.3f}, first-frame-only {pk_slope(first_only):+.3f}")


if __name__ == "__main__":
    _self_test()

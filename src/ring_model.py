"""Reduced ring-attractor model: amplitude-phase equations (paper Eq. 1).

A "bump attractor" is a ring of neurons whose recurrent connections let a
localized hill ("bump") of activity sustain itself. The bump's POSITION (phase psi)
encodes the current estimate; its HEIGHT (amplitude R) grows as evidence accumulates.
Near bump onset the full network reduces to two equations (paper Eq. 1):

    tau dR/dt   = I1 cos(phi - psi) + I0t R - c R^3 + xi1
    tau dpsi/dt = (I1 / R) sin(phi - psi)        + xi2 / R

    phi  = stimulus angle on the ring (= doubled orientation)
    I1   = scaled stimulus strength  (paper: I1~)
    I0t  = scaled excitatory drive   (paper: I0~), I0t = kappa * (I0 - 2 sigma^2)
    c    = cubic saturation constant

Compare with the PVI: same equations WITHOUT the "internal" terms I0t*R - c*R^3.
  - I0t < 0: R leaks back to 0 -> leaky integrator -> late frames count more (recency).
  - I0t > 0: R grows on its own and saturates at sqrt(I0t/c). A big bump turns slowly
    (the 1/R), so if R grows fast early, early frames count more (primacy).

We simulate the equivalent complex form A = R e^{i psi}, which has no 1/R singularity:
    tau dA/dt = I0t A - c |A|^2 A + I1 e^{i phi} + noise

Parameter values: wimmerlab/flexbump, src/conf/conf_paper.txt
(tau = 20 ms, w = [-2, 1, 0.5], I1 = 0.005, sigma_OU = 0.15, tau_OU = 1 ms, dt = 0.2 ms)
plugged into the formulas in src/lib/lib_ring.py (coefficient_a, coefficient_c,
amp_eq_simulation). Derived values are listed in RING_CONFIG below.

Run the self-test from the repo root:
    python -m src.ring_model
"""
import numpy as np

from src.task import TASK_CONFIG, make_trials, ori_diff_deg

RING_CONFIG = dict(
    tau_ms=20.0,          # neural time constant
    dt_ms=0.2,            # integration step (paper value; small because the OU noise has tau_OU = 1 ms)
    i1_tilde=0.125,       # I1 / (2 tau w1) = 0.005 / (2 * 0.02 * 1)
    c=2.0 / 7500.0,       # = 2.667e-4, from coefficient_c with the quadratic transfer function
    kappa=2.0 / 3.0,      # I0t = kappa * (I0 - noise_shift); from coefficient_a
    noise_shift=2 * 0.15 ** 2,  # noise-induced shift of the bifurcation, 2 sigma_OU^2 = 0.045
    sigma_ou=0.15,        # OU noise amplitude
    tau_ou_ms=1.0,        # OU noise time constant
    noise_gain=2.5,       # sqrt(2) * (1 / (2 tau w1)) / sqrt(n=200), as in amp_eq_simulation
    r_init=0.2,           # initial amplitude (no bump yet), random initial phase; as in get_amp_eq_stats
    save_every_ms=10.0,   # store R(t), psi(t) at this resolution
    seed=0,
)


def drive_to_i0t(I0, cfg=RING_CONFIG):
    """Global excitatory drive I0 (network units, paper's x-axis) -> scaled I0t in Eq. 1."""
    return cfg["kappa"] * (I0 - cfg["noise_shift"])


def simulate_ring(phi_frames, I0, frame_ms=TASK_CONFIG["frame_ms"], cfg=RING_CONFIG,
                  rng=None, noise=True, i0t=None):
    """Simulate the amplitude-phase model for a batch of trials.

    Args:
        phi_frames: (n_trials, n_frames) stimulus angle on the ring, RADIANS (= 2 * orientation).
        I0: global excitatory drive (paper units, e.g. 0.02 / 0.05 / 0.08). Ignored if i0t is given.
        frame_ms: duration of each frame.
        noise: include OU noise.
        i0t: optional direct value of the scaled drive I0t (e.g. 0 for the PVI check).
    Returns dict:
        t_ms (n_save,), R (n_trials, n_save), psi (n_trials, n_save) in radians,
        estimate_deg (n_trials,) final orientation estimate = psi_end / 2, R_end (n_trials,)
    """
    if rng is None:
        rng = np.random.default_rng(cfg["seed"])
    n_trials, n_frames = phi_frames.shape
    dt, tau = cfg["dt_ms"], cfg["tau_ms"]
    steps_per_frame = int(round(frame_ms / dt))
    n_total = steps_per_frame * n_frames
    save_every = int(round(cfg["save_every_ms"] / dt))
    a = drive_to_i0t(I0, cfg) if i0t is None else i0t
    c, i1 = cfg["c"], cfg["i1_tilde"]

    # Initial state: small amplitude, random phase (homogeneous network, no bump).
    A = cfg["r_init"] * np.exp(1j * rng.uniform(-np.pi, np.pi, n_trials))
    ou = np.zeros(n_trials, dtype=complex)            # OU noise, one complex value per trial
    ou_decay = np.exp(-dt / cfg["tau_ou_ms"])
    ou_kick = cfg["sigma_ou"] * np.sqrt(1.0 - ou_decay ** 2)  # exact OU update, stationary sd = sigma_ou

    stim = np.exp(1j * phi_frames)                     # (n_trials, n_frames) unit stimulus vectors
    saved, t_saved = [A.copy()], [0.0]
    for k in range(n_total):
        if noise:
            ou = ou_decay * ou + ou_kick * (rng.standard_normal(n_trials) + 1j * rng.standard_normal(n_trials))
        drift = a * A - c * np.abs(A) ** 2 * A + i1 * stim[:, k // steps_per_frame]
        A = A + (dt / tau) * (drift + cfg["noise_gain"] * ou)
        if (k + 1) % save_every == 0:
            saved.append(A.copy())
            t_saved.append((k + 1) * dt)

    traj = np.stack(saved, axis=1)
    psi_end = np.angle(A)
    return dict(
        t_ms=np.array(t_saved),
        R=np.abs(traj),
        psi=np.angle(traj),
        estimate_deg=np.rad2deg(psi_end) / 2.0,
        R_end=np.abs(A),
    )


def _self_test():
    """Sanity checks: reduces to the PVI, and the bump amplitude behaves as theory says."""
    trials = make_trials(500)
    phi = np.deg2rad(2.0 * trials["frames_deg"])
    cfg0 = dict(RING_CONFIG, r_init=0.0)

    # 1) No internal dynamics (I0t = 0, c = 0), no noise -> exactly the PVI.
    out = simulate_ring(phi, I0=None, cfg=dict(cfg0, c=0.0), noise=False, i0t=0.0)
    err = np.abs(ori_diff_deg(out["estimate_deg"], trials["target_deg"]))
    assert err.max() < 1e-6, err.max()
    # R grows like the PVI vector length: (I1 / tau) * T_stim * resultant length.
    expected_R = RING_CONFIG["i1_tilde"] / RING_CONFIG["tau_ms"] * 2000.0 * trials["resultant"]
    assert np.allclose(out["R_end"], expected_R, rtol=1e-6)

    # 2) No stimulus, supercritical drive: a bump forms and saturates at R = sqrt(I0t / c).
    one = np.zeros((20, 8))
    I0_high = 0.08
    out = simulate_ring(one, I0_high, frame_ms=1250.0, cfg=dict(RING_CONFIG, i1_tilde=0.0), noise=False)
    R_theory = np.sqrt(drive_to_i0t(I0_high) / RING_CONFIG["c"])
    R_sim = out["R_end"].mean()
    assert np.allclose(out["R_end"], R_theory, rtol=1e-2), (R_sim, R_theory)

    # 3) No stimulus, subcritical drive (I0 < 2 sigma^2): no bump, R decays to ~0.
    out_low = simulate_ring(one, 0.02, frame_ms=1250.0, cfg=dict(RING_CONFIG, i1_tilde=0.0), noise=False)
    assert out_low["R_end"].max() < 1e-3

    # 4) Full model with noise runs and gives estimates correlated with the target.
    out = simulate_ring(phi, 0.05)
    rmse = np.sqrt(np.mean(ori_diff_deg(out["estimate_deg"], trials["target_deg"]) ** 2))
    assert rmse < 15.0, rmse

    print("ring_model.py: all checks passed")
    print(f"  I0t for I0 = 0.02 / 0.05 / 0.08: "
          + " / ".join(f"{drive_to_i0t(x):+.4f}" for x in (0.02, 0.05, 0.08)))
    print(f"  no-stimulus bump amplitude at I0 = 0.08 after 10 s: {R_sim:.2f} (theory {R_theory:.2f})")
    print(f"  reduces to PVI: max |error| = {err.max():.2e} deg")
    print(f"  I0 = 0.05 with noise: RMSE vs circular mean = {rmse:.2f} deg")


if __name__ == "__main__":
    _self_test()

"""Perfect vector integrator (PVI): the optimal benchmark for circular averaging.

Idea: add up the stimulus vectors over time, Z(t) = integral of I * e^{i*phi_stim(t)} dt.
The direction of Z is the running circular mean; its length R grows faster when the
frames agree (low uncertainty) and slower when they disagree.

In polar coordinates (paper Eq. 4, with Z = R e^{i psi}):
    dR/dt   =  I cos(phi_stim - psi)
    dpsi/dt =  (I / R) sin(phi_stim - psi)
Note the 1/R: once a lot of evidence has accumulated (large R), each new frame
rotates the estimate less. That is exactly what a running average does.

Run the self-test from the repo root:
    python -m src.pvi
"""
import numpy as np

from src.task import TASK_CONFIG, make_trials, ori_diff_deg, vec_to_ori


def pvi_from_inputs(inputs, dt_ms=TASK_CONFIG["dt_ms"]):
    """Integrate the input time series (Cartesian form; exact, no 1/R singularity).

    Args:
        inputs: (n_trials, n_steps, 2) doubled-angle input vectors.
    Returns:
        Z: (n_trials, n_steps, 2) accumulated vector after each step (units: input * ms).
    """
    return np.cumsum(inputs, axis=1) * dt_ms


def pvi_estimate_deg(inputs, dt_ms=TASK_CONFIG["dt_ms"]):
    """Final PVI orientation estimate (deg), read out at the last time step."""
    Z = pvi_from_inputs(inputs, dt_ms)
    return vec_to_ori(Z[:, -1, :])


def pvi_polar(phi_stim, dt_ms, I=1.0):
    """Euler-integrate the polar PVI equations (paper Eq. 4) for checking.

    Args:
        phi_stim: (n_trials, n_steps) stimulus angle in DOUBLED space, radians.
    Returns:
        R, psi: (n_trials,) final length and angle.
    Starts at R = I*dt, psi = first stimulus angle (the equations are singular at R = 0).
    """
    R = np.full(phi_stim.shape[0], I * dt_ms)
    psi = phi_stim[:, 0].copy()
    for k in range(1, phi_stim.shape[1]):
        d = phi_stim[:, k] - psi
        R, psi = R + dt_ms * I * np.cos(d), psi + dt_ms * (I / R) * np.sin(d)
    return R, psi


def _self_test():
    """PVI must reproduce the circular-mean target exactly when there is no noise."""
    trials = make_trials(2000)
    est = pvi_estimate_deg(trials["inputs"])
    err = ori_diff_deg(est, trials["target_deg"])
    max_err = np.abs(err).max()
    assert max_err < 1e-8, max_err

    # Length check: the final |Z| equals resultant length * total stimulus time.
    Z_final = pvi_from_inputs(trials["inputs"])[:, -1, :]
    total_ms = TASK_CONFIG["n_frames"] * TASK_CONFIG["frame_ms"]
    assert np.allclose(np.linalg.norm(Z_final, axis=-1), trials["resultant"] * total_ms)

    # The polar equations (Eq. 4, with the 1/R) converge to the same answer as dt -> 0.
    rng = np.random.default_rng(1)
    few = make_trials(200, rng=rng)
    phi = np.repeat(np.deg2rad(2.0 * few["frames_deg"]), 250, axis=1)  # 1 ms resolution
    _, psi = pvi_polar(phi, dt_ms=1.0)
    polar_err = np.abs(ori_diff_deg(np.rad2deg(psi) / 2.0, few["target_deg"]))
    assert polar_err.max() < 0.5, polar_err.max()

    # With noise added to the inputs, the error is no longer zero (sanity: the metric can detect errors).
    noisy = trials["inputs"] + rng.normal(0.0, 1.0, trials["inputs"].shape)
    noisy_rmse = np.sqrt(np.mean(ori_diff_deg(pvi_estimate_deg(noisy), trials["target_deg"]) ** 2))

    print("pvi.py: all checks passed")
    print(f"  noiseless PVI, max |error| = {max_err:.2e} deg")
    print(f"  polar Eq. 4 at dt = 1 ms, max |error| = {polar_err.max():.3f} deg")
    print(f"  PVI with input noise (sd 1 per step), RMSE = {noisy_rmse:.2f} deg")


if __name__ == "__main__":
    _self_test()

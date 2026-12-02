"""Full neural ring network (paper Eq. 3), as a POSITIVE CONTROL for our analysis tools.

Equations and parameters follow the authors' code (wimmerlab/flexbump, src/ring_simulation.py,
lines 285 and 327-328; src/lib/lib_ring.py `connectivity`; src/lib/lib_NeuroDyn.py `sigmoid_pw_v`):

    r <- r + (dt/tau) * ( -r + Phi( I_exc + I1 cos(theta_i - phi) + tau * (1/N) sum_j W_ij r_j ) / tau )
    W_ij = w0 + 2 w1 cos(theta_i - theta_j) + 2 w2 cos(2 (theta_i - theta_j)),  w = [-2, 1, 0.5]
    Phi(x) = 0 (x <= 0),  x^2 (0 < x < 1),  2 sqrt(x - 3/4) (x >= 1)        [rates in Hz: Phi / tau]
    I_exc = I_crit + I0,   I_crit = 1.0 (derived in icritical(); bump onset)

phi = stimulus angle on the ring = doubled orientation, so the stimulus I1 cos(theta_i - phi) equals
I1 * (cos theta_i, sin theta_i) . u  with our task input u = (cos phi, sin phi): no translation needed.

Deliberate simplifications (positive control for the tools, not a fit to data):
  - no noise (the paper adds OU noise, sigma_OU = 0.15);
  - trials start at the homogeneous resting state (no pre-stimulus period);
  - Euler sub-steps of 0.5 ms inside each 10 ms task step (paper: 0.2 ms).

The class mimics LeakyRNN.forward (returns dict with x, r, y), so evaluate.py and population.py
run on it unchanged. Readout y = population vector (1/N) sum_i r_i (cos theta_i, sin theta_i).

Run the self-test from the repo root:
    python -m src.ring_network
"""
import numpy as np
import torch
from scipy.optimize import brentq

from src.task import TASK_CONFIG, make_trials, ori_diff_deg, vec_to_ori

RING_NET_CONFIG = dict(
    n=200,
    tau_ms=20.0,
    modes=(-2.0, 1.0, 0.5),      # Fourier modes w0, w1, w2 of the connectivity (conf_paper.txt)
    i1=0.005,                    # stimulus strength (conf_paper.txt)
    dt_inner_ms=0.5,             # Euler sub-step inside each task step
    task_dt_ms=TASK_CONFIG["dt_ms"],
)

# Noise lowers the effective drive by 2 sigma_OU^2 = 0.045 (paper; our ring_model.py "noise_shift").
# This network is noise-free, so the drives equivalent to Week 1's I0 = 0.02 / 0.05 / 0.08 are:
NOISE_SHIFT = 0.045
EQUIV_DRIVES = {"recency": 0.02 - NOISE_SHIFT, "~uniform": 0.05 - NOISE_SHIFT, "primacy": 0.08 - NOISE_SHIFT}


def phi_raw(x):
    """Piece-wise quadratic / square-root transfer function (without the 1/tau factor). Works on tensors."""
    x = torch.as_tensor(x)
    quad = x.clamp(min=0.0, max=1.0) ** 2
    sqrt_branch = 2.0 * torch.sqrt((x - 0.75).clamp(min=0.25))          # equals 1 at x = 1: continuous
    return torch.where(x < 1.0, quad, sqrt_branch)


def icritical(cfg=RING_NET_CONFIG):
    """Critical drive for bump onset: the k=1 mode becomes unstable when w1 * Phi'(x0) = 1.

    On the quadratic branch Phi'(x) = 2x -> x0 = 1 / (2 w1); resting rate r0 = x0^2 / tau;
    x0 = tau * w0 * r0 + I_crit  ->  I_crit = x0 - w0 * x0^2.
    """
    w0, w1, _ = cfg["modes"]
    x0 = 1.0 / (2.0 * w1)
    assert 0.0 < x0 < 1.0, "derivation assumes the quadratic branch"
    return x0 - w0 * x0 ** 2


def resting_rate(i_exc, cfg=RING_NET_CONFIG):
    """Homogeneous fixed point r0 (Hz): r0 = Phi(tau_s * w0 * r0 + I_exc) / tau_s."""
    tau_s = cfg["tau_ms"] / 1000.0
    w0 = cfg["modes"][0]
    f = lambda r: r - phi_raw(torch.tensor(tau_s * w0 * r + i_exc)).item() / tau_s
    return brentq(f, 0.0, 500.0)


class RingNetwork(torch.nn.Module):
    """Hand-built ring attractor network with the same forward() interface as LeakyRNN."""

    def __init__(self, I0=0.05, cfg=RING_NET_CONFIG):
        super().__init__()
        self.cfg = dict(cfg)
        n = cfg["n"]
        self.theta = torch.arange(n, dtype=torch.float64) * 2 * np.pi / n - np.pi     # preferred angles
        d = self.theta[:, None] - self.theta[None, :]
        w0, w1, w2 = cfg["modes"]
        self.W = w0 + 2 * w1 * torch.cos(d) + 2 * w2 * torch.cos(2 * d)             # (n, n)
        self.U = torch.stack([torch.cos(self.theta), torch.sin(self.theta)], 1)      # (n, 2)
        self.tau_s = cfg["tau_ms"] / 1000.0
        self.set_drive(I0)

    def set_drive(self, I0):
        """I0 = I_exc - I_crit: the paper's control parameter (manipulation (a) in our plan)."""
        self.I0 = I0
        self.i_exc = icritical(self.cfg) + I0
        self.r0 = resting_rate(self.i_exc, self.cfg)

    @torch.no_grad()
    def forward(self, u, sigma=0.0, noise_gen=None, x0=None):
        """Simulate a batch. u: (B, T, 2) task inputs. Returns dict x (input currents), r (rates, Hz), y (readout)."""
        assert sigma == 0.0, "the positive-control ring network is noise-free"
        u = u.double()
        B, T, _ = u.shape
        n, tau = self.cfg["n"], self.tau_s
        n_sub = int(round(self.cfg["task_dt_ms"] / self.cfg["dt_inner_ms"]))
        a = self.cfg["dt_inner_ms"] / self.cfg["tau_ms"]
        r = torch.full((B, n), self.r0, dtype=torch.float64)
        xs, rs = [], []
        for t in range(T):
            stim = self.cfg["i1"] * (u[:, t] @ self.U.T)                              # I1 cos(theta_i - phi)
            for _ in range(n_sub):
                x = self.i_exc + stim + tau * (r @ self.W.T) / n
                r = r + a * (-r + phi_raw(x) / tau)
            xs.append(x)
            rs.append(r)
        r_all = torch.stack(rs, 1)
        y = r_all @ self.U / n
        return dict(x=torch.stack(xs, 1).float(), r=r_all.float(), y=y.float())


def _self_test():
    from src.rnn import estimate_vec, trials_to_torch
    from src.kernels import fit_kernel, pk_slope

    # 1) I_crit: analytic value 1.0, and the k=1 eigenvalue crosses zero there.
    ic = icritical()
    assert abs(ic - 1.0) < 1e-12, ic
    tau_s = RING_NET_CONFIG["tau_ms"] / 1000
    for di, sign in [(-0.01, -1), (+0.01, +1)]:
        r0 = resting_rate(ic + di)
        x0 = tau_s * RING_NET_CONFIG["modes"][0] * r0 + ic + di
        lam1 = -1 + RING_NET_CONFIG["modes"][1] * 2 * x0                              # (in units of 1/tau)
        assert np.sign(lam1) == sign, (di, lam1)

    # 2) Bump persistence: after the stimulus, the bump stays (I0 > 0) or decays (I0 < 0).
    trials = make_trials(200, rng=np.random.default_rng(5))
    u, target, mask = trials_to_torch(trials)
    u_long = torch.cat([u[:, :200], torch.zeros(200, 100, 2)], 1)                    # 1 s delay after the stimulus
    amp = {}
    for I0 in (-0.05, 0.05):
        net = RingNetwork(I0)
        y = net(u_long)["y"]
        amp[I0] = (y[:, 199].norm(dim=-1).mean().item(), y[:, -1].norm(dim=-1).mean().item())
    assert amp[0.05][1] > 0.8 * amp[0.05][0], amp                                   # persists
    assert amp[-0.05][1] < 0.2 * amp[-0.05][0], amp                                 # decays

    # 3-5) Accuracy, kernels and amplitude saturation at the noise-equivalent drives
    #      (Week 1 reduced model with noise: slopes +0.30 / +0.04 / -0.18).
    trials = make_trials(1000, rng=np.random.default_rng(6))
    u, target, mask = trials_to_torch(trials)
    slopes, rows = {}, []
    for I0 in EQUIV_DRIVES.values():
        out = RingNetwork(I0)(u)
        est = vec_to_ori(estimate_vec(out["y"], mask).numpy())
        rmse = np.sqrt(np.mean(ori_diff_deg(est, trials["target_deg"]) ** 2))
        beta = fit_kernel(trials["frames_deg"], est)
        slopes[I0] = pk_slope(beta)
        Rm = out["y"].norm(dim=-1).mean(0).numpy()[[(f + 1) * 25 - 1 for f in range(8)]]
        rows.append((I0, rmse, slopes[I0], Rm[7] / Rm[3], np.round(beta, 3)))
        assert rmse < 10.0, (I0, rmse)                                                 # tracks the average
        assert Rm[7] / Rm[3] < 1.6, (I0, Rm[7] / Rm[3])                               # saturates (PVI: 1.87)
    s_rec, s_uni, s_pri = (slopes[v] for v in EQUIV_DRIVES.values())
    assert s_rec > 0.15 and abs(s_uni) < 0.08 and s_pri < -0.1, slopes              # recency / uniform / primacy

    print("ring_network.py: all checks passed")
    print(f"  I_crit = {ic:.3f};  resting rate at I0 = 0.05: {RingNetwork(0.05).r0:.2f} Hz")
    print(f"  after 1 s without input: |y| {amp[0.05][0]:.2f} -> {amp[0.05][1]:.2f} (I0 = +0.05, persists), "
          f"{amp[-0.05][0]:.2f} -> {amp[-0.05][1]:.3f} (I0 = -0.05, decays)")
    for I0, rmse, s, ratio, beta in rows:
        print(f"  I0 = {I0:+.3f}: RMSE {rmse:5.2f} deg, PK slope {s:+.3f}, R(8)/R(4) {ratio:.2f}, kernel {beta}")


if __name__ == "__main__":
    _self_test()

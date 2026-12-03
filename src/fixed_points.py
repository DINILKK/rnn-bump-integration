"""Fixed-point (slow-point) analysis of a network's autonomous dynamics (Sussillo & Barak 2013).

Write the dynamics as  tau ds/dt = F(s)  (s = full state). A fixed point has F(s) = 0. We find
SLOW points by gradient descent on the state (not the weights):

    minimize  q(s) = 0.5 * ||F(s)||^2 / S^2

starting from states the network visits during trials. S is a scale for the state space: the
median distance of end-of-stimulus states from their mean (roughly the "ring radius"), so the
normalized speed v = ||F|| / S is unitless (fraction of S per tau).

Input is u = 0 (memory / response-period dynamics). Jacobian eigenvalues are in units of 1/tau.

What separates the outcomes (PROJECT_PLAN section 5, criteria 1-2):
  ring (outcome B/C):   slow points on a closed 1-D curve at ~constant radius, ONE eigenvalue ~ 0
  plane (outcome A):    slow points fill a 2-D disk (radius from ~0 to max), TWO eigenvalues ~ 0

Tolerances fixed before running on the trained RNNs:
  slow point:          v < 1e-3      (sensitivity 1e-4, 1e-2)
  "near-zero" eig:     |Re(lambda)| < 0.05 / tau   (time constant > 20 tau = 400 ms)

Run from the repo root:
    python -m src.fixed_points                                   # self-test: positive control on the ring (~1-2 min)
    python -m src.fixed_points --runs "runs/sigma0.1_seed0.pt"   # preview on trained RNNs (~25 s each)
"""
import numpy as np
import torch
import torch.nn.functional as Fn

from src.task import make_trials
from src.rnn import rate_fn, trials_to_torch

FP_CONFIG = dict(
    n_init=256,          # initial states, sampled from trial trajectories
    init_noise=0.02,     # Gaussian jitter added to the inits, in units of S
    n_iter=3000,         # Adam iterations
    lr=1e-2,             # Adam step size, in units of S / sqrt(n_dims)
    n_newton=30,         # Newton polish iterations after Adam (pseudo-inverse: handles the ring's zero mode)
    v_tol=1e-3,          # slow point: normalized speed below this
    v_fp=1e-6,           # (numerically) exact fixed point: normalized speed below this
    eig_tol=0.05,        # near-zero eigenvalue: |Re(lambda)| below this (1/tau)
    n_trials=200,        # trials used to collect initial states and the scale S
    trial_seed=2001,
    init_seed=0,
)


# ------------------------------------------------------------------------------------------------
# Adapters: each network type exposes F(s), its trajectories, and a readout angle.
# ------------------------------------------------------------------------------------------------
def rate_prime(s, cfg):
    """d rate / d x for the network's activation (src.rnn.rate_fn): softplus' = sigmoid;
    bounded r_max tanh(softplus / r_max)' = (1 - tanh^2(softplus / r_max)) * sigmoid."""
    act = cfg.get("activation", "softplus")
    if act == "softplus":
        return torch.sigmoid(s)
    if act == "bounded":
        return (1.0 - torch.tanh(Fn.softplus(s) / cfg["r_max"]) ** 2) * torch.sigmoid(s)
    raise ValueError(f"unknown activation {act!r}")


class RNNDynamics:
    """LeakyRNN, state = x.  tau dx/dt = -x + W_rec phi(x) + W_in u + b, phi = the network's own activation
    (softplus, or the bounded option since Dec 2).  Evaluated in float64."""

    def __init__(self, model):
        self.m = model
        self.cfg = model.cfg
        self.dtype = torch.float64
        g = lambda t: t.detach().double()
        self.W_rec, self.W_in, self.b = g(model.W_rec), g(model.W_in), g(model.b)
        self.W_out, self.b_out = g(model.W_out), g(model.b_out)

    def F(self, s, u=None):
        drive = rate_fn(s, self.cfg) @ self.W_rec.T + self.b
        if u is not None:
            drive = drive + u @ self.W_in.T
        return -s + drive

    def jac(self, s):
        """Batched Jacobian dF/ds at u = 0: -I + W_rec diag(phi'(s)). (K, N) -> (K, N, N)."""
        eye = torch.eye(s.shape[1], dtype=s.dtype)
        return -eye + self.W_rec[None] * rate_prime(s, self.cfg)[:, None, :]

    @torch.no_grad()
    def trajectories(self, u):
        return self.m(u.float(), sigma=0.0)["x"].double()       # (B, T, N), simulated as trained (float32)

    @torch.no_grad()
    def readout(self, s):
        """2-D output vector (doubled-angle space)."""
        return rate_fn(s, self.cfg) @ self.W_out.T + self.b_out


class RingDynamics:
    """RingNetwork, state = rates r (Hz).  tau dr/dt = -r + Phi(I_exc + tau W r / n + stim) / tau."""

    def __init__(self, ring):
        from src.ring_network import phi_raw
        self.net, self.phi = ring, phi_raw
        self.dtype = torch.float64

    def F(self, s, u=None):
        n, tau = self.net.cfg["n"], self.net.tau_s
        x = self.net.i_exc + tau * (s @ self.net.W.T) / n
        if u is not None:
            x = x + self.net.cfg["i1"] * (u @ self.net.U.T)
        return -s + self.phi(x) / tau

    def jac(self, s):
        """Batched Jacobian at u = 0: dF_i/dr_j = -delta_ij + Phi'(x_i) W_ij / n."""
        n, tau = self.net.cfg["n"], self.net.tau_s
        x = self.net.i_exc + tau * (s @ self.net.W.T) / n
        dphi = torch.where(x <= 0, torch.zeros_like(x),
                           torch.where(x < 1.0, 2.0 * x, 1.0 / torch.sqrt((x - 0.75).clamp(min=0.25))))
        return -torch.eye(n, dtype=s.dtype) + dphi[:, :, None] * self.net.W[None] / n

    @torch.no_grad()
    def trajectories(self, u):
        return self.net(u)["r"].double()

    @torch.no_grad()
    def readout(self, s):
        return s @ self.net.U / self.net.cfg["n"]


# ------------------------------------------------------------------------------------------------
# Core
# ------------------------------------------------------------------------------------------------
def state_samples(dyn, cfg=FP_CONFIG):
    """Trial trajectories -> (all visited states (B*T, n), scale S, end-of-stimulus states)."""
    trials = make_trials(cfg["n_trials"], rng=np.random.default_rng(cfg["trial_seed"]))
    u, _, mask = trials_to_torch(trials)
    traj = dyn.trajectories(u.to(dyn.dtype))
    stim_end = int(np.argmax(trials["response_mask"])) - 1
    s_end = traj[:, stim_end]
    S = (s_end - s_end.mean(0)).norm(dim=1).median().item()
    return traj.reshape(-1, traj.shape[-1]), S, s_end


def find_slow_points(dyn, cfg=FP_CONFIG):
    """Minimize the normalized speed from many initial states.

    Returns dict: points (K, n), v (K,) normalized speeds, S, s_end (end-of-stimulus states).
    All K optimized points are returned; apply v < v_tol yourself (keeps the sensitivity check cheap).
    """
    states, S, s_end = state_samples(dyn, cfg)
    g = torch.Generator().manual_seed(cfg["init_seed"])
    idx = torch.randint(0, states.shape[0], (cfg["n_init"],), generator=g)
    n = states.shape[1]
    s0 = states[idx] + cfg["init_noise"] * S / np.sqrt(n) * torch.randn(cfg["n_init"], n, generator=g, dtype=dyn.dtype)
    s = s0.clone().requires_grad_(True)
    opt = torch.optim.Adam([s], lr=cfg["lr"] * S / np.sqrt(n))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["n_iter"])
    for _ in range(cfg["n_iter"]):
        q = 0.5 * (dyn.F(s) ** 2).sum(1) / S ** 2                  # per-point speed^2 (separable)
        opt.zero_grad()
        q.sum().backward()
        opt.step()
        sched.step()
    s = newton_polish(dyn, s.detach().to(torch.float64), cfg["n_newton"])
    with torch.no_grad():
        v = dyn.F(s.to(dyn.dtype)).norm(dim=1).double() / S
    return dict(points=s, v=v, S=S, s_end=s_end.double(), s0=s0)


@torch.no_grad()
def newton_polish(dyn, s, n_iter):
    """Damped Gauss-Newton on F(s) = 0: s <- s - step * pinv(J) F, step halved until ||F|| decreases.

    pinv gives the minimum-norm step, so a zero eigenvalue (motion along a ring or plane of fixed
    points) does not blow the step up. Runs in float64. Points that cannot improve are left alone.
    """
    to = lambda z: z.to(dyn.dtype)
    for _ in range(n_iter):
        Fs = dyn.F(to(s)).double()
        J = dyn.jac(to(s)).double()
        delta = -(torch.linalg.pinv(J, rtol=1e-10) @ Fs[:, :, None])[:, :, 0]
        f0 = Fs.norm(dim=1)
        step = torch.ones(len(s), 1, dtype=torch.float64)
        for _ in range(10):                                        # backtracking per point
            trial = s + step * delta
            better = dyn.F(to(trial)).double().norm(dim=1) < f0
            if better.all():
                break
            step = torch.where(better[:, None], step, 0.5 * step)
        s = torch.where(better[:, None], s + step * delta, s)
    return s


def jacobian_eigs(dyn, points):
    """Eigenvalues of dF/ds at each point, sorted by real part (descending). Returns complex (K, n)."""
    lam = torch.linalg.eigvals(dyn.jac(points.to(dyn.dtype)).double())
    order = torch.argsort(lam.real, dim=1, descending=True)
    return torch.gather(lam, 1, order).numpy()


def jacobian_autograd(dyn, p):
    """Reference Jacobian at one point via autograd (used only to test the analytic jac())."""
    return torch.autograd.functional.jacobian(lambda z: dyn.F(z[None])[0], p)


TRIAL_TAU = 2250.0 / 20.0     # trial length (2.25 s) in units of tau: eigenvalues are also shown x this


def coding_plane(ref):
    """Mean and top-2 PCs of the end-of-stimulus states (the plane in which the estimate is coded)."""
    mu = ref.mean(0)
    _, _, V = torch.pca_lowrank(ref - mu, q=2, center=False)
    return mu, V


def fit_ellipse(P):
    """Direct least-squares ellipse fit (Fitzgibbon et al. 1999; stable form of Halir & Flusser 1998).

    P: (K, 2) points, K >= 6. Returns conic coefficients (a, b, c, d, e, f) of
    a x^2 + b xy + c y^2 + d x + e y + f = 0, constrained to be an ellipse (4ac - b^2 > 0),
    or None if no valid ellipse exists (degenerate input).
    """
    x, y = P[:, 0], P[:, 1]
    D1 = np.column_stack([x * x, x * y, y * y])
    D2 = np.column_stack([x, y, np.ones_like(x)])
    S1, S2, S3 = D1.T @ D1, D1.T @ D2, D2.T @ D2
    try:
        T = -np.linalg.solve(S3, S2.T)
    except np.linalg.LinAlgError:
        return None
    M = S1 + S2 @ T
    M = np.array([M[2] / 2.0, -M[1], M[0] / 2.0])               # inv(C1) @ M, C1 = [[0,0,2],[0,-1,0],[2,0,0]]
    w, vecs = np.linalg.eig(M)
    vecs = np.real(vecs)
    cond = 4.0 * vecs[0] * vecs[2] - vecs[1] ** 2
    ok = np.where(cond > 0)[0]
    if len(ok) == 0:
        return None
    a1 = vecs[:, ok[0]]
    coef = np.concatenate([a1, T @ a1])
    if coef[0] < 0:                                              # make the quadratic form positive definite
        coef = -coef
    return coef


def elliptical_radius(P, coef):
    """rho(p) = sqrt((p-c)^T A (p-c) / -Q(c)): equals 1 on the fitted ellipse, 0 at its center.

    Returns (rho (K,), center (2,), axis_ratio = minor/major semi-axis).
    """
    a, b, c, d, e, f = coef
    A = np.array([[a, b / 2.0], [b / 2.0, c]])
    ctr = np.linalg.solve(2.0 * A, -np.array([d, e]))
    q_ctr = a * ctr[0] ** 2 + b * ctr[0] * ctr[1] + c * ctr[1] ** 2 + d * ctr[0] + e * ctr[1] + f
    if q_ctr >= 0:                                              # degenerate (imaginary ellipse)
        return None
    dp = P - ctr
    rho = np.sqrt(np.einsum("ki,ij,kj->k", dp, A, dp) / -q_ctr)
    ev = np.linalg.eigvalsh(A)
    return rho, ctr, float(np.sqrt(ev[0] / ev[1]))              # semi-axes ~ 1/sqrt(eig)


def fit_ring_shape(Pn):
    """Ellipse fit with a second pass that ignores points near the center (e.g. a no-bump state).

    Pn: (K, 2) normalized plane coordinates. Returns (coef, axis_ratio) or (None, nan) if K < 6
    or no valid ellipse.
    """
    if len(Pn) < 6:
        return None, float("nan")
    coef = fit_ellipse(Pn)
    if coef is None or elliptical_radius(Pn, coef) is None:
        return None, float("nan")
    rho = elliptical_radius(Pn, coef)[0]
    far = rho > 0.3 * np.median(rho)
    if far.sum() >= 6:
        coef2 = fit_ellipse(Pn[far])
        if coef2 is not None and elliptical_radius(Pn, coef2) is not None:
            coef = coef2
    return coef, elliptical_radius(Pn, coef)[2]


def geometry(dyn, points, ref):
    """Shape of a set of slow points in the coding plane (top-2 PCs of the end-of-stimulus states `ref`).

    RADIUS: an ellipse is fitted to the points themselves (two passes, see fit_ring_shape) and each
    point gets its elliptical radius rho (= 1 on the fitted ellipse), so a non-circular ring still has
    constant radius. Fitting the center also removes the off-center bias of the end-state mean.
    Radii are reported relative to the mean rho of the end-of-stimulus states.
    ANGLE: decoded doubled angle from the network's OWN readout (independent of the PCA and its center).

    Returns per-point radius_rel and angles_deg, and set statistics:
        max_gap_deg    largest angular gap between neighbouring points (decoded angle); small = full circle
        ring_fraction  fraction of points within +/-10% of the median radius (ring ~1, filled disk small)
        radius_cv      std / mean of the radius
        axis_ratio     minor/major axis of the fitted ellipse (1 = circle)
        coverage       fraction of 36 bins (10 deg) containing >= 1 point (depends on #points)
    """
    mu, V = coding_plane(ref)
    P, Pref = ((points - mu) @ V).numpy(), ((ref - mu) @ V).numpy()
    m0, sc = Pref.mean(0), Pref.std() + 1e-12                    # normalize for a well-conditioned fit
    Pn, Prefn = (P - m0) / sc, (Pref - m0) / sc
    y = dyn.readout(points)
    ang = torch.rad2deg(torch.atan2(y[:, 1], y[:, 0])).numpy()
    coef, axis_ratio = fit_ring_shape(Pn)
    if coef is None:                                             # too few points / degenerate: no geometry
        return dict(radius_rel=np.full(len(P), np.nan), angles_deg=ang, axis_ratio=float("nan"))
    rad, rad_ref = elliptical_radius(Pn, coef)[0], elliptical_radius(Prefn, coef)[0].mean()
    rel = rad / rad_ref
    med = np.median(rel)
    a = np.sort(ang)
    gaps = np.diff(np.concatenate([a, [a[0] + 360.0]]))
    return dict(radius_rel=rel, angles_deg=ang, axis_ratio=axis_ratio,
                coverage=len(np.unique(np.floor((ang + 180.0) / 10.0).astype(int) % 36)) / 36.0,
                max_gap_deg=float(gaps.max()),
                ring_fraction=float(np.mean(np.abs(rel - med) < 0.1 * med)),
                radius_cv=float(rel.std() / rel.mean()), radius_median=float(med))


def summarize(dyn, res, cfg=FP_CONFIG, center_rel=0.1):
    """Split the optimized points into families and describe each.

    slow    : v < v_tol  -> the set used for the geometry (PROJECT_PLAN criterion 1: "slow points")
    fixed   : v < v_fp   (subset of slow; numerically exact fixed points, reported as a count)
    center  : slow points within center_rel x the end-of-stimulus radius of the fitted center
              (e.g. the "no bump" state of the ring network)
    outer   : the other slow points -> ring (constant radius) or filled disk (spread of radii)
    Jacobian eigenvalues (real parts, 1/tau, sorted lam1 >= lam2 >= ...) at every slow point.
    """
    v = res["v"].numpy()
    slow = v < cfg["v_tol"]
    pts = res["points"][torch.as_tensor(slow)]
    out = dict(n_init=len(v), n_slow=int(slow.sum()), n_fixed=int((v < cfg["v_fp"]).sum()),
               v_median=float(np.median(v)), S=res["S"])
    if out["n_slow"] == 0:
        out.update(n_center=0, n_outer=0)
        return out
    geo = geometry(dyn, pts, res["s_end"])
    lam = jacobian_eigs(dyn, pts).real
    center = np.nan_to_num(geo["radius_rel"], nan=np.inf) < center_rel
    out.update(n_center=int(center.sum()), n_outer=int((~center).sum()), lam=lam, geo_all=geo)
    if center.any():
        out["center_lam1"] = lam[center, 0]
    if (~center).sum() >= 6:
        out.update(outer=geometry(dyn, pts[torch.as_tensor(~center)], res["s_end"]), outer_lam=lam[~center])
    return out


def describe(name, s, cfg=FP_CONFIG):
    """One readable block per network."""
    lines = [f"{name}: {s['n_slow']}/{s['n_init']} slow (v<{cfg['v_tol']:g}), of which {s['n_fixed']} exact "
             f"(v<{cfg['v_fp']:g}); {s['n_center']} center, {s['n_outer']} outer"]
    if "outer" in s and "ring_fraction" not in s["outer"]:
        lines.append("    outer: geometry undefined (fewer than 6 points or no valid ellipse)")
    elif "outer" in s:
        o, lam = s["outer"], s["outer_lam"]
        l1, l2 = np.median(lam[:, 0]), np.median(lam[:, 1])
        q10, q90 = np.quantile(o["radius_rel"], [0.1, 0.9])
        lines.append(f"    outer: max gap {o['max_gap_deg']:.0f} deg, ring_fraction {o['ring_fraction']:.2f}, axis ratio {o['axis_ratio']:.2f}, "
                     f"radius CV {o['radius_cv']:.2f}, radius/stim-end median {o['radius_median']:.2f} "
                     f"[10-90%: {q10:.2f}-{q90:.2f}]")
        lines.append(f"    outer eigenvalues (median): lam1 {l1:+.4f}, lam2 {l2:+.4f} /tau "
                     f"(= {l1 * TRIAL_TAU:+.2f}, {l2 * TRIAL_TAU:+.2f} per trial); lam3 {np.median(lam[:, 2]):+.3f}")
    if "center_lam1" in s:
        c = np.median(s["center_lam1"])
        lines.append(f"    center: lam1 {c:+.4f} /tau ({'unstable' if c > 1e-4 else 'stable/marginal'})")
    return "\n".join(lines)


def _self_test():
    from src.ring_network import RingNetwork, EQUIV_DRIVES
    from src.rnn import LeakyRNN, bounded_config
    torch.manual_seed(0)

    # 1) Analytic Jacobians match autograd (ring, an untrained softplus RNN, and an untrained BOUNDED RNN at
    #    states from far below to far above its ceiling r_max = 190: softplus(x) up to ~4 r_max).
    ring = RingDynamics(RingNetwork(0.035))
    rnn = RNNDynamics(LeakyRNN(seed=0))
    rnn_b = RNNDynamics(LeakyRNN(bounded_config(1.7), seed=0))
    for dyn, s0 in [(ring, 13.0 + 5 * torch.rand(2, 200, dtype=torch.float64)),
                    (rnn, torch.randn(2, 128, dtype=torch.float64)),
                    (rnn_b, 250.0 * torch.randn(2, 128, dtype=torch.float64))]:
        Ja = dyn.jac(s0)
        for k in range(2):
            assert torch.allclose(Ja[k], jacobian_autograd(dyn, s0[k]), atol=1e-8)

    # 2) Newton on a linear system with a 2-D null space ("plane integrator"): every start
    #    converges to its own point on the plane -> radii stay spread -> NOT a ring.
    class Plane:
        dtype = torch.float64
        A = torch.diag(torch.tensor([0.0, 0.0, -1.0, -0.5], dtype=torch.float64))
        def F(self, s, u=None): return s @ self.A.T
        def jac(self, s): return self.A.expand(len(s), 4, 4)
        def readout(self, s): return s[:, :2]
    plane = Plane()
    g = torch.Generator().manual_seed(1)
    rad0 = torch.rand(300, generator=g, dtype=torch.float64)                    # radii 0..1
    ang0 = 2 * np.pi * torch.rand(300, generator=g, dtype=torch.float64)
    s0 = torch.stack([rad0 * torch.cos(ang0), rad0 * torch.sin(ang0),
                      torch.randn(300, generator=g, dtype=torch.float64), torch.randn(300, generator=g, dtype=torch.float64)], 1)
    fp = newton_polish(plane, s0, 5)
    assert plane.F(fp).norm(dim=1).max() < 1e-12
    ref = torch.stack([torch.cos(ang0), torch.sin(ang0), 0 * ang0, 0 * ang0], 1)    # end-states on the unit circle
    gp = geometry(plane, fp[rad0 > 0.1], ref)
    lam_p = jacobian_eigs(plane, fp[:1]).real[0]
    assert gp["ring_fraction"] < 0.3 and np.allclose(lam_p[:2], 0.0), (gp["ring_fraction"], lam_p)

    # 3) A SQUASHED ring (axes 3 : 1, tilted out of the PC axes) must still count as a ring (ellipse fit),
    #    while an isotropic (circle) radius would call it irregular.
    t = 2 * np.pi * torch.rand(300, generator=g, dtype=torch.float64)
    R = torch.tensor([[np.cos(0.5), -np.sin(0.5)], [np.sin(0.5), np.cos(0.5)]], dtype=torch.float64)
    ell2 = torch.stack([3 * torch.cos(t), torch.sin(t)], 1) @ R.T
    ell = torch.cat([ell2, 0.01 * torch.randn(300, 2, generator=g, dtype=torch.float64)], 1)
    ref_e = ell * (0.8 + 0.4 * torch.rand(300, 1, generator=g, dtype=torch.float64))   # end-states around it
    ge = geometry(plane, ell, ref_e)
    iso = ((ell2 - ell2.mean(0)).norm(dim=1)).numpy()
    iso_frac = np.mean(np.abs(iso - np.median(iso)) < 0.1 * np.median(iso))
    assert ge["ring_fraction"] > 0.95 and abs(ge["axis_ratio"] - 1 / 3) < 0.02, ge
    assert iso_frac < 0.5, iso_frac

    # 4) Positive control: hand-built ring at the noise-equivalent uniform and primacy drives.
    cfg = dict(FP_CONFIG, n_iter=1000)
    for name, I0 in [("~uniform", EQUIV_DRIVES["~uniform"]), ("primacy", EQUIV_DRIVES["primacy"])]:
        dyn = RingDynamics(RingNetwork(I0))
        s = summarize(dyn, find_slow_points(dyn, cfg), cfg)
        print(describe(f"ring I0 {I0:+.3f} ({name})", s))
        o, lam = s["outer"], s["outer_lam"]
        assert o["max_gap_deg"] < 30 and o["ring_fraction"] > 0.9, o              # closed 1-D ring, full circle
        # >= 95%: a slow point still sliding off the unstable center may be included (seen: 1 of 213)
        assert np.mean(np.abs(lam[:, 0]) < 1e-3) > 0.95, lam[:, 0]               # one zero mode (along the ring)
        assert np.mean(lam[:, 1] < -1e-4) > 0.95, lam[:, 1]                      # the rest negative

    print("fixed_points.py: all checks passed")
    print(f"  plane toy: ring_fraction {gp['ring_fraction']:.2f} (disk), eigenvalues {lam_p.round(3)}")
    print(f"  squashed ring (3:1): ring_fraction {ge['ring_fraction']:.2f} with the ellipse fit "
          f"(axis ratio {ge['axis_ratio']:.3f}) vs {iso_frac:.2f} with a plain circular radius")


def run_cli(run_glob, cfg=FP_CONFIG):
    """Print the fixed-point summary for every checkpoint matching run_glob."""
    import glob
    from src.train import load_run
    paths = sorted(glob.glob(run_glob), key=lambda p: (len(p), p))
    assert paths, f"no runs match {run_glob}"
    for p in paths:
        model, ck = load_run(p)
        dyn = RNNDynamics(model)
        print(describe(f"{p} (sigma {ck['sigma']:g}, {ck['train_config']['n_steps']} steps)",
                       summarize(dyn, find_slow_points(dyn, cfg), cfg), cfg), flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=None, help='e.g. "runs/sigma0.1_seed*.pt"; omit to run the self-test')
    args = ap.parse_args()
    _self_test() if args.runs is None else run_cli(args.runs)

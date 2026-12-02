"""Attractor criteria 3-5 (PROJECT_PLAN section 5): persistence, bump shape, perturbation.

All tests start from the network's own end-of-stimulus states (8 frames shown, noise-free), then
switch the input OFF and simulate the autonomous dynamics for a delay (default 1 s).
Angles come from the network's OWN readout (doubled-angle space), reported as orientation degrees
(= doubled / 2). Works for trained RNNs and the hand-built ring through the adapters in fixed_points.py.

Tolerances and the classification rule, fixed BEFORE running on the trained RNNs (Dec 2):
  3. persistent           : median |angle drift| over the 1 s delay (noise-free) < 5 deg
  4. bump (plan wording)  : aligned population profile has ONE peak AND first Fourier mode > 50 % of the
                            power in modes 1-4.  A cosine-tuned population passes this too (plan's caveat),
                            so we also report higher_mode_frac = power in modes 2-4 (bump > ~0.05, cosine ~0).
  5. perturbation         : (a) random kick, size 0.2 S, direction isotropic in state space;
                            (b) radial push: s -> c + 1.2 (s - c), c = the "no-evidence" state (same trial
                                length, all-zero input), so the push scales the coded vector without rotating it.
                            Reported: phase displacement (just after the kick), phase drift (during the
                            delay), radial recovery = 1 - |d amp(end)| / |d amp(start)|.
  Outcome rule:  B/C need criterion 1 (ring, fixed_points / ring_sweep).
                 A = no ring AND persistent AND radial-push recovery < 0.5 (holds angle, keeps amplitude).
                 other = everything else.

Run the self-test (positive control: ring; negative control: linear plane) from the repo root:
    python -m src.dynamics_tests
"""
import numpy as np
import torch

from src.task import make_trials
from src.rnn import trials_to_torch
from src.population import fit_tuning
from src.fixed_points import RNNDynamics, RingDynamics

DYN_CONFIG = dict(
    n_trials=200,
    trial_seed=4001,
    noise_seed=4002,
    delay_ms=1000.0,
    kick_rel=0.2,              # random kick size, in units of S
    radial_scale=1.2,          # radial push: distance from center x 1.2
    persist_max_deg=5.0,
    bump_min_frac1=0.5,
    recovery_max_for_A=0.5,
    n_bins=18,                 # angle bins (doubled space, 20 deg) for the bump profile
    min_tuning_r2=0.5,
)


# ------------------------------------------------------------------------------------------------
# Simulation of the autonomous dynamics (input off), matching each network's own integration scheme
# ------------------------------------------------------------------------------------------------
def euler_scheme(dyn):
    """(fraction dt/tau per Euler step, Euler steps per 10 ms task step) as in the network's forward()."""
    if isinstance(dyn, RNNDynamics):
        return dyn.m.alpha, 1                                      # dt 10 ms, tau 20 ms -> 0.5
    if isinstance(dyn, RingDynamics):
        c = dyn.net.cfg
        return c["dt_inner_ms"] / c["tau_ms"], int(round(c["task_dt_ms"] / c["dt_inner_ms"]))
    return getattr(dyn, "alpha", 0.5), getattr(dyn, "n_sub", 1)    # toy adapters


@torch.no_grad()
def simulate(dyn, s0, delay_ms, sigma=0.0, gen=None, dt_task_ms=10.0):
    """Run tau ds/dt = F(s) (u = 0) from s0 (B, n) -> readout y (B, T+1, 2) incl. the start, and final states.

    sigma > 0 adds the RNN's training-style state noise sqrt(2 alpha) sigma xi (RNNs only).
    """
    a, n_sub = euler_scheme(dyn)
    s = s0.clone()
    ys = [dyn.readout(s)]
    for _ in range(int(round(delay_ms / dt_task_ms))):
        for _ in range(n_sub):
            s = s + a * dyn.F(s)
            if sigma > 0:
                s = s + np.sqrt(2 * a) * sigma * torch.randn(s.shape, generator=gen, dtype=s.dtype)
        ys.append(dyn.readout(s))
    return torch.stack(ys, 1), s


def angle_deg(y):
    """Readout (..., 2) in doubled space -> ORIENTATION degrees (half the doubled angle)."""
    return 0.5 * np.rad2deg(np.arctan2(y[..., 1], y[..., 0]))


def ori_diff(a, b):
    return (np.asarray(a) - np.asarray(b) + 90.0) % 180.0 - 90.0


@torch.no_grad()
def end_states(dyn, cfg=DYN_CONFIG):
    """Noise-free end-of-stimulus states, their trials, scale S, and the no-evidence state c.

    c = state at the same time point after an all-zero input (plane: origin; ring: homogeneous state).
    """
    trials = make_trials(cfg["n_trials"], rng=np.random.default_rng(cfg["trial_seed"]))
    u, _, _ = trials_to_torch(trials)
    stim_end = int(np.argmax(trials["response_mask"])) - 1
    u_all = torch.cat([u, torch.zeros_like(u[:1])])                            # last row: zero evidence
    if isinstance(dyn, RNNDynamics):
        out = dyn.m(u_all, sigma=0.0)
        s_all, r_all = out["x"][:, stim_end].double(), out["r"][:, stim_end].double()
    else:
        out = dyn.net(u_all)
        s_all = out["r"][:, stim_end].double()
        r_all = s_all
    s_end, rates, c = s_all[:-1], r_all[:-1], s_all[-1]
    S = (s_end - s_end.mean(0)).norm(dim=1).median().item()
    return trials, s_end, rates, S, c


# ------------------------------------------------------------------------------------------------
# Criterion 3: persistence
# ------------------------------------------------------------------------------------------------
def persistence(dyn, s_end, trials, cfg=DYN_CONFIG, sigma=0.0):
    gen = torch.Generator().manual_seed(cfg["noise_seed"])
    y, _ = simulate(dyn, s_end, cfg["delay_ms"], sigma, gen)
    y = y.numpy()
    a0, a1 = angle_deg(y[:, 0]), angle_deg(y[:, -1])
    amp0, amp1 = np.linalg.norm(y[:, 0], axis=1), np.linalg.norm(y[:, -1], axis=1)
    res = trials["resultant"]
    return dict(drift_deg=float(np.median(np.abs(ori_diff(a1, a0)))),
                amp_ratio=float(np.median(amp1 / amp0)),
                # ring: final amplitude ~ independent of the evidence strength; plane: proportional
                r_amp_resultant_start=float(np.corrcoef(amp0, res)[0, 1]),
                r_amp_resultant_end=float(np.corrcoef(amp1, res)[0, 1]))


# ------------------------------------------------------------------------------------------------
# Criterion 4: bump shape
# ------------------------------------------------------------------------------------------------
def bump_profile(dyn, s_end, rates, trials, cfg=DYN_CONFIG):
    """Population activity aligned to each trial's decoded angle, averaged -> profile over n_bins."""
    rates = rates.numpy()
    pref, depth, r2 = fit_tuning(rates, trials["target_deg"])
    keep = r2 > cfg["min_tuning_r2"]
    if keep.sum() < 10:
        return dict(n_tuned=int(keep.sum()), n_peaks=-1, frac1=np.nan, higher_mode_frac=np.nan, profile=None)
    phi = np.deg2rad(2.0 * angle_deg(dyn.readout(s_end).numpy()))             # decoded doubled angle per trial
    rel = (pref[keep][None, :] - phi[:, None] + np.pi) % (2 * np.pi) - np.pi    # (trials, units)
    z = rates[:, keep]
    z = (z - z.mean(0)) / (z.std(0) + 1e-12)                                    # each unit on the same scale
    edges = np.linspace(-np.pi, np.pi, cfg["n_bins"] + 1)
    idx = np.clip(np.digitize(rel, edges) - 1, 0, cfg["n_bins"] - 1)
    prof = np.array([z[idx == b].mean() if (idx == b).any() else np.nan for b in range(cfg["n_bins"])])
    prof = np.where(np.isnan(prof), np.nanmean(prof), prof)
    centers = 0.5 * (edges[:-1] + edges[1:])
    P = np.array([np.abs(np.sum(prof * np.exp(-1j * k * centers))) ** 2 for k in range(1, 5)])
    sm = np.convolve(np.r_[prof[-1], prof, prof[0]], np.ones(3) / 3, "valid")    # circular 3-bin smoothing
    peaks = int(np.sum((sm > np.roll(sm, 1)) & (sm > np.roll(sm, -1))))
    return dict(n_tuned=int(keep.sum()), n_peaks=peaks, frac1=float(P[0] / P.sum()),
                higher_mode_frac=float(P[1:].sum() / P.sum()), profile=prof)


# ------------------------------------------------------------------------------------------------
# Criterion 5: perturbation
# ------------------------------------------------------------------------------------------------
def kick_response(dyn, s_end, s_kicked, cfg=DYN_CONFIG):
    """Compare kicked vs unkicked autonomous runs: phase displacement, phase drift, radial recovery."""
    y0, _ = simulate(dyn, s_end, cfg["delay_ms"])
    y1, _ = simulate(dyn, s_kicked, cfg["delay_ms"])
    y0, y1 = y0.numpy(), y1.numpy()
    dphi_start = ori_diff(angle_deg(y1[:, 0]), angle_deg(y0[:, 0]))
    dphi_end = ori_diff(angle_deg(y1[:, -1]), angle_deg(y0[:, -1]))
    damp_start = np.linalg.norm(y1[:, 0], axis=1) - np.linalg.norm(y0[:, 0], axis=1)
    damp_end = np.linalg.norm(y1[:, -1], axis=1) - np.linalg.norm(y0[:, -1], axis=1)
    ok = np.abs(damp_start) > 0.01 * np.linalg.norm(y0[:, 0], axis=1)            # kick changed the amplitude
    rec = 1.0 - np.abs(damp_end[ok]) / np.abs(damp_start[ok])
    return dict(phase_disp_deg=float(np.median(np.abs(dphi_start))),
                phase_drift_deg=float(np.median(np.abs(ori_diff(dphi_end, dphi_start)))),
                radial_recovery=float(np.median(rec)) if ok.any() else np.nan,
                n_amp_changed=int(ok.sum()))


def perturbation(dyn, s_end, S, c, cfg=DYN_CONFIG):
    g = torch.Generator().manual_seed(cfg["noise_seed"] + 1)
    d = torch.randn(s_end.shape, generator=g, dtype=s_end.dtype)
    rand = kick_response(dyn, s_end, s_end + cfg["kick_rel"] * S * d / d.norm(dim=1, keepdim=True), cfg)
    radial = kick_response(dyn, s_end, c + cfg["radial_scale"] * (s_end - c), cfg)
    return dict(random=rand, radial=radial)


# ------------------------------------------------------------------------------------------------
# All three + outcome rule
# ------------------------------------------------------------------------------------------------
def run_all(dyn, cfg=DYN_CONFIG, sigma_noise=0.0):
    trials, s_end, rates, S, c = end_states(dyn, cfg)
    out = dict(S=S, persist=persistence(dyn, s_end, trials, cfg),
               bump=bump_profile(dyn, s_end, rates, trials, cfg),
               perturb=perturbation(dyn, s_end, S, c, cfg))
    if sigma_noise > 0:
        out["persist_noisy"] = persistence(dyn, s_end, trials, cfg, sigma=sigma_noise)
    b = out["bump"]
    out["persistent"] = out["persist"]["drift_deg"] < cfg["persist_max_deg"]
    out["bump_pass"] = bool(b["n_peaks"] == 1 and b["frac1"] > cfg["bump_min_frac1"])
    return out


def outcome(is_ring, res, cfg=DYN_CONFIG):
    """A / B-or-C / other. B vs C is decided later by the drive manipulation (kernel shift)."""
    if is_ring:
        return "B/C" if res["persistent"] else "other"
    rec = res["perturb"]["radial"]["radial_recovery"]
    if res["persistent"] and np.isfinite(rec) and rec < cfg["recovery_max_for_A"]:
        return "A"
    return "other"


def describe(name, r):
    p, b, pr, pq = r["persist"], r["bump"], r["perturb"]["random"], r["perturb"]["radial"]
    lines = [f"{name}:",
             f"    3 persistence: drift {p['drift_deg']:.2f} deg / 1 s, amp ratio {p['amp_ratio']:.2f}, "
             f"corr(amp, resultant) start {p['r_amp_resultant_start']:+.2f} -> end {p['r_amp_resultant_end']:+.2f}"
             f"  -> persistent={r['persistent']}"]
    if "persist_noisy" in r:
        lines.append(f"      with noise: drift {r['persist_noisy']['drift_deg']:.2f} deg, amp ratio {r['persist_noisy']['amp_ratio']:.2f}")
    lines += [f"    4 bump: {b['n_tuned']} tuned units, {b['n_peaks']} peak(s), mode-1 frac {b['frac1']:.3f}, "
              f"higher-mode frac {b['higher_mode_frac']:.3f}  -> pass={r['bump_pass']}",
              f"    5 random kick: phase disp {pr['phase_disp_deg']:.2f} deg, phase drift {pr['phase_drift_deg']:.2f} deg, "
              f"radial recovery {pr['radial_recovery']:+.2f}",
              f"      radial push: phase disp {pq['phase_disp_deg']:.2f} deg, phase drift {pq['phase_drift_deg']:.2f} deg, "
              f"radial recovery {pq['radial_recovery']:+.2f}"]
    return "\n".join(lines)


def _self_test():
    from src.ring_network import RingNetwork, EQUIV_DRIVES

    # Negative control: a perfect linear plane integrator embedded in 4-D (2 extra decaying dims).
    # It holds angle AND amplitude: radial recovery must be ~0, drift ~0.
    class Plane:
        dtype, alpha, n_sub = torch.float64, 0.5, 1
        A = torch.diag(torch.tensor([0.0, 0.0, -1.0, -1.0], dtype=torch.float64))
        def F(self, s, u=None): return s @ self.A.T
        def readout(self, s): return s[:, :2]
    pl = Plane()
    g = torch.Generator().manual_seed(0)
    ang = 2 * np.pi * torch.rand(200, generator=g, dtype=torch.float64)
    amp = 0.3 + torch.rand(200, generator=g, dtype=torch.float64)
    s_end = torch.stack([amp * torch.cos(ang), amp * torch.sin(ang), 0 * amp, 0 * amp], 1)
    S = (s_end - s_end.mean(0)).norm(dim=1).median().item()
    pp = perturbation(pl, s_end, S, torch.zeros(4, dtype=torch.float64))        # no-evidence state = origin
    y, _ = simulate(pl, s_end, 1000.0)
    assert (y[:, -1] - y[:, 0]).abs().max().item() < 1e-12                               # nothing moves
    assert abs(pp["radial"]["radial_recovery"]) < 1e-6, pp                        # keeps the pushed amplitude
    assert pp["radial"]["phase_disp_deg"] < 1e-6                                  # radial push: no angle change
    print(f"plane (negative control): radial recovery {pp['radial']['radial_recovery']:+.3f}, "
          f"random-kick recovery {pp['random']['radial_recovery']:+.3f}, phase drift {pp['random']['phase_drift_deg']:.3f} deg")

    # Positive control: hand-built ring. Expected: persistent, bump passes with higher modes,
    # the radial push is pulled back (recovery > 0.5), the angle does not move.
    for name, I0 in [("~uniform", EQUIV_DRIVES["~uniform"]), ("primacy", EQUIV_DRIVES["primacy"])]:
        r = run_all(RingDynamics(RingNetwork(I0)))
        print(describe(f"ring I0 {I0:+.3f} ({name})", r))
        assert r["persistent"] and r["persist"]["drift_deg"] < 1.0, r["persist"]
        assert r["bump_pass"] and r["bump"]["higher_mode_frac"] > 0.02, r["bump"]
        assert r["perturb"]["radial"]["radial_recovery"] > 0.5, r["perturb"]
        assert r["perturb"]["radial"]["phase_drift_deg"] < 1.0
        assert outcome(True, r) == "B/C"

    # Quantitative check against the fixed-point eigenvalues (fixed_points.py: lambda_2 = -0.0069 and
    # -0.054 per tau): let the ring settle ONTO the ring (30 s), then push 2 % radially. In this linear
    # regime the recovered fraction after 1 s (= 50 tau) must be 1 - exp(50 lambda_2) = 0.29 and 0.93.
    # (End-of-stimulus states lie OFF the ring, where the cubic term pulls back faster: hence the
    # larger recoveries printed above.)
    lin = {}
    for name, I0, lam2 in [("~uniform", EQUIV_DRIVES["~uniform"], -0.0069), ("primacy", EQUIV_DRIVES["primacy"], -0.054)]:
        dyn = RingDynamics(RingNetwork(I0))
        cfg = dict(DYN_CONFIG, n_trials=16)
        _, s_end, _, _, c = end_states(dyn, cfg)
        _, s_ring = simulate(dyn, s_end, 30000.0)
        lin[name] = (kick_response(dyn, s_ring, c + 1.02 * (s_ring - c), cfg)["radial_recovery"], 1 - np.exp(50 * lam2))
        assert abs(lin[name][0] - lin[name][1]) < 0.05, lin
    print("dynamics_tests.py: all checks passed")
    print("  small radial push from the settled ring, recovery after 1 s (measured vs theory from lambda_2): "
          + ", ".join(f"{k} {m:.3f} vs {t:.3f}" for k, (m, t) in lin.items()))


if __name__ == "__main__":
    _self_test()

"""Population analysis of trained RNNs: PCA, and decoded phase/amplitude over time.

Method (PROJECT_PLAN section 5, "Representation"):
  1. Preferred angle per unit: on FIT trials, regress each unit's rate at stimulus end on
     (1, cos phi, sin phi), phi = doubled target angle. phi_i = atan2(c_i, b_i), depth_i = sqrt(b_i^2 + c_i^2).
  2. Population vector on held-out TEST trials, at every time step:
        Z(t) ~ sum_i [r_i(t) - <r_i(t)>_trials] * exp(i phi_i)
     (the first Fourier mode of activity sorted by preferred angle), debiased with a 2x2 matrix
     because preferred angles are not perfectly evenly spread (see population_vector). Small,
     justified refinement of the plan's method; with even preferences it is identical.
     Decoded phase psi(t) = angle(Z) (halved -> orientation), decoded amplitude R(t) = |Z|.
     Subtracting the trial-mean at each time removes untuned (angle-independent) activity.
  3. PCA of rates pooled over trials and time.

Hint for outcome A vs B (not a verdict): a linear integrator's R grows ~linearly with time and
with the resultant length; the 2022 bump model's R grows and then saturates.

Usage (from the repo root):
    python -m src.population                                     # self-test (synthetic population)
    python -m src.population --runs "runs/sigma0.1_seed*.pt"     # analyse trained networks -> fig03
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.task import TASK_CONFIG, make_trials, ori_diff_deg, vec_to_ori
from src.pvi import pvi_from_inputs
from src.rnn import estimate_vec, trials_to_torch

POP_CONFIG = dict(
    n_fit=1000,          # trials used to fit preferred angles
    n_test=1000,         # held-out trials for decoding
    fit_seed=1001,
    test_seed=1002,
    n_pcs=10,
    fig_dir="figures",
)
STIM_END = TASK_CONFIG["n_frames"] * int(TASK_CONFIG["frame_ms"] / TASK_CONFIG["dt_ms"]) - 1   # index 199


@torch.no_grad()
def rnn_rates(model, trials, sigma_eval=0.0):
    """Firing rates (n_trials, T, N) and the network's final estimate (deg)."""
    u, _, mask = trials_to_torch(trials)
    out = model(u, sigma=sigma_eval, noise_gen=torch.Generator().manual_seed(0))
    est = vec_to_ori(estimate_vec(out["y"], mask).numpy())
    return out["r"].numpy(), est


def fit_tuning(rates_ref, target_deg):
    """Cosine tuning of every unit to the doubled target angle.

    Args:
        rates_ref: (n_trials, N) rates at one reference time.
        target_deg: (n_trials,) target orientations.
    Returns:
        pref (N,) preferred doubled angle in radians, depth (N,) tuning depth, r2 (N,) variance explained.
    """
    phi = np.deg2rad(2.0 * target_deg)
    X = np.column_stack([np.ones_like(phi), np.cos(phi), np.sin(phi)])       # (n_trials, 3)
    coef, *_ = np.linalg.lstsq(X, rates_ref, rcond=None)                      # (3, N)
    pred = X @ coef
    ss_res = ((rates_ref - pred) ** 2).sum(0)
    ss_tot = ((rates_ref - rates_ref.mean(0)) ** 2).sum(0) + 1e-12
    return np.arctan2(coef[2], coef[1]), np.hypot(coef[1], coef[2]), 1.0 - ss_res / ss_tot


def population_vector(rates, pref, depth):
    """Debiased population vector Z(t) for every trial and time. rates: (n_trials, T, N) -> complex (n_trials, T).

    Plain population vector v = sum_i c_i u_i (c_i = centered rate, u_i = (cos phi_i, sin phi_i)) is biased
    when preferred angles are not evenly spread. For cosine tuning c_i = d_i cos(psi - phi_i) one gets
    v = M (cos psi, sin psi) with M = sum_i d_i u_i u_i^T (2x2), so we return M^{-1} v. With evenly spread
    preferences M = (sum d / 2) I, i.e. this is the plain first Fourier mode up to a constant.
    """
    centered = rates - rates.mean(axis=0, keepdims=True)                       # remove untuned part per time
    U = np.stack([np.cos(pref), np.sin(pref)], axis=1)                         # (N, 2)
    M = (U * depth[:, None]).T @ U                                             # (2, 2)
    v = centered @ U                                                           # (n_trials, T, 2)
    z = v @ np.linalg.inv(M).T
    return z[..., 0] + 1j * z[..., 1]


def pca_variance(rates, n_pcs=POP_CONFIG["n_pcs"]):
    """Fraction of variance explained by each of the first n_pcs PCs (rates pooled over trials, time)."""
    X = rates.reshape(-1, rates.shape[-1])
    X = X - X.mean(0)
    s = np.linalg.svd(X, compute_uv=False)
    var = s ** 2 / (s ** 2).sum()
    return var[:n_pcs]


def pca_project(rates, k=2):
    """Project rates onto their first k PCs -> (n_trials, T, k)."""
    X = rates.reshape(-1, rates.shape[-1])
    mu = X.mean(0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return ((rates - mu) @ Vt[:k].T)


def analyse(model, cfg=POP_CONFIG):
    """Full population analysis of one network (noise-free evaluation)."""
    fit = make_trials(cfg["n_fit"], rng=np.random.default_rng(cfg["fit_seed"]))
    test = make_trials(cfg["n_test"], rng=np.random.default_rng(cfg["test_seed"]))
    r_fit, _ = rnn_rates(model, fit)
    r_test, est = rnn_rates(model, test)

    pref, depth, r2 = fit_tuning(r_fit[:, STIM_END], fit["target_deg"])
    Z = population_vector(r_test, pref, depth)
    psi_deg = np.rad2deg(np.angle(Z)) / 2.0                                    # decoded orientation over time
    R = np.abs(Z)
    end = -1                                                                   # last step of response window
    return dict(
        pref=pref, depth=depth, r2=r2,
        R=R, psi_deg=psi_deg, mean_rate=r_test.mean(-1),
        decode_err_target=ori_diff_deg(psi_deg[:, STIM_END], test["target_deg"]),
        decode_err_output=ori_diff_deg(psi_deg[:, end], est),
        resultant=test["resultant"], target_deg=test["target_deg"], frames_deg=test["frames_deg"],
        inputs=test["inputs"],
        pca_var=pca_variance(r_test, cfg["n_pcs"]),
        pcs=pca_project(r_test, 2),
        rates_end=r_test[:, STIM_END],
    )


def amplitude_vs_resultant(res, t_idx=STIM_END):
    """Linear fit R = a + b * resultant at time t_idx. Returns slope, intercept, r2 of the fit."""
    x, y = res["resultant"], res["R"][:, t_idx]
    b, a = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - (a + b * x)) ** 2) / np.sum((y - y.mean()) ** 2)
    return b, a, r2


def plot_population(res, title, out_path):
    """Figure: PCA spectrum, PC1-PC2 trajectories, R(t) by evidence strength, R vs resultant, sorted activity."""
    t_ms = np.arange(res["R"].shape[1]) * TASK_CONFIG["dt_ms"]
    fig, ax = plt.subplots(1, 5, figsize=(22, 4))

    ax[0].bar(np.arange(1, len(res["pca_var"]) + 1), res["pca_var"])          # (a) PCA spectrum
    ax[0].set(xlabel="PC", ylabel="fraction of variance", title=f"PCA (top 2: {res['pca_var'][:2].sum():.0%})")

    cmap = plt.get_cmap("hsv")                                                 # (b) trajectories, color = target
    for k in range(0, 200, 4):
        c = cmap((res["target_deg"][k] + 90) / 180)
        ax[1].plot(res["pcs"][k, :, 0], res["pcs"][k, :, 1], color=c, lw=0.6, alpha=0.6)
        ax[1].plot(res["pcs"][k, STIM_END, 0], res["pcs"][k, STIM_END, 1], "o", color=c, ms=3)
    ax[1].set(xlabel="PC1", ylabel="PC2", title="Trajectories (color = target, dot = stim end)")
    ax[1].set_aspect("equal", "datalim")

    bins = np.quantile(res["resultant"], [0, 1 / 3, 2 / 3, 1])                 # (c) R(t) by evidence strength
    for j, lab in enumerate(["low", "mid", "high"]):
        sel = (res["resultant"] >= bins[j]) & (res["resultant"] <= bins[j + 1])
        ax[2].plot(t_ms, res["R"][sel].mean(0), label=f"{lab} resultant")
    for x in np.arange(0, 2001, 250):
        ax[2].axvline(x, color="0.85", lw=0.5, zorder=0)
    ax[2].set(xlabel="time (ms)", ylabel="decoded amplitude R", title="Amplitude over time")
    ax[2].legend(fontsize=8)

    b, a, r2 = amplitude_vs_resultant(res)                                     # (d) R at stim end vs resultant
    ax[3].scatter(res["resultant"], res["R"][:, STIM_END], s=3, alpha=0.4)
    xs = np.linspace(res["resultant"].min(), res["resultant"].max(), 10)
    ax[3].plot(xs, a + b * xs, "k--", lw=1, label=f"linear fit, R^2 = {r2:.2f}")
    ax[3].set(xlabel="resultant length", ylabel="R at stimulus end", title="Amplitude codes evidence strength?")
    ax[3].legend(fontsize=8)

    order = np.argsort(res["pref"])                                            # (e) activity sorted by pref
    rel = np.angle(np.exp(1j * (res["pref"][order][None, :] - np.deg2rad(2 * res["target_deg"])[:, None])))
    act = res["rates_end"][:, order] - res["rates_end"].mean(0)[order]
    edges = np.linspace(-np.pi, np.pi, 19)
    prof = [act[(rel >= lo) & (rel < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])]
    ax[4].plot(np.rad2deg(0.5 * (edges[1:] + edges[:-1])), prof, "o-")
    ax[4].axhline(0, color="k", lw=0.5)
    ax[4].set(xlabel="preferred angle - target (doubled, deg)", ylabel="rate - mean rate",
              title="Population profile at stim end")

    fig.suptitle(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"saved {out_path}")


FRAME_ENDS = [int((f + 1) * TASK_CONFIG["frame_ms"] / TASK_CONFIG["dt_ms"]) - 1 for f in range(TASK_CONFIG["n_frames"])]


def reference_growth(cfg=POP_CONFIG):
    """Mean amplitude at the end of each frame, normalized to frame 8, for the PVI and the ring model.

    Uses the same held-out trials as analyse(). Ring model: true amplitude R(t) with noise, at the
    three drives of Week 1 (recency / ~uniform / primacy).
    """
    from src.ring_model import simulate_ring
    test = make_trials(cfg["n_test"], rng=np.random.default_rng(cfg["test_seed"]))
    Z = np.linalg.norm(pvi_from_inputs(test["inputs"]), axis=-1).mean(0)[FRAME_ENDS]
    curves = {"PVI": Z / Z[-1]}
    phi = np.deg2rad(2 * test["frames_deg"])
    for I0, lab in [(0.02, "recency"), (0.05, "~uniform"), (0.08, "primacy")]:
        o = simulate_ring(phi, I0)
        m = o["R"].mean(0)[[(f + 1) * 25 for f in range(8)]]                   # ring saves every 10 ms, index 0 = t0
        curves[f"ring model, I0 = {I0} ({lab})"] = m / m[-1]
    return curves


def positive_control(cfg=POP_CONFIG):
    """Run the SAME pipeline (tuning fit, debiased population vector) on the hand-built neural ring.

    Returns {label: (normalized growth curve, summary dict)} at the three noise-equivalent drives.
    """
    from src.ring_network import RingNetwork, EQUIV_DRIVES
    out = {}
    for lab, I0 in EQUIV_DRIVES.items():
        res = analyse(RingNetwork(I0), cfg)
        g = res["R"].mean(0)[FRAME_ENDS]
        out[f"neural ring, decoded ({lab})"] = (g / g[-1], dict(
            ratio=g[7] / g[3], pc2=res["pca_var"][:2].sum(),
            dec=np.sqrt(np.mean(res["decode_err_target"] ** 2))))
    return out


def plot_growth(rnn_curves, ref_curves, out_path, control=None):
    """Amplitude growth across frames: RNNs (each seed + mean) vs PVI vs ring model."""
    frames = np.arange(1, 9)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for c in rnn_curves:
        ax.plot(frames, c, color="C0", lw=0.5, alpha=0.3)
    ax.plot(frames, np.mean(rnn_curves, 0), "o-", color="C0", lw=2.5, label=f"trained RNNs (n = {len(rnn_curves)}, decoded R)")
    ax.plot(frames, ref_curves["PVI"], "k--", lw=2, label="PVI (linear integrator)")
    for (lab, c), col in zip([kv for kv in ref_curves.items() if kv[0] != "PVI"], ["C3", "C2", "C1"]):
        ax.plot(frames, c, "s-", color=col, lw=1.2, ms=3, label=lab)
    for (lab, (c, _)), col in zip((control or {}).items(), ["C3", "C2", "C1"]):
        ax.plot(frames, c, ":", color=col, lw=2, label=lab)
    ax.set(xlabel="frame", ylabel="mean amplitude (normalized to frame 8)",
           title="Does the amplitude saturate?", ylim=(0, 1.05))
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def _synthetic_rates(trials, n_units=128, gain=0.004, seed=0):
    """A fake population that is a linear vector integrator by construction (ground truth for the test)."""
    rng = np.random.default_rng(seed)
    pref = rng.uniform(-np.pi, np.pi, n_units)
    Z = pvi_from_inputs(trials["inputs"])                                       # (n, T, 2), units: ms
    drive = gain * (Z[..., :1] * np.cos(pref) + Z[..., 1:] * np.sin(pref))      # (n, T, N)
    return np.logaddexp(0.0, 1.0 + drive), Z                                    # softplus


def _self_test():
    fit = make_trials(1000, rng=np.random.default_rng(1))
    test = make_trials(1000, rng=np.random.default_rng(2))
    r_fit, _ = _synthetic_rates(fit)
    r_test, Z_true = _synthetic_rates(test)

    pref, depth, r2 = fit_tuning(r_fit[:, STIM_END], fit["target_deg"])
    Z = population_vector(r_test, pref, depth)
    psi = np.rad2deg(np.angle(Z[:, STIM_END])) / 2.0
    psi_true = vec_to_ori(Z_true[:, STIM_END])

    # 1) Decoded phase recovers the integrator's angle (= the target, since the PVI is exact).
    err = np.abs(ori_diff_deg(psi, psi_true))
    assert np.sqrt(np.mean(err ** 2)) < 1.0, err.mean()

    # 2) Decoded amplitude tracks the true accumulated length |Z| (nearly linear for this population).
    corr = np.corrcoef(np.abs(Z[:, STIM_END]), np.linalg.norm(Z_true[:, STIM_END], axis=-1))[0, 1]
    assert corr > 0.95, corr

    # 3) Amplitude grows over the stimulus for a linear integrator (mean R at frame 8 >> frame 1).
    R = np.abs(Z)
    assert R[:, STIM_END].mean() > 4 * R[:, 24].mean()

    # 4) PCA: ~2-D (cos, sin of the accumulated vector) plus one small extra dimension, because softplus
    #    is convex: a longer vector raises the mean rate (~|Z|^2). So: top 2 > 80%, top 3 > 90%.
    v = pca_variance(r_test)
    assert v[:2].sum() > 0.8 and v[:3].sum() > 0.9, v[:3]

    print("population.py: all checks passed (synthetic linear-integrator population)")
    print(f"  decoded phase RMSE vs true angle: {np.sqrt(np.mean(err ** 2)):.2f} deg")
    print(f"  corr(decoded R, true |Z|) = {corr:.3f};  mean R frame 1 -> 8: "
          f"{R[:, 24].mean():.3f} -> {R[:, STIM_END].mean():.3f}")
    print(f"  PCA top 2 = {v[:2].sum():.1%};  median tuning R^2 = {np.median(r2):.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=str, default=None, help="glob of checkpoints; omit to run the self-test")
    p.add_argument("--max_figs", type=int, default=3, help="per-network figures to save")
    args = p.parse_args()
    if args.runs is None:
        _self_test()
    else:
        from src.train import load_run
        paths = sorted(glob.glob(args.runs), key=lambda s: int(s.split("seed")[-1].split(".")[0]))
        assert paths, f"no checkpoints match {args.runs}"
        rows, curves = [], []
        for k, path in enumerate(paths):
            model, ckpt = load_run(path)
            res = analyse(model)
            b, a, r2_fit = amplitude_vs_resultant(res)
            growth = res["R"].mean(0)[FRAME_ENDS]                                # mean R at the end of each frame
            curves.append(growth / growth[-1])
            row = dict(seed=ckpt["seed"], pc2=res["pca_var"][:2].sum(), pc5=res["pca_var"][:5].sum(),
                       tuned=np.mean(res["r2"] > 0.5),
                       dec_target=np.sqrt(np.mean(res["decode_err_target"] ** 2)),
                       dec_output=np.sqrt(np.mean(res["decode_err_output"] ** 2)),
                       R_slope=b, R_fit_r2=r2_fit, R_ratio_8_over_4=growth[7] / growth[3])
            rows.append(row)
            print(f"seed {row['seed']:2d}  PCA top2 {row['pc2']:.0%} top5 {row['pc5']:.0%} | "
                  f"tuned units (R^2>0.5) {row['tuned']:.0%} | decoded phase RMSE vs target {row['dec_target']:.2f} deg, "
                  f"vs output {row['dec_output']:.2f} deg | R vs resultant: slope {b:.2f}, R^2 {r2_fit:.2f} | "
                  f"R(frame 8)/R(frame 4) {row['R_ratio_8_over_4']:.2f}", flush=True)
            if k < args.max_figs:
                steps = ckpt["train_config"]["n_steps"]
                plot_population(res, f"sigma_train {ckpt['sigma']:g}, {steps} steps, seed {ckpt['seed']}",
                                os.path.join(POP_CONFIG["fig_dir"],
                                             f"fig03_population_sigma{ckpt['sigma']:g}_steps{steps}_seed{ckpt['seed']}.png"))
        keys = ["pc2", "pc5", "tuned", "dec_target", "dec_output", "R_fit_r2", "R_ratio_8_over_4"]
        print(f"\nSummary over {len(rows)} networks (mean +/- SD):")
        for key in keys:
            v = np.array([r[key] for r in rows])
            print(f"  {key:18s} {v.mean():.3f} +/- {v.std():.3f}")
        ref = reference_growth()
        print("  Reference R(frame 8)/R(frame 4): " +
              ", ".join(f"{k} {1 / v[3]:.2f}" for k, v in ref.items()))
        ck = load_run(paths[0])[1]                     # file name includes sigma AND training length
        tag = f"sigma{ck['sigma']:g}_steps{ck['train_config']['n_steps']}_n{len(curves)}"
        ctrl = positive_control()
        print("  Positive control (same pipeline on the neural ring):")
        for lab, (_, d) in ctrl.items():
            print(f"    {lab}: R(8)/R(4) {d['ratio']:.2f}, PCA top2 {d['pc2']:.0%}, decoded phase RMSE {d['dec']:.2f} deg")
        plot_growth(curves, ref, os.path.join(POP_CONFIG["fig_dir"], f"fig03_amplitude_growth_{tag}.png"), ctrl)

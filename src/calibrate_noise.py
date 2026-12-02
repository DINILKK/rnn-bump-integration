"""Choose the "mid" and "high" training-noise levels for the Week 3 noise sweep.

Rule (fixed BEFORE looking at the numbers, see PROJECT_PLAN section 4 "Conditions"):
    Evaluate the 20 trained sigma=0.1 networks at increasing evaluation noise sigma_eval.
    mid  = sigma_eval where their MEDIAN orientation RMSE reaches  5 deg
           (~ the reference ring model's best error, 4.5 deg: noise matters at the 2022 model's scale)
    high = sigma_eval where it reaches 15 deg
           (noise dominates, but the task stays clearly solvable; constant guess = ~52 deg)
    Crossings are interpolated linearly in (log sigma, log RMSE), then rounded to 2 significant digits.

These networks were NOT trained at those noise levels, so networks trained there will do better;
the rule only places the levels on a task-relevant scale.

Second, model-independent description of each level: sigma / s_sig, where s_sig is the median
(over units) across-trial SD of the state x at the end of the stimulus (noise-free). The injected
noise has stationary SD ~1.03 * sigma in x (see rnn.py self-test), so sigma / s_sig ~ noise-to-signal.

Usage (from the repo root, takes a few minutes on CPU):
    python -m src.calibrate_noise
    python -m src.calibrate_noise --runs "runs/steps5000/sigma0.1_seed*.pt"     # robustness check
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.task import make_trials, ori_diff_deg
from src.rnn import trials_to_torch
from src.train import load_run
from src.evaluate import EVAL_CONFIG, constant_guess_rmse, rnn_estimates_deg

CALIB_CONFIG = dict(
    sigma_grid=[0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0],   # 5-10 added: 15 deg not reached by 3
    mid_err_deg=5.0,
    high_err_deg=15.0,
    ring_best_err_deg=4.5,      # reference ring model, Week 1 (drawn on the figure only)
)


def rmse_deg(est_deg, target_deg):
    return float(np.sqrt(np.mean(ori_diff_deg(est_deg, target_deg) ** 2)))


@torch.no_grad()
def signal_spread(model, trials):
    """Median over units of the across-trial SD of x at the last stimulus step (noise-free)."""
    u, _, mask = trials_to_torch(trials)
    last_stim = int(np.argmax(trials["response_mask"])) - 1        # index 199 for the default task
    x = model(u[:1000], sigma=0.0)["x"][:, last_stim]              # (1000, N)
    return float(x.std(dim=0).median())


def crossing(sigmas, errs, thr):
    """First sigma where errs crosses thr, interpolated in (log sigma, log err). nan if never."""
    for i in range(len(sigmas) - 1):
        s0, s1, e0, e1 = sigmas[i], sigmas[i + 1], errs[i], errs[i + 1]
        if e0 < thr <= e1:
            if s0 == 0:                                            # cannot take log(0): linear in sigma
                return s0 + (thr - e0) / (e1 - e0) * (s1 - s0)
            f = (np.log(thr) - np.log(e0)) / (np.log(e1) - np.log(e0))
            return float(np.exp(np.log(s0) + f * (np.log(s1) - np.log(s0))))
    return float("nan")


def round_sig(x, digits=2):
    return float(f"{x:.{digits}g}") if np.isfinite(x) else x


def main(run_glob, cfg=CALIB_CONFIG):
    paths = sorted(glob.glob(run_glob), key=lambda p: int(p.split("seed")[-1].split(".")[0]))
    assert paths, f"no runs match {run_glob}"
    trials = make_trials(EVAL_CONFIG["n_trials"], rng=np.random.default_rng(EVAL_CONFIG["trial_seed"]))
    sig = np.array(cfg["sigma_grid"])
    errs = np.zeros((len(paths), len(sig)))                        # (n_nets, n_sigma)
    spreads = np.zeros(len(paths))

    for i, p in enumerate(paths):
        model, ckpt = load_run(p)
        steps = ckpt["train_config"]["n_steps"]
        spreads[i] = signal_spread(model, trials)
        for j, s in enumerate(sig):
            errs[i, j] = rmse_deg(rnn_estimates_deg(model, trials, s), trials["target_deg"])
        print(f"  seed {ckpt['seed']:2d}: s_sig {spreads[i]:.3f}  RMSE " +
              " ".join(f"{e:5.1f}" for e in errs[i]), flush=True)

    med = np.median(errs, axis=0)
    q25, q75 = np.percentile(errs, [25, 75], axis=0)
    s_sig = float(np.median(spreads))
    base = constant_guess_rmse(trials["target_deg"])

    # --- Sanity checks -------------------------------------------------------------------------
    assert np.all(errs[:, 0] < cfg["mid_err_deg"]), "some network is already bad without noise"
    # Median error should not DROP with more noise (small tolerance for finite-sample wiggle).
    assert np.all(np.diff(med) > -0.1), f"median RMSE not monotonic: {med}"

    mid_raw = crossing(sig, med, cfg["mid_err_deg"])
    high_raw = crossing(sig, med, cfg["high_err_deg"])
    mid, high = round_sig(mid_raw), round_sig(high_raw)

    print(f"\n{len(paths)} networks ({run_glob}, {steps} steps), {EVAL_CONFIG['n_trials']} held-out trials")
    print(f"constant-guess RMSE: {base:.1f} deg")
    print(f"signal spread s_sig (median over nets): {s_sig:.3f}  (range {spreads.min():.3f}-{spreads.max():.3f})")
    print(f"{'sigma_eval':>10} {'mean':>6} {'sd':>5} {'median':>7} {'IQR':>13} {'sigma/s_sig':>11}")
    for j, s in enumerate(sig):
        print(f"{s:10.2f} {errs[:, j].mean():6.2f} {errs[:, j].std():5.2f} {med[j]:7.2f} "
              f"  [{q25[j]:5.2f},{q75[j]:5.2f}] {s / s_sig:11.2f}")
    print(f"\nCHECK: sigma 0 / 0.1 rows should match the logged 10k values 0.68 +/- 0.40 / 0.75 +/- 0.38 (mean +/- sd).")
    for name, raw, val, thr in (("mid", mid_raw, mid, cfg["mid_err_deg"]), ("high", high_raw, high, cfg["high_err_deg"])):
        if np.isfinite(raw):
            print(f"PROPOSED {name:4s} = {val:g}   (crossing {thr:g} deg at sigma {raw:.3f}; sigma/s_sig = {val / s_sig:.2f})")
        else:
            print(f"WARNING: median RMSE never reaches {thr:g} deg on this grid -> extend sigma_grid.")

    # --- Figure --------------------------------------------------------------------------------
    os.makedirs(EVAL_CONFIG["fig_dir"], exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    xs = np.where(sig == 0, sig[1] / 2, sig)                       # put sigma=0 on the log axis
    for e in errs:
        ax.plot(xs, e, color="0.8", lw=0.8, zorder=1)
    ax.plot(xs, med, "o-", color="k", lw=2, label="median of 20 nets", zorder=3)
    ax.fill_between(xs, q25, q75, color="0.5", alpha=0.3, lw=0, label="IQR", zorder=2)
    ax.axhline(base, ls=":", color="tab:red", label=f"constant guess ({base:.0f}°)")
    ax.axhline(cfg["ring_best_err_deg"], ls="--", color="tab:blue", label="ring model best (4.5°)")
    for val, lab in ((0.1, "low (trained)"), (mid, "mid"), (high, "high")):
        if np.isfinite(val):
            ax.axvline(val, color="tab:green", lw=1)
            ax.text(val, 0.02, f" {lab}\n σ={val:g}", transform=ax.get_xaxis_transform(),
                    color="tab:green", fontsize=8, va="bottom")          # y in axes fraction
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(xs); ax.set_xticklabels(["0"] + [f"{s:g}" for s in sig[1:]], fontsize=8)
    ax.set_xlabel("evaluation noise σ_eval (σ=0 plotted at left edge)")
    ax.set_ylabel("orientation RMSE (deg)")
    ax.set_title(f"Noise calibration: nets trained at σ=0.1, {steps} steps", fontsize=10)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    out = os.path.join(EVAL_CONFIG["fig_dir"], f"fig04_noise_calibration_sigma0.1_steps{steps}_n{len(paths)}.png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")
    return dict(sigma=sig, errs=errs, mid=mid, high=high, s_sig=s_sig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs/sigma0.1_seed*.pt")
    main(p.parse_args().runs)

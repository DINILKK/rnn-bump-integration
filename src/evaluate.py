"""Behaviour of trained RNNs: estimation error vs the PVI, and temporal weighting kernels.

The PVI (perfect vector integrator) gives exactly the target on noiseless inputs, so
"error vs PVI" = the RNN's estimation error relative to the optimal integrator.
Evaluation noise (sigma_eval) is kept separate from training noise, as the plan requires.

Usage (from the repo root):
    python -m src.evaluate --runs "runs/sigma0.1_seed0.pt"        # one network
    python -m src.evaluate --runs "runs/sigma0.1_seed*.pt"        # all seeds -> summary + figure
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")                     # save figures without a display
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.task import circular_mean_ori, make_trials, ori_diff_deg, vec_to_ori
from src.pvi import pvi_estimate_deg
from src.kernels import fit_kernel, pk_slope
from src.rnn import estimate_vec, trials_to_torch
from src.train import load_run

EVAL_CONFIG = dict(
    n_trials=4000,       # held-out trials for error and kernels
    trial_seed=999,      # different from every training stream (10000 + seed)
    noise_seed=123,
    chunk=1000,          # trials per forward pass (limits memory)
    fig_dir="figures",
)


@torch.no_grad()
def rnn_estimates_deg(model, trials, sigma_eval, cfg=EVAL_CONFIG):
    """Run the network on a trial dict -> orientation estimates (deg), shape (n_trials,)."""
    u, _, mask = trials_to_torch(trials)
    gen = torch.Generator().manual_seed(cfg["noise_seed"])
    est = []
    for i in range(0, u.shape[0], cfg["chunk"]):
        y = model(u[i:i + cfg["chunk"]], sigma=sigma_eval, noise_gen=gen)["y"]
        est.append(estimate_vec(y, mask).numpy())
    return vec_to_ori(np.concatenate(est))


def constant_guess_rmse(target_deg):
    """RMSE of the best fixed answer (the circular mean of all targets): the 'learned nothing' baseline.

    ~52 deg with random trial centers (uniform over 180 deg); ~10.5 deg with the old fixed center.
    """
    c = circular_mean_ori(target_deg)[0]
    return float(np.sqrt(np.mean(ori_diff_deg(c, target_deg) ** 2)))


def behaviour(model, sigma_eval, cfg=EVAL_CONFIG):
    """Error statistics and kernel for one network at one evaluation noise level."""
    trials = make_trials(cfg["n_trials"], rng=np.random.default_rng(cfg["trial_seed"]))
    # Sanity: PVI on these exact trials reproduces the target (checks trial/target alignment).
    pvi_err = ori_diff_deg(pvi_estimate_deg(trials["inputs"]), trials["target_deg"])
    assert np.abs(pvi_err).max() < 1e-8

    est = rnn_estimates_deg(model, trials, sigma_eval, cfg)
    err = ori_diff_deg(est, trials["target_deg"])
    beta = fit_kernel(trials["frames_deg"], est)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    const_rmse = constant_guess_rmse(trials["target_deg"])
    if rmse > 0.5 * const_rmse:
        print(f"  WARNING: RMSE {rmse:.1f} deg is close to the constant-guess baseline "
              f"{const_rmse:.1f} deg -> the network barely uses the frames; its kernel is not meaningful.")
    return dict(
        sigma_eval=sigma_eval,
        rmse_deg=rmse,
        const_rmse_deg=const_rmse,
        mae_deg=float(np.mean(np.abs(err))),
        bias_deg=float(np.mean(err)),
        pvi_rmse_deg=float(np.sqrt(np.mean(pvi_err ** 2))),
        kernel=beta,
        slope=float(pk_slope(beta)),
        err_deg=err,
        est_deg=est,
        target_deg=trials["target_deg"],
        resultant=trials["resultant"],
    )


def evaluate_runs(paths, cfg=EVAL_CONFIG):
    """Evaluate each run at sigma_eval = 0 and sigma_eval = sigma_train."""
    results = []
    for path in sorted(paths):
        model, ckpt = load_run(path)
        res = dict(path=path, seed=ckpt["seed"], sigma_train=ckpt["sigma"],
                   final_loss=float(np.mean(ckpt["history"]["losses"][-100:])),
                   plateau=float(ckpt["history"]["plateau"]), losses=ckpt["history"]["losses"])
        for name, s in [("clean", 0.0), ("noisy", ckpt["sigma"])]:
            res[name] = behaviour(model, s, cfg)
        results.append(res)
        print(f"seed {res['seed']:2d}  loss {res['final_loss']:.4f}  plateau {res['plateau']:+.3f}  | "
              f"const-guess {res['clean']['const_rmse_deg']:.1f} deg | "
              f"clean: RMSE {res['clean']['rmse_deg']:5.2f} deg, slope {res['clean']['slope']:+.3f}  | "
              f"noisy (sigma {res['sigma_train']:g}): RMSE {res['noisy']['rmse_deg']:5.2f} deg, "
              f"slope {res['noisy']['slope']:+.3f}", flush=True)
    return results


def plot_results(results, out_path):
    """Figure: loss curves, estimate vs target (first seed), kernels for all seeds, error by resultant."""
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    frames = np.arange(1, 9)

    for r in results:                                          # (a) training loss
        ax[0].plot(np.convolve(r["losses"], np.ones(50) / 50, mode="valid"), lw=0.8, alpha=0.7)
    ax[0].set(yscale="log", xlabel="training step", ylabel="loss (1 - cos)", title="Training loss (50-step avg)")

    r0 = results[0]["noisy"]                                   # (b) estimate vs target, first seed
    ax[1].scatter(r0["target_deg"], r0["est_deg"], s=2, alpha=0.3, label="RNN")
    ax[1].plot([-90, 90], [-90, 90], "k--", lw=1, label="PVI (= target)")
    ax[1].set(xlabel="target mean orientation (deg)", ylabel="estimate (deg)  [corners = wrap-around]",
              title=f"Seed {results[0]['seed']}, sigma_eval = {r0['sigma_eval']:g}")
    ax[1].legend(fontsize=8)

    for name, color in [("clean", "C0"), ("noisy", "C3")]:     # (c) kernels, all seeds
        K = np.array([r[name]["kernel"] for r in results])
        for k in K:
            ax[2].plot(frames, k, color=color, lw=0.6, alpha=0.3)
        lab = "sigma_eval = 0" if name == "clean" else f"sigma_eval = {results[0]['sigma_train']:g}"
        ax[2].plot(frames, K.mean(0), color=color, lw=2.5, label=f"{lab} (mean of {len(K)})")
    ax[2].axhline(1 / 8, color="k", ls="--", lw=1, label="PVI (flat)")
    ax[2].set(xlabel="frame", ylabel="weight (sum = 1)", title="Temporal weighting kernels",
              ylim=(0, 0.25))                                 # fixed scale: small wiggles must not look big
    ax[2].legend(fontsize=8)

    bins = np.linspace(0, 1, 11)                               # (d) error vs evidence strength
    for name, color in [("clean", "C0"), ("noisy", "C3")]:
        curves = []
        for r in results:
            idx = np.digitize(r[name]["resultant"], bins) - 1
            curves.append([np.sqrt(np.mean(r[name]["err_deg"][idx == b] ** 2)) if np.any(idx == b) else np.nan
                           for b in range(len(bins) - 1)])
        ax[3].plot(0.5 * (bins[1:] + bins[:-1]), np.nanmean(curves, 0), "o-", color=color, ms=3,
                   label="sigma_eval = 0" if name == "clean" else f"sigma_eval = {results[0]['sigma_train']:g}")
    ax[3].axhline(0, color="k", ls="--", lw=1, label="PVI")
    ax[3].set(xlabel="resultant length (evidence agreement)", ylabel="RMSE (deg)",
              title="Error vs evidence strength")
    ax[3].legend(fontsize=8)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"saved {out_path}")


def print_summary(results):
    """Mean +/- SD across seeds."""
    print(f"\nSummary over {len(results)} network(s), sigma_train = {results[0]['sigma_train']:g}:")
    for name in ["clean", "noisy"]:
        rm = np.array([r[name]["rmse_deg"] for r in results])
        sl = np.array([r[name]["slope"] for r in results])
        print(f"  {name:5s} (sigma_eval = {results[0][name]['sigma_eval']:g}): "
              f"RMSE {rm.mean():.2f} +/- {rm.std():.2f} deg   PK slope {sl.mean():+.3f} +/- {sl.std():.3f}   "
              f"(PVI RMSE {results[0][name]['pvi_rmse_deg']:.1e}; constant guess {results[0][name]['const_rmse_deg']:.1f} deg)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=str, default="runs/sigma0.1_seed*.pt", help="glob pattern of checkpoints")
    p.add_argument("--fig", type=str, default=None, help="output figure path")
    args = p.parse_args()
    paths = glob.glob(args.runs)
    assert paths, f"no checkpoints match {args.runs}"
    results = evaluate_runs(paths)
    print_summary(results)
    tag = f"sigma{results[0]['sigma_train']:g}_n{len(results)}"
    plot_results(results, args.fig or os.path.join(EVAL_CONFIG["fig_dir"], f"fig02_rnn_behaviour_{tag}.png"))

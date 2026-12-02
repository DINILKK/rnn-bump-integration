"""Behaviour across the noise sweep: RMSE and temporal weighting kernels per training-noise level.

For every LEARNED network (flag from runs/analysis/classify_{tag}.csv, written by src.classify), uses
src.evaluate.behaviour unchanged (4000 held-out trials, same seeds as Week 2) at
    sigma_eval = 0          ("clean")
    sigma_eval = sigma_train ("noisy", the network's own training noise)
PK slope sign (src.kernels): POSITIVE = recency (late frames weigh more), NEGATIVE = primacy.

Also links behaviour to dynamics: Spearman correlation, across networks, between the clean PK slope
and the amplitude ratio over a silent second (classify CSV). Theory for a linear integrator:
self-amplifying (ratio > 1) -> primacy (slope < 0); leaky (ratio < 1) -> recency (slope > 0).

Output: printed table, runs/analysis/noise_kernels_{tag}.csv, figures/fig06_noise_kernels_{tag}.png

Usage (from the repo root; a few seconds per network):
    python -m src.noise_kernels
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr, wilcoxon

from src.train import load_run, run_path
from src.evaluate import EVAL_CONFIG, behaviour
from src.ring_sweep import SWEEP_CONFIG, write_csv


def read_classify(tag):
    path = os.path.join(SWEEP_CONFIG["out_dir"], f"classify_{tag}.csv")
    assert os.path.exists(path), f"{path} missing: run src.classify first"
    num = lambda v: float(v) if v not in ("", None) else float("nan")
    out = []
    for r in csv.DictReader(open(path)):
        out.append({k: (v == "True" if k in ("learned", "ring", "persistent", "bump_pass") else
                        (v if k == "outcome" else num(v))) for k, v in r.items()})
    return out


def main(tag, run_dir):
    cls = read_classify(tag)
    rows = []
    for c in cls:
        if not c["learned"]:
            continue
        sig, seed = c["sigma"], int(c["seed"])
        model, ck = load_run(run_path(sig, seed, run_dir))
        row = dict(sigma=sig, seed=seed, outcome=c["outcome"], amp_ratio=c["amp_ratio"],
                   radial_recovery=c["radial_recovery"])
        for name, se in (("clean", 0.0), ("noisy", float(ck["sigma"]))):
            b = behaviour(model, se)
            row[f"rmse_{name}"], row[f"slope_{name}"] = b["rmse_deg"], b["slope"]
            for i, k in enumerate(b["kernel"]):
                row[f"k{i + 1}_{name}"] = float(k)
        rows.append(row)
        print(f"sigma {sig:g} seed {seed:2d}: clean RMSE {row['rmse_clean']:.2f} deg slope {row['slope_clean']:+.3f} | "
              f"noisy RMSE {row['rmse_noisy']:.2f} deg slope {row['slope_noisy']:+.3f}", flush=True)
    out = os.path.join(SWEEP_CONFIG["out_dir"], f"noise_kernels_{tag}.csv")
    write_csv(rows, out)
    print(f"saved {out}\n")

    sigmas = sorted({r["sigma"] for r in rows})
    print("PK slope: + = recency, - = primacy. Wilcoxon signed-rank test of slope = 0 (flat) per level.")
    print(f"{'sigma':>6} {'n':>3}  {'RMSE clean':>12} {'RMSE noisy':>12}   {'slope clean (mean +/- sd, p)':>32}   "
          f"{'slope noisy (mean +/- sd, p)':>32}")
    for sg in sigmas:
        g = [r for r in rows if r["sigma"] == sg]
        a = lambda k: np.array([r[k] for r in g])
        cells = []
        for name in ("clean", "noisy"):
            sl = a(f"slope_{name}")
            p = wilcoxon(sl).pvalue if len(sl) >= 6 and np.any(sl != 0) else np.nan
            cells.append(f"{sl.mean():+.4f} +/- {sl.std():.4f}, p={p:.2g}")
        print(f"{sg:6g} {len(g):3d}  {a('rmse_clean').mean():5.2f}+/-{a('rmse_clean').std():4.2f} "
              f"{a('rmse_noisy').mean():5.2f}+/-{a('rmse_noisy').std():4.2f}   {cells[0]:>32}   {cells[1]:>32}")
    amp = np.array([r["amp_ratio"] for r in rows])
    rho, p = spearmanr(amp, [r["slope_clean"] for r in rows])
    print(f"\nAcross {len(rows)} networks: Spearman(amplitude ratio over 1 s silent, clean PK slope) = {rho:+.2f} "
          f"(p = {p:.2g}). Linear-integrator theory predicts NEGATIVE (amplifying -> primacy).")
    print("Reference (Week 1 ring model, noisy drives): PK slope +0.30 recency / +0.04 uniform / -0.18 primacy.")

    # Figure
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    frames = np.arange(1, 9)
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(sigmas)))
    allK = np.array([[r[f"k{i}_{n}"] for i in range(1, 9)] for r in rows for n in ("clean", "noisy")])
    ylim = (min(0.09, allK.min() - 0.005), max(0.16, allK.max() + 0.005))   # widen only if data need it
    for j, name in enumerate(("clean", "noisy")):
        for sg, col in zip(sigmas, colors):
            K = np.array([[r[f"k{i}_{name}"] for i in range(1, 9)] for r in rows if r["sigma"] == sg])
            m, se = K.mean(0), K.std(0) / np.sqrt(len(K))
            ax[j].errorbar(frames, m, yerr=se, color=col, lw=2, capsize=2, label=f"σ_train = {sg:g} (n={len(K)})")
        ax[j].axhline(1 / 8, color="k", ls="--", lw=1, label="flat (PVI)")
        ax[j].set(xlabel="frame", ylabel="weight (sum = 1)", ylim=ylim,
                  title="Kernels, σ_eval = 0" if name == "clean" else "Kernels, σ_eval = σ_train")
    ax[0].legend(fontsize=7)
    for sg, col in zip(sigmas, colors):
        g = [r for r in rows if r["sigma"] == sg]
        ax[2].scatter([r["amp_ratio"] for r in g], [r["slope_clean"] for r in g], color=col, s=14, label=f"σ = {sg:g}")
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].axvline(1, color="k", lw=0.8, ls=":")
    ax[2].set(xlabel="amplitude ratio over 1 s without input", ylabel="PK slope (σ_eval = 0)",
              title=f"Slope vs self-amplification (ρ = {rho:+.2f})")
    ax[2].text(0.02, 0.02, "+ recency / − primacy", transform=ax[2].transAxes, fontsize=7)
    fig.tight_layout()
    os.makedirs(EVAL_CONFIG["fig_dir"], exist_ok=True)
    fp = os.path.join(EVAL_CONFIG["fig_dir"], f"fig06_noise_kernels_{tag}.png")
    fig.savefig(fp, dpi=150)
    print(f"saved {fp}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="steps10000")
    ap.add_argument("--run-dir", default="runs")
    a = ap.parse_args()
    main(a.tag, a.run_dir)

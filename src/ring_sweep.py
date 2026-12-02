"""Attractor criteria 1-2 (slow-point geometry + Jacobian) for every trained network.

Decisions fixed BEFORE running on the sweep (Dec 2, see PROJECT_PLAN section 5):
  - learned:  held-out RMSE at sigma_eval = 0 below 25 deg (half the constant-guess baseline, 52 deg).
              Networks that did not learn are reported and excluded from the dynamics analysis.
  - ring:     largest angular gap (decoded output angle) < 30 deg AND ring_fraction > 0.8,
              on slow points with v < 1e-3.
  - sensitivity: v_tol in {1e-4, 1e-3, 1e-2} x ring_fraction threshold in {0.6, 0.8, 0.9}.
  - ring_fraction is also reported as a continuous score for every network (histogram per noise level).

Output:
  runs/analysis/ring_sweep_{tag}.csv            one row per network
  figures/fig05_ring_fraction_{tag}.png         histogram of ring_fraction per noise level

Usage (from the repo root; ~30 s per network on CPU):
    python -m src.ring_sweep                                         # all 10k networks in runs/
    python -m src.ring_sweep --runs "runs/steps5000/sigma0.1_seed*.pt" --tag steps5000_sigma0.1
"""
import argparse
import csv
import glob
import os
import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.task import make_trials, ori_diff_deg
from src.train import load_run
from src.evaluate import constant_guess_rmse, rnn_estimates_deg
from src.fixed_points import FP_CONFIG, RNNDynamics, find_slow_points, summarize, TRIAL_TAU

SWEEP_CONFIG = dict(
    learned_max_rmse=25.0,          # deg; constant guess ~52 deg
    rmse_trials=1000,
    rmse_seed=3001,
    v_tols=(1e-4, 1e-3, 1e-2),
    v_main=1e-3,
    ring_thresholds=(0.6, 0.8, 0.9),
    ring_main=0.8,
    max_gap_deg=30.0,
    out_dir=os.path.join("runs", "analysis"),
    fig_dir="figures",
)


def is_ring(row, v_tol, thr, cfg=SWEEP_CONFIG):
    gap, rf = row[f"max_gap@{v_tol:g}"], row[f"ring_fraction@{v_tol:g}"]
    return bool(np.isfinite(gap) and np.isfinite(rf) and gap < cfg["max_gap_deg"] and rf > thr)


def analyse_run(path, cfg=SWEEP_CONFIG):
    """All numbers for one checkpoint -> dict (one CSV row)."""
    model, ck = load_run(path)
    trials = make_trials(cfg["rmse_trials"], rng=np.random.default_rng(cfg["rmse_seed"]))
    est = rnn_estimates_deg(model, trials, 0.0)
    rmse = float(np.sqrt(np.mean(ori_diff_deg(est, trials["target_deg"]) ** 2)))
    row = dict(sigma=ck["sigma"], seed=ck["seed"], steps=ck["train_config"]["n_steps"], rmse_eval0=rmse,
               baseline=constant_guess_rmse(trials["target_deg"]), learned=rmse < cfg["learned_max_rmse"])
    if not row["learned"]:
        return row
    dyn = RNNDynamics(model)
    res = find_slow_points(dyn, FP_CONFIG)
    row["S"] = res["S"]
    for vt in cfg["v_tols"]:
        s = summarize(dyn, res, dict(FP_CONFIG, v_tol=vt))
        o = s.get("outer", {})
        lam = s.get("outer_lam")
        row.update({
            f"n_slow@{vt:g}": s["n_slow"], f"n_fixed@{vt:g}": s["n_fixed"],
            f"n_center@{vt:g}": s["n_center"], f"n_outer@{vt:g}": s["n_outer"],
            f"max_gap@{vt:g}": o.get("max_gap_deg", np.nan),
            f"ring_fraction@{vt:g}": o.get("ring_fraction", np.nan),
            f"radius_cv@{vt:g}": o.get("radius_cv", np.nan),
            f"axis_ratio@{vt:g}": o.get("axis_ratio", np.nan),
            f"lam1_per_trial@{vt:g}": float(np.median(lam[:, 0]) * TRIAL_TAU) if lam is not None else np.nan,
            f"lam2_per_trial@{vt:g}": float(np.median(lam[:, 1]) * TRIAL_TAU) if lam is not None else np.nan,
            f"center_lam1_per_trial@{vt:g}": float(np.median(s["center_lam1"]) * TRIAL_TAU)
            if "center_lam1" in s else np.nan,
        })
    return row


def write_csv(rows, path):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def report(rows, cfg=SWEEP_CONFIG):
    sigmas = sorted({r["sigma"] for r in rows})
    print("\nLearned (held-out RMSE at sigma_eval 0 < 25 deg):")
    for sg in sigmas:
        g = [r for r in rows if r["sigma"] == sg]
        bad = [r["seed"] for r in g if not r["learned"]]
        print(f"  sigma {sg:g}: {len(g) - len(bad)}/{len(g)} learned"
              + (f"  (excluded seeds {bad}, RMSE {[round(r['rmse_eval0'], 1) for r in g if not r['learned']]})" if bad else ""))
    vm = cfg["v_main"]
    print(f"\nring_fraction @ v<{vm:g} (learned nets): median [min, max]; max gap median; axis ratio median; "
          f"lam2 per trial median")
    for sg in sigmas:
        g = [r for r in rows if r["sigma"] == sg and r["learned"]]
        rf = np.array([r[f"ring_fraction@{vm:g}"] for r in g])
        gap = np.array([r[f"max_gap@{vm:g}"] for r in g])
        ax = np.array([r[f"axis_ratio@{vm:g}"] for r in g])
        l2 = np.array([r[f"lam2_per_trial@{vm:g}"] for r in g])
        print(f"  sigma {sg:4g}: {np.nanmedian(rf):.2f} [{np.nanmin(rf):.2f}, {np.nanmax(rf):.2f}]   gap {np.nanmedian(gap):5.0f} deg   "
              f"axis {np.nanmedian(ax):.2f}   lam2 {np.nanmedian(l2):+.2f}   (n = {len(g)}, undefined geometry: {int(np.isnan(rf).sum())})")
    print(f"\nRING count (gap < {cfg['max_gap_deg']:g} deg AND ring_fraction > thr), learned nets; "
          f"main = v<{vm:g}, thr {cfg['ring_main']}")
    head = "  sigma " + "".join(f"  v<{vt:g}: " + "/".join(f"{t:g}" for t in cfg["ring_thresholds"]) for vt in cfg["v_tols"])
    print(head)
    for sg in sigmas:
        g = [r for r in rows if r["sigma"] == sg and r["learned"]]
        cells = ["/".join(str(sum(is_ring(r, vt, t, cfg) for r in g)) for t in cfg["ring_thresholds"])
                 for vt in cfg["v_tols"]]
        print(f"  {sg:5g} " + "".join(f"  {c:>{len(f'v<{vt:g}: ') + 11}}" for c, vt in zip(cells, cfg["v_tols"]))
              + f"   (of {len(g)})")


def plot(rows, tag, cfg=SWEEP_CONFIG):
    vm = cfg["v_main"]
    sigmas = sorted({r["sigma"] for r in rows})
    fig, axes = plt.subplots(1, len(sigmas), figsize=(2.6 * len(sigmas), 2.8), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    bins = np.linspace(0, 1, 21)
    for ax, sg in zip(axes, sigmas):
        rf = np.array([r[f"ring_fraction@{vm:g}"] for r in rows if r["sigma"] == sg and r["learned"]])
        ax.hist(rf[np.isfinite(rf)], bins=bins, color="0.35")
        for t in cfg["ring_thresholds"]:
            ax.axvline(t, color="tab:red", lw=1.5 if t == cfg["ring_main"] else 0.8,
                       ls="-" if t == cfg["ring_main"] else ":")
        ax.axvline(1.0, color="tab:blue", lw=1, ls="--")
        ax.set_title(f"σ = {sg:g}  (n = {len(rf)})", fontsize=9)
        ax.set_xlabel("ring_fraction (v < 1e-3)", fontsize=8)
    axes[0].set_ylabel("networks")
    fig.suptitle("ring_fraction per learned network.  Red: thresholds 0.6 / 0.8 (main, solid) / 0.9;  "
                 "blue dashed: hand-built ring (1.00)", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    os.makedirs(cfg["fig_dir"], exist_ok=True)
    out = os.path.join(cfg["fig_dir"], f"fig05_ring_fraction_{tag}.png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


def main(run_glob, tag, cfg=SWEEP_CONFIG):
    paths = sorted((p for p in glob.glob(run_glob) if re.search(r"sigma[\d.]+_seed\d+\.pt$", p)),
                   key=lambda p: (float(re.search(r"sigma([\d.]+)_", p).group(1)), int(re.search(r"seed(\d+)", p).group(1))))
    assert paths, f"no runs match {run_glob}"
    os.makedirs(cfg["out_dir"], exist_ok=True)
    csv_path = os.path.join(cfg["out_dir"], f"ring_sweep_{tag}.csv")
    rows, t0 = [], time.time()
    for i, p in enumerate(paths):
        r = analyse_run(p, cfg)
        rows.append(r)
        vm = cfg["v_main"]
        extra = (f"ring_fraction {r[f'ring_fraction@{vm:g}']:.2f}, gap {r[f'max_gap@{vm:g}']:.0f} deg, "
                 f"ring={is_ring(r, vm, cfg['ring_main'])}") if r["learned"] else "NOT LEARNED -> excluded"
        print(f"[{i + 1}/{len(paths)}] sigma {r['sigma']:g} seed {r['seed']:2d}: RMSE {r['rmse_eval0']:.2f} deg, {extra}"
              f"   ({(time.time() - t0) / 60:.1f} min)", flush=True)
        write_csv(rows, csv_path)                                  # save as we go (safe to interrupt)
    print(f"saved {csv_path}")
    report(rows, cfg)
    plot(rows, tag, cfg)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/sigma*_seed*.pt")
    ap.add_argument("--tag", default="steps10000")
    a = ap.parse_args()
    main(a.runs, a.tag)

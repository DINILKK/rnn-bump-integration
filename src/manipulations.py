"""Post-training manipulations (PROJECT_PLAN section 5) and the kernel shift each one causes.

Manipulations, applied to a COPY of a trained network (no retraining), each kept separate:
  (a) additive drive : b <- b + k * s_unit   (same constant for every unit; s_unit = median over units of
                       the across-trial SD of x at stimulus end, so k is comparable across networks whose
                       activity scales differ 3-5x)
  (b) recurrent gain : W_rec <- g * W_rec
  (c) input strength : W_in  <- s * W_in
For each value: RMSE and PK slope (+ recency / - primacy) on held-out trials, at sigma_eval = 0 and at
sigma_eval = sigma_train. "Performance holds" = RMSE < 10 deg (constant guess ~52 deg).

Also, per network, the setting that makes the NOISE-FREE kernel flat (zero crossing of the slope,
linear interpolation between grid points): g*, k*. This expresses "removing the training noise" as an
equivalent change of gain or drive.

Grids were fixed on Dec 2 from a calibration on 2 networks (sigma 0 / 4.9, seed 0), before the sweep.

Positive control (hand-built ring at the noise-equivalent uniform drive): (a) = change of I0,
(b) = W * g, (c) = I1 * s. (a) must reproduce Week 1: lower I0 -> recency, higher -> primacy.

Output: runs/analysis/manipulations_{tag}.csv (long format), printed tables,
        figures/fig07_manipulations_{tag}.png
Usage (from the repo root; ~30-60 s per network on CPU):
    python -m src.manipulations --control              # ring positive control only (~3 min)
    python -m src.manipulations                        # all learned networks (classify CSV)
    python -m src.manipulations --sigmas 4.9           # one noise level (to run levels in parallel terminals)
"""
import argparse
import copy
import csv
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import torch

from src.task import make_trials, ori_diff_deg, vec_to_ori
from src.rnn import estimate_vec, trials_to_torch
from src.kernels import fit_kernel, pk_slope
from src.train import load_run, run_path
from src.ring_sweep import SWEEP_CONFIG, write_csv
from src.noise_kernels import read_classify

MANIP_CONFIG = dict(
    grids={"a_drive": [-0.01, -0.005, -0.002, 0.0, 0.002, 0.005, 0.01, 0.02],
           "b_gain": [0.97, 0.98, 0.99, 0.995, 1.0, 1.005, 1.01, 1.02, 1.03],
           "c_input": [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0]},
    ring_grids={"a_drive": [-0.03, -0.015, 0.0, 0.015, 0.03],          # Delta I0 (paper units)
                "b_gain": [0.98, 0.99, 1.0, 1.01, 1.02],
                "c_input": [0.5, 1.0, 2.0]},
    n_trials=2000,
    ring_trials=1000,
    trial_seed=5001,
    noise_seed=5002,
    holds_max_rmse=10.0,
    s_unit_trials=500,
)


@torch.no_grad()
def eval_net(model, trials, sigma_eval, cfg=MANIP_CONFIG, chunk=1000):
    """RMSE (deg) and PK slope of any network with the LeakyRNN forward() interface."""
    u, _, mask = trials_to_torch(trials)
    gen = torch.Generator().manual_seed(cfg["noise_seed"])
    est = np.concatenate([vec_to_ori(estimate_vec(model(u[i:i + chunk], sigma=sigma_eval, noise_gen=gen)["y"], mask).numpy())
                          for i in range(0, len(u), chunk)])
    rmse = float(np.sqrt(np.mean(ori_diff_deg(est, trials["target_deg"]) ** 2)))
    return rmse, float(pk_slope(fit_kernel(trials["frames_deg"], est)))


@torch.no_grad()
def s_unit_of(model, cfg=MANIP_CONFIG):
    tr = make_trials(cfg["s_unit_trials"], rng=np.random.default_rng(cfg["trial_seed"] + 7))
    u, _, _ = trials_to_torch(tr)
    stim_end = int(np.argmax(tr["response_mask"])) - 1
    return float(model(u)["x"][:, stim_end].std(0).median())


def manipulated_rnn(model, manip, v, s_unit):
    m = copy.deepcopy(model)
    with torch.no_grad():
        if manip == "a_drive":
            m.b += v * s_unit
        elif manip == "b_gain":
            m.W_rec *= v
        else:
            m.W_in *= v
    return m


def manipulated_ring(ring, manip, v):
    r = copy.deepcopy(ring)
    if manip == "a_drive":
        r.set_drive(ring.I0 + v)
    elif manip == "b_gain":
        r.W = ring.W * v
    else:
        r.cfg["i1"] = ring.cfg["i1"] * v
    return r


def zero_crossing(xs, ys):
    """First x where y changes sign (linear interpolation); nan if none."""
    for i in range(len(xs) - 1):
        if ys[i] == 0:
            return xs[i]
        if ys[i] * ys[i + 1] < 0:
            return xs[i] + (0 - ys[i]) * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i])
    return float("nan")


def run_control(cfg=MANIP_CONFIG):
    from src.ring_network import RingNetwork, EQUIV_DRIVES
    ring = RingNetwork(EQUIV_DRIVES["~uniform"])
    trials = make_trials(cfg["ring_trials"], rng=np.random.default_rng(cfg["trial_seed"]))
    print(f"Ring positive control (I0 = {ring.I0:+.3f}, noise-free):")
    rows = []
    for manip, vals in cfg["ring_grids"].items():
        cells = []
        for v in vals:
            rmse, slope = eval_net(manipulated_ring(ring, manip, v), trials, 0.0, cfg)
            rows.append(dict(manip=manip, value=v, rmse=rmse, slope=slope))
            cells.append(f"{v:g}: {rmse:.1f} deg / {slope:+.3f}")
        print(f"  {manip:8s}  " + "   ".join(cells))
    a = [r for r in rows if r["manip"] == "a_drive"]
    assert a[0]["slope"] > 0.1 and a[-1]["slope"] < -0.05, "ring control failed: drive must move recency -> primacy"
    print("  control OK: lower drive -> recency (+), higher drive -> primacy (-), as in Week 1 / the paper.")
    return rows


def run_sweep(tag, sigmas, run_dir, cfg=MANIP_CONFIG):
    cls = [c for c in read_classify(tag) if c["learned"] and (sigmas is None or c["sigma"] in sigmas)]
    trials = make_trials(cfg["n_trials"], rng=np.random.default_rng(cfg["trial_seed"]))
    suffix = "" if sigmas is None else "_sigma" + "-".join(f"{s:g}" for s in sigmas)
    out = os.path.join(SWEEP_CONFIG["out_dir"], f"manipulations_{tag}{suffix}.csv")
    rows, t0 = [], time.time()
    for i, c in enumerate(cls):
        model, ck = load_run(run_path(c["sigma"], int(c["seed"]), run_dir))
        su = s_unit_of(model, cfg)
        for manip, vals in cfg["grids"].items():
            for v in vals:
                m = manipulated_rnn(model, manip, v, su)
                for se in sorted({0.0, float(ck["sigma"])}):
                    rmse, slope = eval_net(m, trials, se, cfg)
                    rows.append(dict(sigma=c["sigma"], seed=int(c["seed"]), s_unit=su, manip=manip, value=v,
                                     sigma_eval=se, rmse=rmse, slope=slope, holds=rmse < cfg["holds_max_rmse"]))
        write_csv(rows, out)
        print(f"[{i + 1}/{len(cls)}] sigma {c['sigma']:g} seed {int(c['seed']):2d} done ({(time.time() - t0) / 60:.1f} min)",
              flush=True)
    print(f"saved {out}")
    return rows, suffix


def summarize(rows, tag, suffix, cfg=MANIP_CONFIG):
    sigmas = sorted({r["sigma"] for r in rows})
    print("\nMedian PK slope per setting (+ recency / - primacy); [x/n] = networks where performance holds (RMSE < 10 deg)")
    for se_name in ("clean", "own noise"):
        print(f"\n  sigma_eval = {'0' if se_name == 'clean' else 'sigma_train'}:")
        for manip, vals in cfg["grids"].items():
            print(f"    {manip}: " + " | ".join(f"{v:g}" for v in vals))
            for sg in sigmas:
                se = 0.0 if se_name == "clean" else sg
                cells = []
                for v in vals:
                    g = [r for r in rows if r["sigma"] == sg and r["manip"] == manip and r["value"] == v and r["sigma_eval"] == se]
                    cells.append(f"{np.median([r['slope'] for r in g]):+.3f}[{sum(r['holds'] for r in g)}/{len(g)}]")
                print(f"      sigma {sg:4g}: " + " ".join(cells))
    print("\nSetting that makes the NOISE-FREE kernel flat (zero crossing), mean +/- sd over networks:")
    for sg in sigmas:
        res = []
        for manip in ("b_gain", "a_drive"):
            xs = cfg["grids"][manip]
            zs = []
            for seed in sorted({r["seed"] for r in rows if r["sigma"] == sg}):
                ys = [next(r["slope"] for r in rows if r["sigma"] == sg and r["seed"] == seed and r["manip"] == manip
                           and r["value"] == v and r["sigma_eval"] == 0.0) for v in xs]
                zs.append(zero_crossing(xs, ys))
            zs = np.array(zs)
            res.append(f"{'g*' if manip == 'b_gain' else 'k*'} = {np.nanmean(zs):.4f} +/- {np.nanstd(zs):.4f} "
                       f"({int(np.isnan(zs).sum())} without crossing)")
        print(f"  sigma {sg:4g}: " + ";  ".join(res))

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(sigmas)))
    for j, (manip, vals) in enumerate(cfg["grids"].items()):
        for sg, col in zip(sigmas, colors):
            med, ok = [], []
            for v in vals:
                g = [r for r in rows if r["sigma"] == sg and r["manip"] == manip and r["value"] == v and r["sigma_eval"] == 0.0]
                med.append(np.median([r["slope"] for r in g]))
                ok.append(np.mean([r["holds"] for r in g]) >= 0.5)
            med, ok = np.array(med), np.array(ok)
            ax[j].plot(vals, med, "-", color=col, lw=1, alpha=0.5)
            ax[j].plot(np.array(vals)[ok], med[ok], "o", color=col, ms=4, label=f"σ_train = {sg:g}")
            ax[j].plot(np.array(vals)[~ok], med[~ok], "x", color=col, ms=5)
        ax[j].axhline(0, color="k", lw=0.8)
        if manip == "c_input":
            ax[j].set_xscale("log")
            ax[j].set_xticks(vals)
            ax[j].set_xticklabels([f"{v:g}" for v in vals])
            ax[j].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax[j].set(xlabel={"a_drive": "(a) added drive k (× s_unit)", "b_gain": "(b) recurrent gain g",
                          "c_input": "(c) input scale s"}[manip])
    ax[0].set_ylabel("PK slope, σ_eval = 0\n(+ recency / − primacy)")
    ax[0].legend(fontsize=7)
    fig.suptitle("Kernel shift under post-training manipulations (median over networks; × = performance fails, RMSE ≥ 10°)",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fp = os.path.join("figures", f"fig07_manipulations_{tag}{suffix}.png")
    fig.savefig(fp, dpi=150)
    print(f"saved {fp}")


def load_rows(path):
    num = {"sigma", "seed", "s_unit", "value", "sigma_eval", "rmse", "slope"}
    return [{k: (float(v) if k in num else (v == "True" if k == "holds" else v)) for k, v in r.items()}
            for r in csv.DictReader(open(path))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="steps10000")
    ap.add_argument("--run-dir", default="runs")
    ap.add_argument("--sigmas", type=float, nargs="+", default=None)
    ap.add_argument("--control", action="store_true", help="run only the ring positive control")
    ap.add_argument("--summarize", nargs="+", default=None, help="CSV files to merge and summarize (no new runs)")
    a = ap.parse_args()
    if a.control:
        run_control()
    elif a.summarize:
        rows = [r for p in a.summarize for r in load_rows(p)]
        summarize(rows, a.tag, "")
    else:
        rows, suffix = run_sweep(a.tag, a.sigmas, a.run_dir)
        summarize(rows, a.tag, suffix)

"""Firing-rate statistics of the trained softplus RNNs: the input for the r_max rule (Dec 2 decision, step (b)).

The bounded condition will use r = r_max * tanh(softplus(x) / r_max): about linear for rates well below r_max,
and never above r_max. r_max must be fixed by a written rule from the softplus networks' rates BEFORE any
bounded network is trained, and lie BELOW the rates the softplus networks reached (so the ceiling bites).

Measured per learned network, under its TRAINING conditions (250 ms frames, sigma_eval = sigma_train, no drive),
pooled over trials x time steps x units:
    mean, p50, p90, p99, p99.9, max of the rates, and the median over units of each unit's maximum rate.
Then, for candidate values r_max (median over networks of p90 / p99 / p99.9 / max), the fraction of rate samples
the bounded activation would compress by >= 10% (rate > z10 * r_max, with tanh(z10) / z10 = 0.9).

Output: printed tables, runs/analysis/rate_stats_{tag}.csv, figures/fig09_rate_stats_{tag}.png
Usage (from the repo root; ~1-2 s per network):
    python -m src.rate_stats --self-test
    python -m src.rate_stats
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import brentq

from src.task import make_trials
from src.rnn import trials_to_torch
from src.ring_sweep import SWEEP_CONFIG, write_csv
from src.noise_kernels import read_classify
from src.train import load_run, run_path

RATE_CONFIG = dict(
    n_trials=500,
    trial_seed=7001,
    noise_seed=7002,
    pcts=[50, 90, 99, 99.9],
    n_ccdf_samples=200_000,      # rate samples kept per network for the figure
)
STATS = ["mean", "p50", "p90", "p99", "p99.9", "max", "unit_max_median"]
# Rate / r_max above which tanh compresses the rate by >= 10%: tanh(z) / z = 0.9  ->  z ~ 0.57.
Z10 = brentq(lambda z: np.tanh(z) / z - 0.9, 0.1, 2.0)


@torch.no_grad()
def network_rates(model, sigma_eval, cfg=RATE_CONFIG):
    """Rates (n_trials, T, N) under training conditions, reproducible noise."""
    trials = make_trials(cfg["n_trials"], rng=np.random.default_rng(cfg["trial_seed"]))
    u, _, _ = trials_to_torch(trials)
    return model(u, sigma=sigma_eval, noise_gen=torch.Generator().manual_seed(cfg["noise_seed"]))["r"].numpy()


def rate_stats(r, cfg=RATE_CONFIG):
    """Summary statistics of a rate array (any shape, last axis = units)."""
    flat = r.ravel()
    out = {f"p{p:g}": float(v) for p, v in zip(cfg["pcts"], np.percentile(flat, cfg["pcts"]))}
    out.update(mean=float(flat.mean()), max=float(flat.max()),
               unit_max_median=float(np.median(r.reshape(-1, r.shape[-1]).max(0))))
    return out


def run(tag, run_dir, cfg=RATE_CONFIG):
    rows, samples = [], {}
    rng = np.random.default_rng(0)
    for c in [c for c in read_classify(tag) if c["learned"]]:
        model, ck = load_run(run_path(c["sigma"], int(c["seed"]), run_dir))
        r = network_rates(model, float(ck["sigma"]), cfg)
        assert np.isfinite(r).all() and (r >= 0).all()
        rows.append(dict(sigma=c["sigma"], seed=int(c["seed"]), **rate_stats(r, cfg)))
        samples.setdefault(c["sigma"], []).append(rng.choice(r.ravel(), cfg["n_ccdf_samples"], replace=False))
        print(f"sigma {c['sigma']:g} seed {int(c['seed']):2d}: " +
              "  ".join(f"{k} {rows[-1][k]:.2f}" for k in STATS), flush=True)
    out = os.path.join(SWEEP_CONFIG["out_dir"], f"rate_stats_{tag}.csv")
    write_csv(rows, out)
    print(f"saved {out}")
    return rows, samples


def summarize(rows, samples, tag):
    sigmas = sorted({r["sigma"] for r in rows})
    print("\nRates under training conditions: median [min - max] over networks")
    print("  " + " ".join(f"{k:>22s}" for k in ["sigma"] + STATS))
    for sg in sigmas:
        g = [r for r in rows if r["sigma"] == sg]
        cells = [f"{np.median([r[k] for r in g]):7.2f} [{min(r[k] for r in g):.1f}-{max(r[k] for r in g):.1f}]"
                 for k in STATS]
        print(f"  {sg:>22g} " + " ".join(f"{c:>22s}" for c in cells))

    print(f"\nCandidate r_max (median over the networks of that sigma) and the median fraction of rate samples\n"
          f"it would compress by >= 10% (rate > {Z10:.2f} * r_max); 'above' = fraction above r_max itself:")
    for sg in sigmas:
        g = [r for r in rows if r["sigma"] == sg]
        cells = []
        for k in ("p90", "p99", "p99.9", "max"):
            rm = float(np.median([r[k] for r in g]))
            comp = np.median([np.mean(s > Z10 * rm) for s in samples[sg]])
            above = np.median([np.mean(s > rm) for s in samples[sg]])
            cells.append(f"{k}: r_max {rm:7.2f}, compressed {100 * comp:5.2f}%, above {100 * above:5.2f}%")
        print(f"  sigma {sg:g}:\n    " + "\n    ".join(cells))

    fig, ax = plt.subplots(figsize=(6, 4))
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(sigmas)))
    for sg, col in zip(sigmas, colors):
        s = np.sort(np.concatenate(samples[sg]))
        ccdf = 1.0 - np.arange(len(s)) / len(s)
        ax.loglog(np.maximum(s, 1e-3), ccdf, color=col, label=f"σ_train = {sg:g}")
    ax.set(xlabel="firing rate (softplus units)", ylabel="P(rate > x)",
           title="Rate distribution under training conditions (all networks pooled)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fp = os.path.join("figures", f"fig09_rate_stats_{tag}.png")
    fig.savefig(fp, dpi=150)
    print(f"saved {fp}")


def _self_test(tag="steps10000", run_dir="runs"):
    # 1) Statistics on a known distribution: exponential rates with mean 2 -> p50 = 2 ln 2, p99 = 2 ln 100.
    r = np.random.default_rng(1).exponential(2.0, size=(400, 50, 100))
    s = rate_stats(r)
    assert abs(s["mean"] - 2.0) < 0.02 and abs(s["p50"] - 2 * np.log(2)) < 0.02, s
    assert abs(s["p99"] - 2 * np.log(100)) < 0.1, s
    assert s["p50"] <= s["p90"] <= s["p99"] <= s["p99.9"] <= s["max"]
    # 2) Z10: tanh compresses by exactly 10% there.
    assert abs(np.tanh(Z10) / Z10 - 0.9) < 1e-9 and 0.5 < Z10 < 0.65, Z10
    # 3) A real network (sigma 0.1, seed 0): finite, non-negative, no explosion (training max over all seeds: 211).
    model, ck = load_run(run_path(0.1, 0, run_dir))
    rr = network_rates(model, float(ck["sigma"]))
    assert rr.shape == (RATE_CONFIG["n_trials"], 225, 128) and np.isfinite(rr).all() and (rr >= 0).all()
    st = rate_stats(rr)
    assert st["max"] < 1000, st
    print("rate_stats.py: all checks passed")
    print(f"  Z10 = {Z10:.3f};  sigma 0.1 seed 0: " + "  ".join(f"{k} {st[k]:.2f}" for k in STATS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="steps10000")
    ap.add_argument("--run-dir", default="runs")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    if a.self_test:
        _self_test(a.tag, a.run_dir)
    else:
        summarize(*run(a.tag, a.run_dir), a.tag)

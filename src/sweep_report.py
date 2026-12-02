"""Per-network training summary read from the checkpoints themselves (not from the text logs).

For every runs/sigma{S}_seed{N}.pt: final training error (deg), max and final rate at trial end,
plateau (relative loss change over the last 1000 steps), training time. Flags any network whose
rate ever exceeded 1e6 or became non-finite (the explosion criterion used in train.py).

The training error here is the training-loss average over the last 100 steps (with training noise),
converted to degrees; held-out evaluation is done separately by src.evaluate.

Usage (from the repo root):
    python -m src.sweep_report                       # all sigma levels in runs/
    python -m src.sweep_report --runs "runs/sigma4.9_seed*.pt"
"""
import argparse
import glob
import re

import numpy as np
import torch


def loss_to_deg(loss):
    """Cosine loss 1 - cos(err) in doubled space -> orientation error in degrees."""
    return np.rad2deg(np.arccos(np.clip(1.0 - loss, -1.0, 1.0))) / 2.0


def summarize_run(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    h = ck["history"]
    rates = np.asarray(h["rates_end"], dtype=float)
    losses = np.asarray(h["losses"], dtype=float)
    return dict(sigma=ck["sigma"], seed=ck["seed"], steps=ck["train_config"]["n_steps"],
                err_deg=float(loss_to_deg(losses[-100:].mean())),
                rate_max=float(np.nanmax(rates)) if np.isfinite(rates).any() else float("inf"),
                rate_final=float(rates[-100:].mean()), plateau=float(h["plateau"]),
                minutes=float(h["seconds"]) / 60.0,
                exploded=bool((~np.isfinite(rates)).any() or (rates > 1e6).any() or (~np.isfinite(losses)).any()))


def main(run_glob):
    paths = [p for p in glob.glob(run_glob) if re.search(r"sigma[\d.]+_seed\d+\.pt$", p)]
    assert paths, f"no runs match {run_glob}"
    rows = sorted((summarize_run(p) for p in paths), key=lambda r: (r["sigma"], r["seed"]))
    print(f"{'sigma':>6} {'n':>3} {'steps':>6} {'err deg (median, range)':>26} {'rate max (median, max)':>24} "
          f"{'final rate':>11} {'plateau (median, range)':>26} {'min/net':>8}")
    for sig in sorted({r["sigma"] for r in rows}):
        g = [r for r in rows if r["sigma"] == sig]
        a = lambda k: np.array([r[k] for r in g])
        e, rm, pl = a("err_deg"), a("rate_max"), a("plateau")
        print(f"{sig:6g} {len(g):3d} {g[0]['steps']:6d}   {np.median(e):5.2f} [{e.min():5.2f}, {e.max():5.2f}]     "
              f"{np.median(rm):8.0f} {rm.max():9.0f}   {np.median(a('rate_final')):9.1f}   "
              f"{np.median(pl):+6.3f} [{pl.min():+.3f}, {pl.max():+.3f}]   {np.median(a('minutes')):6.1f}")
        if len({r['steps'] for r in g}) > 1:
            print(f"       WARNING: mixed step counts {sorted({r['steps'] for r in g})}")
    bad = [r for r in rows if r["exploded"]]
    print(f"\n{len(rows)} networks, {len(bad)} with exploded activity "
          f"{[(r['sigma'], r['seed']) for r in bad] if bad else ''}")
    print("plateau = relative loss change over the last 1000 steps (positive = still improving).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/sigma*_seed*.pt")
    main(ap.parse_args().runs)

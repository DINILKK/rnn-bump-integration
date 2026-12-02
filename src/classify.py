"""Outcome A / B-C / other for every learned network: criterion 1 (ring) + criteria 3-5.

Reads the ring verdict from runs/analysis/ring_sweep_{tag}.csv (src.ring_sweep must have run first),
runs src.dynamics_tests on each learned network, applies dynamics_tests.outcome (rule fixed Dec 2):
    B/C   = ring (gap < 30 deg AND ring_fraction > 0.8 at v < 1e-3) AND persistent
    A     = no ring AND persistent (drift < 5 deg / 1 s) AND radial-push recovery < 0.5
    other = everything else
Networks that did not learn (held-out RMSE >= 25 deg) are listed separately, not classified.

Output: runs/analysis/classify_{tag}.csv and a printed table per noise level.

Usage (from the repo root; ~5-10 s per network on CPU):
    python -m src.classify
    python -m src.classify --runs "runs/steps5000/sigma0.1_seed*.pt" --tag steps5000_sigma0.1
"""
import argparse
import csv
import glob
import os
import re
import time

import numpy as np

from src.train import load_run
from src.fixed_points import RNNDynamics
from src.dynamics_tests import DYN_CONFIG, outcome, run_all
from src.ring_sweep import SWEEP_CONFIG, is_ring, write_csv


def read_ring_csv(path):
    num = lambda v: float(v) if v not in ("", None) else float("nan")
    rows = {}
    for r in csv.DictReader(open(path)):
        r = {k: (v == "True" if k == "learned" else num(v)) for k, v in r.items()}
        rows[(r["sigma"], int(r["seed"]))] = r
    return rows


def main(run_glob, tag):
    ring_csv = os.path.join(SWEEP_CONFIG["out_dir"], f"ring_sweep_{tag}.csv")
    assert os.path.exists(ring_csv), f"run src.ring_sweep with --tag {tag} first ({ring_csv} missing)"
    ring = read_ring_csv(ring_csv)
    paths = sorted((p for p in glob.glob(run_glob) if re.search(r"sigma[\d.]+_seed\d+\.pt$", p)),
                   key=lambda p: (float(re.search(r"sigma([\d.]+)_", p).group(1)), int(re.search(r"seed(\d+)", p).group(1))))
    rows, t0 = [], time.time()
    vm, thr = SWEEP_CONFIG["v_main"], SWEEP_CONFIG["ring_main"]
    for i, p in enumerate(paths):
        model, ck = load_run(p)
        key = (float(ck["sigma"]), int(ck["seed"]))
        assert key in ring, f"{p} not in {ring_csv}"
        rr = ring[key]
        row = dict(sigma=key[0], seed=key[1], learned=rr["learned"], rmse_eval0=rr["rmse_eval0"])
        if not rr["learned"]:
            row["outcome"] = "not learned"
        else:
            ring_flag = is_ring(rr, vm, thr)
            r = run_all(RNNDynamics(model), DYN_CONFIG, sigma_noise=ck["sigma"])
            pr, pq, b = r["perturb"]["random"], r["perturb"]["radial"], r["bump"]
            row.update(ring=ring_flag, ring_fraction=rr[f"ring_fraction@{vm:g}"], max_gap=rr[f"max_gap@{vm:g}"],
                       axis_ratio=rr[f"axis_ratio@{vm:g}"], S=r["S"],
                       drift_deg=r["persist"]["drift_deg"], amp_ratio=r["persist"]["amp_ratio"],
                       drift_noisy_deg=r.get("persist_noisy", {}).get("drift_deg", np.nan),
                       amp_ratio_noisy=r.get("persist_noisy", {}).get("amp_ratio", np.nan),
                       r_amp_res_end=r["persist"]["r_amp_resultant_end"], persistent=r["persistent"],
                       bump_peaks=b["n_peaks"], bump_frac1=b["frac1"], bump_higher=b["higher_mode_frac"],
                       bump_pass=r["bump_pass"],
                       rand_phase_disp=pr["phase_disp_deg"], rand_phase_drift=pr["phase_drift_deg"],
                       rand_recovery=pr["radial_recovery"],
                       radial_phase_disp=pq["phase_disp_deg"], radial_phase_drift=pq["phase_drift_deg"],
                       radial_recovery=pq["radial_recovery"], outcome=outcome(ring_flag, r))
        rows.append(row)
        extra = (f"drift {row['drift_deg']:.2f} deg, amp ratio {row['amp_ratio']:.2f}, radial recovery "
                 f"{row['radial_recovery']:+.2f} -> {row['outcome']}") if row["learned"] else "not learned"
        print(f"[{i + 1}/{len(paths)}] sigma {key[0]:g} seed {key[1]:2d}: {extra}   ({(time.time() - t0) / 60:.1f} min)",
              flush=True)
    out = os.path.join(SWEEP_CONFIG["out_dir"], f"classify_{tag}.csv")
    write_csv(rows, out)
    print(f"saved {out}\n")

    print(f"{'sigma':>6} {'A':>4} {'B/C':>4} {'other':>6} {'not learned':>12}   medians (learned): drift deg | "
          f"amp ratio 1 s | radial recovery | bump higher-mode frac | S")
    for sg in sorted({r["sigma"] for r in rows}):
        g = [r for r in rows if r["sigma"] == sg]
        L = [r for r in g if r["learned"]]
        cnt = lambda o: sum(r["outcome"] == o for r in g)
        med = lambda k: np.nanmedian([r[k] for r in L])
        print(f"{sg:6g} {cnt('A'):4d} {cnt('B/C'):4d} {cnt('other'):6d} {cnt('not learned'):12d}   "
              f"{med('drift_deg'):5.2f} | {med('amp_ratio'):4.2f} | {med('radial_recovery'):+5.2f} | "
              f"{med('bump_higher'):.3f} | {med('S'):.0f}")
    others = [r for r in rows if r["outcome"] == "other"]
    for r in others:
        print(f"  other: sigma {r['sigma']:g} seed {r['seed']}: ring={r['ring']}, drift {r['drift_deg']:.2f}, "
              f"radial recovery {r['radial_recovery']:+.2f}")
    print("\nReference (hand-built ring, src.dynamics_tests self-test): drift ~0.03 deg, radial recovery 0.78 / 0.97, "
          "higher-mode frac 0.055 / 0.104 (uniform / primacy drive).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/sigma*_seed*.pt")
    ap.add_argument("--tag", default="steps10000")
    a = ap.parse_args()
    main(a.runs, a.tag)

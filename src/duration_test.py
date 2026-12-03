"""Duration test (PROJECT_PLAN section 5 "free extra test"; strategy decision of Dec 2, item 2).

Question: when each stimulus frame lasts longer, do networks drift toward RECENCY (late frames weigh more)?
In the paper's bump-attractor model this happens because the bump amplitude saturates: a saturated bump is
no longer "sticky", so late frames can move it as easily as early ones moved it (or more easily).

Design (fixed Dec 2, BEFORE running):
  - Task-config change only: frame_ms in {250, 500, 1000, 2000}; still 8 frames, 250 ms response window,
    dt = 10 ms. The SAME frames (same trial seed) are used at every duration -> paired comparison.
    The RNNs were trained at 250 ms only, so longer frames are OUT OF DISTRIBUTION. A condition "holds" if
    RMSE < 10 deg (constant guess ~52 deg); kernels of conditions that fail are not interpreted.
  - Two drive conditions per network (a leaky linear integrator also drifts toward recency with duration,
    so the informative comparison starts in the PRIMACY regime):
      RNN : baseline k = 0;  primacy k = +0.01, manipulation (a): b <- b + k * s_unit (src.manipulations).
            Rule: largest grid value of the Dec 2 manipulation sweep at which performance holds in >= 95% of
            networks at every sigma (median clean PK slope at 250 ms: -0.17 / -0.17 / -0.15 / -0.09 at
            sigma 0 / 0.1 / 1.7 / 4.9). k = 0.02 was rejected: RMSE ~7.5 deg, too close to the 10 deg limit.
      Ring: baseline I0 = +0.005 (~uniform), primacy I0 = +0.035 (noise-equivalent drives, src.ring_network).
  - Measures per (network, drive, duration):
      RMSE, kernel and PK slope (+ recency / - primacy) at sigma_eval = 0 and sigma_eval = sigma_train
      (ring: noise-free only), on the same 2000 / 1000 trials as src.manipulations;
      amplitude growth R(8)/R(4) of the debiased population vector (src.population, noise-free, same
      fit/test trial seeds as Week 2). PVI = 1.87 at EVERY duration (it only sums the frames).
  - Predictions:  bump (ring), primacy drive -> slope rises toward recency as frames get longer (saturation);
                  self-amplifying linear integrator -> primacy GROWS with duration;
                  leaky linear integrator -> recency grows at any drive.
    So a rise toward recency alone does not identify a bump: compare with the baseline drive and with R(8)/R(4).
  - Test: Wilcoxon signed-rank across networks, slope(2000 ms) - slope(250 ms), per sigma and drive
    (clean, networks where both conditions hold).

Output: runs/analysis/duration_{tag}[_sigma...].csv, runs/analysis/duration_ring.csv,
        printed tables, figures/fig08_duration_{tag}.png
Usage (from the repo root, venv active):
    python -m src.duration_test --self-test                  # ~2-4 min on CPU
    python -m src.duration_test --ring                       # hand-built ring (~15-30 min on CPU)
    python -m src.duration_test --sigmas 0 0.1               # RNNs; split sigmas over parallel terminals
    python -m src.duration_test --sigmas 1.7
    python -m src.duration_test --sigmas 4.9
    python -m src.duration_test --summarize runs/analysis/duration_ring.csv runs/analysis/duration_steps10000_sigma*.csv

Bounded networks (Dec 3): the SAME rule applied to their own manipulation sweep gives k = +0.02 (all 40 hold at
every sigma; median RMSE 5.6-6.0 deg, max 7.8 deg; clean slope -0.107 / -0.081 at sigma 1.7 / 4.9):
    python -m src.duration_test --tag bounded --run-dir runs/bounded --primacy-k 0.02 --sigmas 1.7
    python -m src.duration_test --tag bounded --run-dir runs/bounded --primacy-k 0.02 --sigmas 4.9
    python -m src.duration_test --tag bounded --primacy-k 0.02 --summarize runs/analysis/duration_ring.csv runs/analysis/duration_bounded_sigma*.csv
"""
import argparse
import csv
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import wilcoxon

from src.task import TASK_CONFIG, make_trials, n_steps, ori_diff_deg, vec_to_ori
from src.rnn import estimate_vec, trials_to_torch
from src.kernels import fit_kernel, pk_slope
from src.population import POP_CONFIG, fit_tuning, population_vector
from src.manipulations import MANIP_CONFIG, manipulated_rnn, s_unit_of
from src.ring_network import RingNetwork, EQUIV_DRIVES
from src.ring_sweep import SWEEP_CONFIG, write_csv
from src.noise_kernels import read_classify
from src.train import load_run, run_path

DUR_CONFIG = dict(
    frame_ms=[250.0, 500.0, 1000.0, 2000.0],
    rnn_drives={"baseline": 0.0, "primacy": 0.01},                       # k, in units of s_unit
    ring_drives={"baseline": EQUIV_DRIVES["~uniform"], "primacy": EQUIV_DRIVES["primacy"]},   # I0
    n_trials=MANIP_CONFIG["n_trials"],          # 2000: same trials as src.manipulations
    ring_trials=MANIP_CONFIG["ring_trials"],    # 1000
    trial_seed=MANIP_CONFIG["trial_seed"],
    noise_seed=MANIP_CONFIG["noise_seed"],
    holds_max_rmse=10.0,
    steps_budget=225_000,   # trials x time steps per forward chunk (= 1000 trials at 250 ms, as before)
    pvi_ratio=1.87,         # R(8)/R(4) of the perfect vector integrator (Week 2), duration-independent
)


def task_cfg(frame_ms):
    """The task config with only the frame duration changed."""
    return dict(TASK_CONFIG, frame_ms=float(frame_ms))


def frame_end_idx(tc):
    """Time index of the last step of each frame (x[:, t] is the state after input t was applied)."""
    spf = int(round(tc["frame_ms"] / tc["dt_ms"]))
    return np.arange(1, tc["n_frames"] + 1) * spf - 1


def chunk_for(tc, cfg=DUR_CONFIG):
    """Trials per forward pass, so memory stays at the 250 ms level (1000 trials) for long trials."""
    return max(1, cfg["steps_budget"] // n_steps(tc))


@torch.no_grad()
def estimates_deg(model, trials, sigma_eval, chunk, cfg=DUR_CONFIG):
    """Final estimates (deg). Same code path and noise seed as src.manipulations.eval_net."""
    u, _, mask = trials_to_torch(trials)
    gen = torch.Generator().manual_seed(cfg["noise_seed"])
    return np.concatenate([vec_to_ori(estimate_vec(model(u[i:i + chunk], sigma=sigma_eval, noise_gen=gen)["y"],
                                                   mask).numpy())
                           for i in range(0, len(u), chunk)])


def behaviour(model, trials, sigma_eval, chunk, cfg=DUR_CONFIG):
    """RMSE (deg), kernel (8,) and PK slope on the given trials."""
    est = estimates_deg(model, trials, sigma_eval, chunk, cfg)
    rmse = float(np.sqrt(np.mean(ori_diff_deg(est, trials["target_deg"]) ** 2)))
    beta = fit_kernel(trials["frames_deg"], est)
    return rmse, beta, float(pk_slope(beta))


@torch.no_grad()
def rates_at(model, trials, idx, chunk):
    """Noise-free rates at the given time indices only -> (n_trials, len(idx), N). Keeps memory small."""
    u, _, _ = trials_to_torch(trials)
    return np.concatenate([model(u[i:i + chunk])["r"][:, idx].double().numpy() for i in range(0, len(u), chunk)])


def amplitude_growth(model, tc, cfg=DUR_CONFIG, pop=POP_CONFIG):
    """Decoded population amplitude at each frame end (mean over test trials) and R(8)/R(4).

    Same pipeline as Week 2 (src.population.analyse): cosine tuning fitted at stimulus end on separate
    trials, debiased population vector on held-out trials, noise-free.
    """
    idx = frame_end_idx(tc)
    chunk = chunk_for(tc, cfg)
    fit = make_trials(pop["n_fit"], rng=np.random.default_rng(pop["fit_seed"]), cfg=tc)
    test = make_trials(pop["n_test"], rng=np.random.default_rng(pop["test_seed"]), cfg=tc)
    pref, depth, _ = fit_tuning(rates_at(model, fit, idx, chunk)[:, -1], fit["target_deg"])
    R = np.abs(population_vector(rates_at(model, test, idx, chunk), pref, depth)).mean(0)      # (8,)
    return float(R[7] / R[3]), R


def evaluate_conditions(net_info, drives, make_model, sigma_evals, n_trials, cfg=DUR_CONFIG):
    """All drive x duration x sigma_eval conditions for one network -> list of CSV rows."""
    rows = []
    for drive_name, v in drives.items():
        m = make_model(v)
        for f in cfg["frame_ms"]:
            tc = task_cfg(f)
            trials = make_trials(n_trials, rng=np.random.default_rng(cfg["trial_seed"]), cfg=tc)
            chunk = chunk_for(tc, cfg)
            amp_ratio, R = amplitude_growth(m, tc, cfg)
            for se in sigma_evals:
                rmse, beta, slope = behaviour(m, trials, se, chunk, cfg)
                row = dict(net_info, drive=drive_name, drive_value=v, frame_ms=f, sigma_eval=se, rmse=rmse,
                           slope=slope, holds=rmse < cfg["holds_max_rmse"], amp_ratio=amp_ratio, amp_end=R[7])
                row.update({f"k{i + 1}": float(b) for i, b in enumerate(beta)})
                rows.append(row)
    return rows


def run_ring(cfg=DUR_CONFIG):
    out = os.path.join(SWEEP_CONFIG["out_dir"], "duration_ring.csv")
    t0 = time.time()
    rows = evaluate_conditions(dict(net="ring", sigma=float("nan"), seed=-1), cfg["ring_drives"],
                               lambda I0: RingNetwork(I0), [0.0], cfg["ring_trials"], cfg)
    write_csv(rows, out)
    print(f"ring done ({(time.time() - t0) / 60:.1f} min); saved {out}")
    return rows


def run_rnns(tag, sigmas, run_dir, cfg=DUR_CONFIG):
    cls = [c for c in read_classify(tag) if c["learned"] and (sigmas is None or c["sigma"] in sigmas)]
    suffix = "" if sigmas is None else "_sigma" + "-".join(f"{s:g}" for s in sigmas)
    out = os.path.join(SWEEP_CONFIG["out_dir"], f"duration_{tag}{suffix}.csv")
    rows, t0 = [], time.time()
    for i, c in enumerate(cls):
        model, ck = load_run(run_path(c["sigma"], int(c["seed"]), run_dir))
        su = s_unit_of(model)                                       # measured at 250 ms, as in src.manipulations
        info = dict(net="rnn", sigma=c["sigma"], seed=int(c["seed"]), s_unit=su)
        rows += evaluate_conditions(info, cfg["rnn_drives"],
                                    lambda k: manipulated_rnn(model, "a_drive", k, su),
                                    sorted({0.0, float(ck["sigma"])}), cfg["n_trials"], cfg)
        write_csv(rows, out)                                        # save after every network
        print(f"[{i + 1}/{len(cls)}] sigma {c['sigma']:g} seed {int(c['seed']):2d} done "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    print(f"saved {out}")
    return rows


def load_rows(paths):
    num = {"sigma", "seed", "s_unit", "drive_value", "frame_ms", "sigma_eval", "rmse", "slope", "amp_ratio",
           "amp_end"} | {f"k{i}" for i in range(1, 9)}
    return [{k: (float(v) if k in num else (v == "True" if k == "holds" else v)) for k, v in r.items()}
            for p in paths for r in csv.DictReader(open(p))]


def summarize(rows, tag, cfg=DUR_CONFIG):
    frames = cfg["frame_ms"]
    rnn = [r for r in rows if r["net"] == "rnn"]
    ring = [r for r in rows if r["net"] == "ring"]
    sigmas = sorted({r["sigma"] for r in rnn})
    sel = lambda rs, **kw: [r for r in rs if all(r[k] == v for k, v in kw.items())]

    print("\nMedian PK slope (+ recency / - primacy) [holds/n], then median R(8)/R(4). PVI ratio = 1.87 at every duration.")
    for drive in ("baseline", "primacy"):
        print(f"\n  drive = {drive}   (frame ms: " + " | ".join(f"{f:g}" for f in frames) + ")")
        if ring:
            g = [sel(ring, drive=drive, frame_ms=f)[0] for f in frames]
            print("    ring        slope: " + " ".join(f"{r['slope']:+.3f}[{int(r['holds'])}/1]" for r in g)
                  + "   R8/R4: " + " ".join(f"{r['amp_ratio']:.2f}" for r in g))
        for sg in sigmas:
            for se_name, se in (("clean", 0.0), ("own", sg)):
                if se_name == "own" and sg == 0.0:
                    continue
                g = [sel(rnn, sigma=sg, drive=drive, frame_ms=f, sigma_eval=se) for f in frames]
                print(f"    σ {sg:3g} {se_name:5s} slope: "
                      + " ".join(f"{np.median([r['slope'] for r in x]):+.3f}[{sum(r['holds'] for r in x)}/{len(x)}]"
                                 for x in g)
                      + "   R8/R4: " + " ".join(f"{np.median([r['amp_ratio'] for r in x]):.2f}" for x in g))

    print(f"\nPaired change slope({frames[-1]:g} ms) - slope({frames[0]:g} ms), clean, networks where both hold "
          "(Wilcoxon signed-rank):")
    for drive in ("baseline", "primacy"):
        if ring:
            a, b = (sel(ring, drive=drive, frame_ms=f)[0] for f in (frames[0], frames[-1]))
            print(f"  {drive:8s} ring : {b['slope'] - a['slope']:+.3f}")
        for sg in sigmas:
            d = []
            for seed in sorted({r["seed"] for r in sel(rnn, sigma=sg)}):
                a = sel(rnn, sigma=sg, seed=seed, drive=drive, frame_ms=frames[0], sigma_eval=0.0)[0]
                b = sel(rnn, sigma=sg, seed=seed, drive=drive, frame_ms=frames[-1], sigma_eval=0.0)[0]
                if a["holds"] and b["holds"]:
                    d.append(b["slope"] - a["slope"])
            p = wilcoxon(d).pvalue if len(d) >= 6 else float("nan")
            print(f"  {drive:8s} σ {sg:3g}: median {np.median(d) if d else float('nan'):+.3f}, "
                  f"{sum(x > 0 for x in d)}/{len(d)} toward recency, p = {p:.2g}")

    fig, ax = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    colors = plt.cm.viridis(np.linspace(0, 0.85, max(1, len(sigmas))))
    for j, drive in enumerate(("baseline", "primacy")):
        for sg, col in zip(sigmas, colors):
            g = [sel(rnn, sigma=sg, drive=drive, frame_ms=f, sigma_eval=0.0) for f in frames]
            ok = np.array([np.mean([r["holds"] for r in x]) >= 0.5 for x in g])
            for i, key in enumerate(("slope", "amp_ratio")):
                med = np.array([np.median([r[key] for r in x]) for x in g])
                ax[i, j].plot(frames, med, "-", color=col, lw=1, alpha=0.6)
                ax[i, j].plot(np.array(frames)[ok], med[ok], "o", color=col, ms=4, label=f"RNN σ_train = {sg:g}")
                ax[i, j].plot(np.array(frames)[~ok], med[~ok], "x", color=col, ms=6)
        if ring:
            g = [sel(ring, drive=drive, frame_ms=f)[0] for f in frames]
            for i, key in enumerate(("slope", "amp_ratio")):
                ax[i, j].plot(frames, [r[key] for r in g], "k--s", ms=4, lw=1.5,
                              label=f"hand-built ring (I0 = {g[0]['drive_value']:+.3f})")
        ax[0, j].axhline(0, color="gray", lw=0.8)
        ax[1, j].axhline(cfg["pvi_ratio"], color="gray", lw=0.8, ls=":", label="PVI (1.87)")
        ax[0, j].set_title(f"{drive} drive (RNN k = {cfg['rnn_drives'][drive]:+g})")
        ax[1, j].set_xscale("log", base=2)
        ax[1, j].set_xticks(frames)
        ax[1, j].set_xticklabels([f"{f:g}" for f in frames])
        ax[1, j].set_xlabel("frame duration (ms); trained at 250 ms")
    ax[0, 0].set_ylabel("PK slope, σ_eval = 0\n(+ recency / − primacy)")
    ax[1, 0].set_ylabel("amplitude growth R(8)/R(4)")
    ax[1, 1].legend(fontsize=7)
    fig.suptitle("Duration test: median over networks (× = performance fails in most networks, RMSE ≥ 10°)",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fp = os.path.join("figures", f"fig08_duration_{tag}.png")
    fig.savefig(fp, dpi=150)
    print(f"saved {fp}")


class _PerfectIntegratorPop(torch.nn.Module):
    """Test network: rates are linear in the running SUM of the inputs (a perfect vector integrator)."""

    def __init__(self, n=64, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        ang = torch.rand(n, generator=g, dtype=torch.float64) * 2 * np.pi
        self.U = torch.stack([torch.cos(ang), torch.sin(ang)], 1)                    # (n, 2) preferred directions

    def forward(self, u, sigma=0.0, noise_gen=None):
        S = torch.cumsum(u.double(), dim=1)                                          # (B, T, 2) running sum
        return dict(r=5.0 + 0.01 * S @ self.U.T, y=S)


def _self_test(tag="steps10000", run_dir="runs", cfg=DUR_CONFIG):
    t0 = time.time()
    # 1) Task: trial length per duration, frame ends, and identical frames at every duration (paired design).
    ref = make_trials(50, rng=np.random.default_rng(3), cfg=task_cfg(250))
    for f, T in zip(cfg["frame_ms"], (225, 425, 825, 1625)):
        tc = task_cfg(f)
        tr = make_trials(50, rng=np.random.default_rng(3), cfg=tc)
        assert n_steps(tc) == T and tr["inputs"].shape == (50, T, 2), (f, n_steps(tc))
        assert np.array_equal(tr["frames_deg"], ref["frames_deg"])
        idx = frame_end_idx(tc)
        assert idx[-1] == int(np.argmax(tr["response_mask"])) - 1                    # last stimulus step
        assert np.allclose(tr["inputs"][:, idx], tr["frames_vec"])                    # each index is inside its frame
    assert TASK_CONFIG["frame_ms"] == 250.0                                           # default untouched
    print("  1) task: 225/425/825/1625 steps, same frames at every duration, frame ends correct")

    # 2) Perfect integrator: exact answer, flat kernel, and R(8)/R(4) identical at every duration.
    pvi = _PerfectIntegratorPop()
    ratios = []
    for f in cfg["frame_ms"]:
        tc = task_cfg(f)
        tr = make_trials(500, rng=np.random.default_rng(4), cfg=tc)
        rmse, beta, slope = behaviour(pvi, tr, 0.0, chunk_for(tc, cfg), cfg)
        # float32 inputs -> ~1e-5 deg rounding error, hence 1e-3 (not 0)
        assert rmse < 1e-3 and abs(slope) < 2e-3 and np.allclose(beta, 1 / 8, atol=2e-3), (f, rmse, slope)
        ratios.append(amplitude_growth(pvi, tc, cfg)[0])
    assert np.allclose(ratios, ratios[0], rtol=1e-6), ratios
    assert abs(ratios[0] - cfg["pvi_ratio"]) < 0.05, ratios[0]
    print(f"  2) perfect integrator: RMSE 0, flat kernel, R(8)/R(4) = {ratios[0]:.3f} at all 4 durations")

    # 3) Ring at 250 ms reproduces the Dec 2 manipulation control (ring_reference.json) and Week 2's ratio 1.40.
    ctrl = {r["value"]: r for r in json.load(open(os.path.join(SWEEP_CONFIG["out_dir"], "ring_reference.json")))["control"]
            if r["manip"] == "a_drive"}
    tc = task_cfg(250)
    tr = make_trials(cfg["ring_trials"], rng=np.random.default_rng(cfg["trial_seed"]), cfg=tc)
    for name, dv in (("baseline", 0.0), ("primacy", 0.03)):
        rmse, _, slope = behaviour(RingNetwork(cfg["ring_drives"][name]), tr, 0.0, chunk_for(tc, cfg), cfg)
        assert abs(slope - ctrl[dv]["slope"]) < 1e-4 and abs(rmse - ctrl[dv]["rmse"]) < 1e-3, (name, slope, rmse)
    ring_ratio = amplitude_growth(RingNetwork(cfg["ring_drives"]["baseline"]), tc, cfg)[0]
    assert abs(ring_ratio - 1.40) < 0.03, ring_ratio
    print(f"  3) ring, 250 ms: slopes {ctrl[0.0]['slope']:+.3f} / {ctrl[0.03]['slope']:+.3f} reproduced; "
          f"R(8)/R(4) = {ring_ratio:.2f} (Week 2: 1.40)")

    # 4) RNN (sigma 0, seed 0) at 250 ms reproduces its rows in the manipulation CSV (k = 0 and k = +0.01).
    man = [r for r in csv.DictReader(open(os.path.join(SWEEP_CONFIG["out_dir"], f"manipulations_{tag}_sigma0.csv")))
           if float(r["seed"]) == 0 and r["manip"] == "a_drive" and float(r["sigma_eval"]) == 0.0]
    model, _ = load_run(run_path(0.0, 0, run_dir))
    su = s_unit_of(model)
    tr = make_trials(cfg["n_trials"], rng=np.random.default_rng(cfg["trial_seed"]), cfg=tc)
    for k in cfg["rnn_drives"].values():
        want = next(r for r in man if abs(float(r["value"]) - k) < 1e-12)
        rmse, _, slope = behaviour(manipulated_rnn(model, "a_drive", k, su), tr, 0.0, chunk_for(tc, cfg), cfg)
        assert abs(slope - float(want["slope"])) < 1e-4 and abs(rmse - float(want["rmse"])) < 1e-3, (k, slope, want)
    print("  4) RNN sigma 0 seed 0, 250 ms: manipulation results reproduced at k = 0 and k = +0.01")

    # 5) Smoke test at the longest duration: finite outputs, rates stay bounded.
    tc = task_cfg(cfg["frame_ms"][-1])
    tr = make_trials(100, rng=np.random.default_rng(6), cfg=tc)
    with torch.no_grad():
        out = manipulated_rnn(model, "a_drive", cfg["rnn_drives"]["primacy"], su)(trials_to_torch(tr)[0])
    assert torch.isfinite(out["y"]).all()
    rmse, _, slope = behaviour(model, tr, 0.0, chunk_for(tc, cfg), cfg)
    print(f"  5) {cfg['frame_ms'][-1]:g} ms smoke test: finite, max rate {out['r'].max().item():.1f} "
          f"(primacy drive); baseline RMSE {rmse:.2f} deg, slope {slope:+.3f} (100 trials, information only)")
    print(f"duration_test.py: all checks passed ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="steps10000")
    ap.add_argument("--run-dir", default="runs")
    ap.add_argument("--sigmas", type=float, nargs="+", default=None)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ring", action="store_true", help="run the hand-built ring only")
    ap.add_argument("--summarize", nargs="+", default=None, help="CSV files to merge and summarize (no new runs)")
    ap.add_argument("--primacy-k", type=float, default=None,
                    help="RNN primacy drive k (default 0.01 = softplus rule; bounded networks: 0.02)")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg = DUR_CONFIG if a.primacy_k is None else dict(DUR_CONFIG, rnn_drives={"baseline": 0.0, "primacy": a.primacy_k})
    if a.self_test:
        _self_test(a.tag, a.run_dir)
    elif a.ring:
        summarize(run_ring(), "ring")
    elif a.summarize:
        summarize(load_rows(a.summarize), a.tag, cfg)
    else:
        summarize(run_rnns(a.tag, a.sigmas, a.run_dir, cfg), a.tag, cfg)

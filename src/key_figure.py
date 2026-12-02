"""Key figure (Week 3): trained RNNs are linear integrators, yet their weighting is flexible.

Panels (each one claim):
  A  No ring: slow-point ring_fraction vs largest angular gap, 78 learned RNNs vs the hand-built ring.
  B  Plane, not ring: recovery after a radial push (0 = keeps the pushed amplitude, 1 = fully restored).
  C  Training noise sets the weighting: PK slope at the training noise vs with the noise removed.
  D  RNNs: added drive shifts the weighting (evaluated at the training noise).
  E  Ring (paper's mechanism): drive change Delta I0 shifts the weighting in the same direction.
  F  Input strength: separates RNNs from the ring only at low noise (at high training noise RNNs shift too).
PK slope sign: + = recency (late frames weigh more), - = primacy.

Inputs (all produced earlier in Week 3, runs/analysis/):
  ring_sweep_steps10000.csv, classify_steps10000.csv, noise_kernels_steps10000.csv,
  manipulations_steps10000_sigma{0,0.1,1.7,4.9}.csv
Ring reference values are recomputed here and cached in runs/analysis/ring_reference.json
(~4 min the first time; delete the file to recompute).

Colors (dataviz skill, validated): training noise = one ordinal blue ramp (light -> dark), the
hand-built ring = orange + star marker + direct text label (orange is 2.9:1 on white, so it is
never identified by color alone).

Usage (from the repo root):
    python -m src.key_figure
Output: figures/fig_key_week3.png, figures/fig_key_week3.pdf, figures/fig_key_week3_caption.txt
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from src.classify import read_ring_csv
from src.noise_kernels import read_classify
from src.manipulations import load_rows

AN = os.path.join("runs", "analysis")
SIGMAS = [0.0, 0.1, 1.7, 4.9]
BLUES = {0.0: "#84b9f3", 0.1: "#338ced", 1.7: "#1b64be", 4.9: "#0e3d7e"}   # ordinal ramp, validated
RING = "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
REF_PATH = os.path.join(AN, "ring_reference.json")


def ring_reference():
    """Ring numbers for panels A, B, E, F (cached)."""
    if os.path.exists(REF_PATH):
        return json.load(open(REF_PATH))
    from src.ring_network import RingNetwork, EQUIV_DRIVES
    from src.fixed_points import FP_CONFIG, RingDynamics, find_slow_points, summarize
    from src.dynamics_tests import run_all
    from src.manipulations import run_control
    ref = {}
    for name in ("~uniform", "primacy"):
        dyn = RingDynamics(RingNetwork(EQUIV_DRIVES[name]))
        s = summarize(dyn, find_slow_points(dyn, dict(FP_CONFIG, n_iter=1000)), FP_CONFIG)
        r = run_all(dyn)
        ref[name] = dict(ring_fraction=s["outer"]["ring_fraction"], max_gap=s["outer"]["max_gap_deg"],
                         radial_recovery=r["perturb"]["radial"]["radial_recovery"])
        print(f"ring {name}: ring_fraction {ref[name]['ring_fraction']:.2f}, gap {ref[name]['max_gap']:.0f} deg, "
              f"radial recovery {ref[name]['radial_recovery']:.2f}", flush=True)
    rows = run_control()
    ref["control"] = [dict(manip=r["manip"], value=r["value"], slope=r["slope"], rmse=r["rmse"]) for r in rows]
    json.dump(ref, open(REF_PATH, "w"), indent=1)
    return ref


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=9, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=7.5)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def ring_label(ax, x, y, text, **kw):
    ax.annotate(text, (x, y), fontsize=7, color=INK, **kw)


def main():
    ref = ring_reference()
    ring = read_ring_csv(os.path.join(AN, "ring_sweep_steps10000.csv"))
    cls = [c for c in read_classify("steps10000") if c["learned"]]
    nk = [r for r in __import__("csv").DictReader(open(os.path.join(AN, "noise_kernels_steps10000.csv")))]
    nk = [{k: float(v) if k not in ("outcome",) else v for k, v in r.items()} for r in nk]
    man = [r for s in SIGMAS for r in load_rows(os.path.join(AN, f"manipulations_steps10000_sigma{s:g}.csv"))]
    rng = np.random.default_rng(0)

    fig, axs = plt.subplots(2, 3, figsize=(11.5, 6.8))
    A, B, C, D, E, F = axs.ravel()

    # ---- A: ring geometry -------------------------------------------------------------------
    style(A, "A  No trained network forms a ring")
    A.add_patch(plt.Rectangle((0.8, 0), 0.2, 30, color=RING, alpha=0.12, lw=0))
    A.text(0.9, 4, "ring\ncriterion", fontsize=6.5, color=INK2, ha="center", va="bottom")
    n_undef = 0
    for s in SIGMAS:
        g = [r for (sg, _), r in ring.items() if sg == s and r["learned"]]
        x = np.array([r["ring_fraction@0.001"] for r in g])
        y = np.array([r["max_gap@0.001"] for r in g])
        ok = np.isfinite(x) & np.isfinite(y)
        n_undef += int((~ok).sum())
        A.scatter(x[ok], np.minimum(y[ok], 200), s=16, color=BLUES[s], edgecolor="white", lw=0.4, zorder=3)
    for name, lab in (("~uniform", "ring (uniform)"), ("primacy", "ring (primacy)")):
        A.scatter(ref[name]["ring_fraction"], ref[name]["max_gap"], marker="*", s=110, color=RING,
                  edgecolor="white", lw=0.5, zorder=4)
    ring_label(A, 1.0, 12, "hand-built\nring (×2)", xytext=(-30, 40), textcoords="offset points",
               arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    A.set(xlim=(0, 1.04), ylim=(0, 205), xlabel="ring fraction of slow points (1 = one closed curve)",
          ylabel="largest angular gap (deg, capped at 200)")
    if n_undef:
        A.text(0.02, 196, f"{n_undef} nets: no outer slow set (not shown)", fontsize=6, color=INK2, va="top")

    # ---- B: radial push recovery ------------------------------------------------------------
    style(B, "B  RNNs keep a pushed amplitude; the ring restores it")
    for i, s in enumerate(SIGMAS):
        y = np.array([c["radial_recovery"] for c in cls if c["sigma"] == s])
        B.scatter(i + rng.uniform(-0.15, 0.15, len(y)), y, s=14, color=BLUES[s], edgecolor="white", lw=0.4, zorder=3)
        B.plot([i - 0.25, i + 0.25], [np.median(y)] * 2, color=INK, lw=1.5, zorder=4)
    for name, lab in (("~uniform", "uniform"), ("primacy", "primacy")):
        yv = ref[name]["radial_recovery"]
        B.scatter(4, yv, marker="*", s=110, color=RING, edgecolor="white", lw=0.5, zorder=4)
        ring_label(B, 4, yv, lab, xytext=(7, -3), textcoords="offset points")
    B.axhline(0.5, color=INK2, ls="--", lw=0.8)
    B.text(-0.4, 0.53, "outcome-A threshold", fontsize=6.5, color=INK2)
    B.axhline(0, color=INK2, lw=0.6)
    B.set_xticks(range(5))
    B.set_xticklabels(["σ 0", "σ 0.1", "σ 1.7", "σ 4.9", "ring"])
    B.set(xlim=(-0.5, 4.9), ylim=(-0.4, 1.05), ylabel="recovery after radial push (1 s)", xlabel="training noise")

    # ---- C: kernels with / without training noise --------------------------------------------
    style(C, "C  Weighting is flat only at the training noise")
    for k, (key, lab, mk, ls) in enumerate((("slope_noisy", "at training noise", "o", "-"),
                                            ("slope_clean", "noise removed", "s", "--"))):
        means = []
        for i, s in enumerate(SIGMAS):
            y = np.array([r[key] for r in nk if r["sigma"] == s])
            xx = i + (k - 0.5) * 0.25
            C.scatter(xx + rng.uniform(-0.05, 0.05, len(y)), y, s=8, color=BLUES[s], alpha=0.6, lw=0, zorder=2)
            means.append(y.mean())
        xs = np.arange(4) + (k - 0.5) * 0.25
        C.plot(xs, means, ls=ls, color=INK, lw=1.4, marker=mk, ms=5, mfc="white" if k else INK, zorder=4, label=lab)
    C.axhline(0, color=INK2, lw=0.6)
    C.set_xticks(range(4))
    C.set_xticklabels([f"σ {s:g}" for s in SIGMAS])
    C.set(ylabel="PK slope  (+ recency / − primacy)", xlabel="training noise", ylim=(-0.03, 0.13))
    C.legend(fontsize=7, frameon=False, loc="upper left")

    # ---- D: RNN drive ------------------------------------------------------------------------
    style(D, "D  RNNs: more drive → primacy")
    for s in SIGMAS:
        g = [r for r in man if r["sigma"] == s and r["manip"] == "a_drive" and r["sigma_eval"] == s]
        vals = sorted({r["value"] for r in g})
        med = [np.median([r["slope"] for r in g if r["value"] == v]) for v in vals]
        D.plot(vals, med, color=BLUES[s], lw=2, marker="o", ms=4, label=f"σ {s:g}")
    D.axhline(0, color=INK2, lw=0.6)
    D.axvline(0, color=INK2, lw=0.6, ls=":")
    D.set(xlabel="added drive k (× per-unit state spread)", ylabel="PK slope  (+ recency / − primacy)")
    D.legend(fontsize=7, frameon=False, title="RNNs, training noise", title_fontsize=7)

    # ---- E: ring drive -----------------------------------------------------------------------
    style(E, "E  Ring (2022 mechanism): more drive → primacy")
    rc = [r for r in ref["control"] if r["manip"] == "a_drive"]
    E.plot([r["value"] for r in rc], [r["slope"] for r in rc], color=RING, lw=2, marker="*", ms=9, mec="white", mew=0.5)
    ring_label(E, rc[0]["value"], rc[0]["slope"], "hand-built ring", xytext=(8, -4), textcoords="offset points")
    E.axhline(0, color=INK2, lw=0.6)
    E.axvline(0, color=INK2, lw=0.6, ls=":")
    E.set(xlabel="drive change ΔI0 (paper units)", ylabel="PK slope  (+ recency / − primacy)")

    # ---- F: input strength -------------------------------------------------------------------
    style(F, "F  Input strength: RNNs shift only under noise")
    for s in SIGMAS:
        g = [r for r in man if r["sigma"] == s and r["manip"] == "c_input" and r["sigma_eval"] == s]
        vals = sorted({r["value"] for r in g})
        F.plot(vals, [np.median([r["slope"] for r in g if r["value"] == v]) for v in vals], color=BLUES[s], lw=2,
               marker="o", ms=4)
    rc = [r for r in ref["control"] if r["manip"] == "c_input"]
    F.plot([r["value"] for r in rc], [r["slope"] for r in rc], color=RING, lw=2, marker="*", ms=9, mec="white", mew=0.5)
    ring_label(F, rc[-1]["value"], rc[-1]["slope"], "ring", xytext=(6, -2), textcoords="offset points")
    F.set_xscale("log")
    xt = [0.25, 0.5, 1, 2, 4]
    F.set_xticks(xt)
    F.set_xticklabels([f"{v:g}" for v in xt])
    F.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    F.axhline(0, color=INK2, lw=0.6)
    F.set(xlabel="input scale s (× trained input weights)", ylabel="PK slope  (+ recency / − primacy)")

    handles = [plt.Line2D([], [], color=BLUES[s], marker="o", lw=0, ms=6, label=f"RNN, σ_train = {s:g}") for s in SIGMAS]
    handles.append(plt.Line2D([], [], color=RING, marker="*", lw=0, ms=10, label="hand-built ring (positive control)"))
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.0, w_pad=1.5)
    os.makedirs("figures", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join("figures", f"fig_key_week3.{ext}"), dpi=200)
    n = {s: sum(c["sigma"] == s for c in cls) for s in SIGMAS}
    caption = (
        "Trained RNNs solve circular averaging as linear vector integrators, yet their temporal weighting is "
        "flexible. Leaky softplus RNNs (N = 128) trained on the 8-frame task of Esnaola-Acebes, Roxin & Wimmer "
        f"(2022) at four state-noise levels (n = {n[0.0]}, {n[0.1]}, {n[1.7]}, {n[4.9]} learned networks; 2 of 20 at "
        "sigma = 4.9 diverged and are excluded). Orange stars: hand-built 200-neuron ring attractor (paper Eq. 3, "
        "noise-free, noise-equivalent uniform and primacy drives). "
        "(A) Slow points (Sussillo & Barak search, input off) of no RNN lie on a closed curve of constant radius "
        "(spread of radii and/or large angular gaps); only the hand-built ring meets the pre-registered ring "
        "criterion (shaded). "
        "(B) After a 20 % radial push, RNNs keep the new amplitude (recovery ~ 0; negative = self-amplifying at "
        "high noise), whereas the ring pulls it back. "
        "(C) At their own training noise all networks weight frames uniformly; removing the noise reveals a "
        "recency bias that grows with training noise. "
        "(D) Adding a uniform drive to all units shifts RNN weighting from recency to primacy, in the same "
        "direction as the excitatory drive I0 shifts the ring model (E). "
        "(F) Scaling the input (0.5x to 2x) shifts the ring toward recency (+0.20) but barely changes low-noise RNNs "
        "(+0.03 to +0.04; a noise-free linear integrator's angle does not depend on input gain); at their own high "
        "training noise, RNNs shift almost as much as the ring (sigma = 4.9: +0.17), so input strength separates the "
        "two mechanisms only at low noise. D and F evaluated at each network's training noise. "
        "PK slope: + recency, - primacy. Lines: medians over networks."
    )
    open(os.path.join("figures", "fig_key_week3_caption.txt"), "w").write(caption + "\n")
    print("saved figures/fig_key_week3.png, .pdf and _caption.txt")


if __name__ == "__main__":
    main()

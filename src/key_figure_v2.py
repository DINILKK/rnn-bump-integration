"""Key figure v2 (Dec 3): the activation's curvature decides plane integrator vs ring-like dynamics.

Same seeds and training; only the activation differs (softplus vs bounded r = r_max*tanh(softplus(x)/r_max)).
Two training noises (sigma 1.7, 4.9). Orange star = hand-built 200-neuron ring (positive control).

Panels:
  A  Radial push: bounded nets restore the amplitude (like the ring), softplus nets keep it.
  B  Second slow mode at slow points: ~0 for softplus (plane), strongly negative for bounded (one slow mode).
  C  Strict ring criterion (gap < 30 deg AND ring fraction > 0.8 at v < 1e-3): ring passes, 2/40 bounded, 0 softplus.
  D  Kernel shift under drive / gain / input (clean evaluation): input strength separates the families.
  E  Duration test at the primacy drive: bounded nets flip to recency like the ring; softplus nets grow primacy.
  F  Rates relative to r_max: bounded nets never approach the ceiling.
PK slope sign: + = recency, - = primacy.

Inputs (no new simulations; all in runs/analysis/):
  classify_{steps10000,bounded}.csv, ring_sweep_{steps10000,bounded}.csv,
  manipulations_{steps10000,bounded}_sigma{1.7,4.9}.csv, duration_{steps10000,bounded}_sigma{1.7,4.9}.csv,
  duration_ring.csv, rate_stats_{steps10000,bounded}.csv, ring_reference.json

Usage (repo root, venv active):
    python -m src.key_figure_v2
Output: figures/fig_key_v2.png, figures/fig_key_v2.pdf, figures/fig_key_v2_caption.txt
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms
import numpy as np

AN = os.path.join("runs", "analysis")
SIGMAS = [1.7, 4.9]
FAMS = ["steps10000", "bounded"]                       # file tags: softplus, bounded
FAM_NAME = {"steps10000": "softplus", "bounded": "bounded"}
COL = {("steps10000", 1.7): "#5b9ee6", ("steps10000", 4.9): "#0e3d7e",   # blue family (light/dark = sigma)
       ("bounded", 1.7): "#b07fd8", ("bounded", 4.9): "#5a2185"}         # purple family
RING = "#f47230"
INK, INK2 = "#191919", "#666666"
R_MAX = {1.7: 190.23, 4.9: 335.83}                     # written rule, fixed before bounded training (Dec 2)
PRIMACY_K = {"steps10000": 0.01, "bounded": 0.02}       # written rule per family (duration test)
GAP_MAX, FRAC_MIN, V = 30.0, 0.8, "0.001"              # frozen ring criterion at v < 1e-3
GROUPS = [(f, s) for f in FAMS for s in SIGMAS]
RNG = np.random.default_rng(0)
# Ring lambda2 (median over outer slow points, v < 1e-3, per 2.25-s trial): printed by the fixed_points
# self-test (python -m src.fixed_points), not cached in runs/analysis/. Re-run the self-test to check.
RING_LAM2 = {"~uniform": -0.78, "primacy": -6.07}
RING_DRIVE_LABEL = {"~uniform": "uniform drive", "primacy": "primacy drive"}


# ---------------------------------------------------------------- data loading
def read(name):
    """CSV -> list of dicts; numbers as float, 'True'/'False' as bool, other text kept."""
    def conv(v):
        if v in ("True", "False"):
            return v == "True"
        try:
            return float(v) if v != "" else float("nan")
        except ValueError:
            return v
    return [{k: conv(v) for k, v in r.items()} for r in csv.DictReader(open(os.path.join(AN, name)))]


def learned(rows, s):
    return [r for r in rows if r["sigma"] == s and r["learned"]]


def slope_shift(rows, manip, lo, hi):
    """Per network: PK slope at `hi` minus at `lo` (clean evaluation, sigma_eval = 0)."""
    d = {}
    for r in rows:
        if r["manip"] == manip and r["sigma_eval"] == 0.0 and r["value"] in (lo, hi):
            d.setdefault(r["seed"], {})[r["value"]] = r["slope"]
    return np.array([v[hi] - v[lo] for v in d.values() if lo in v and hi in v])


# ---------------------------------------------------------------- styling
def style(ax, letter, title):
    ax.set_title(title, loc="left", fontsize=8, color=INK, pad=4)
    ax.text(-0.2, 1.1, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=7, colors=INK2)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)


def strip(ax, x, y, color, hollow=False, size=9):
    """Jittered points plus a black median tick."""
    xx = x + RNG.uniform(-0.12, 0.12, len(y))
    ax.scatter(xx, y, s=size, lw=0.6 if hollow else 0.3, zorder=3,
               facecolor="white" if hollow else color, edgecolor=color if hollow else "white")
    ax.plot([x - 0.22, x + 0.22], [np.median(y)] * 2, color=INK, lw=1.4, zorder=4)


def group_ticks(ax, ring=False):
    """Ticks 'σ 1.7 | σ 4.9' with the family name written once under each pair (and 'ring' if present)."""
    ax.set_xticks(range(5 if ring else 4))
    ax.set_xticklabels([f"σ {s:g}" for _, s in GROUPS] + (["ring"] if ring else []))
    tr = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    for x, f in ((0.5, "steps10000"), (2.5, "bounded")):
        ax.text(x, -0.19, FAM_NAME[f], transform=tr, ha="center", va="top", fontsize=7, color=INK2)


# ---------------------------------------------------------------- figure
def main():
    ref = json.load(open(os.path.join(AN, "ring_reference.json")))
    cls = {f: read(f"classify_{f}.csv") for f in FAMS}
    sweep = {f: read(f"ring_sweep_{f}.csv") for f in FAMS}
    man = {(f, s): read(f"manipulations_{f}_sigma{s:g}.csv") for f, s in GROUPS}
    dur = {(f, s): [r for r in read(f"duration_{f}_sigma{s:g}.csv")
                    if r["drive"] == "primacy" and r["sigma_eval"] == 0.0] for f, s in GROUPS}
    ring_dur = [r for r in read("duration_ring.csv") if r["drive"] == "primacy"]
    rates = {f: read(f"rate_stats_{f}.csv") for f in FAMS}
    for (f, s), rows in dur.items():   # the written primacy rule must be what is in the file
        assert all(abs(r["drive_value"] - PRIMACY_K[f]) < 1e-9 for r in rows), (f, s)

    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.2))
    A, B, C, D, E, F = axs.ravel()
    n = {(f, s): len(learned(cls[f], s)) for f, s in GROUPS}

    # ---- A: radial recovery -----------------------------------------------------------
    style(A, "A", "Push: amplitude restored")
    for i, g in enumerate(GROUPS):
        strip(A, i, np.array([r["radial_recovery"] for r in learned(cls[g[0]], g[1])]), COL[g])
    for name in ("~uniform", "primacy"):
        y = ref[name]["radial_recovery"]
        A.scatter(4, y, marker="*", s=70, color=RING, edgecolor="white", lw=0.4, zorder=5)
        A.annotate(f"{RING_DRIVE_LABEL[name].split()[0]} {y:.2f}", (4, y), xytext=(4, -10 if name == "~uniform" else 6),
                   textcoords="offset points", ha="right", fontsize=6.5, color=INK2)
    A.axhline(0, color=INK2, lw=0.5)
    group_ticks(A, ring=True)
    A.set(ylabel="recovery after radial push\n(0 = keeps it, 1 = restored)", ylim=(-0.5, 1.3), xlim=(-0.5, 4.5))

    # ---- B: second slow mode ----------------------------------------------------------
    style(B, "B", "2nd mode: marginal vs stable")
    for i, g in enumerate(GROUPS):
        strip(B, i, np.array([r[f"lam2_per_trial@{V}"] for r in learned(sweep[g[0]], g[1])]), COL[g])
    for name in ("~uniform", "primacy"):
        B.scatter(4, RING_LAM2[name], marker="*", s=70, color=RING, edgecolor="white", lw=0.4, zorder=5)
        B.annotate(RING_DRIVE_LABEL[name].split()[0], (4, RING_LAM2[name]), xytext=(0, -11),
                   textcoords="offset points", ha="center", fontsize=6.5, color=INK2)
    B.axhline(0, color=INK2, lw=0.5)
    group_ticks(B, ring=True)
    B.set(ylabel="2nd slowest eigenvalue λ₂\n(per 2.25-s trial; 0 = marginal)", ylim=(-10.5, 1.5), xlim=(-0.5, 4.5))

    # ---- C: ring criterion ------------------------------------------------------------
    n_pass = {}
    for g in GROUPS:
        rows = learned(sweep[g[0]], g[1])
        x = np.array([r[f"ring_fraction@{V}"] for r in rows])
        y = np.array([r[f"max_gap@{V}"] for r in rows])
        n_pass[g] = int(np.sum((x > FRAC_MIN) & (y < GAP_MAX)))
        ok = np.isfinite(x) & np.isfinite(y)
        C.scatter(x[ok], np.minimum(y[ok], 150), s=9, color=COL[g], edgecolor="white", lw=0.3, zorder=3)
    nb = n_pass[("bounded", 1.7)] + n_pass[("bounded", 4.9)]
    ns = n_pass[("steps10000", 1.7)] + n_pass[("steps10000", 4.9)]
    style(C, "C", f"Ring test: {nb}/{n[('bounded', 1.7)] + n[('bounded', 4.9)]} bounded pass")
    C.add_patch(plt.Rectangle((FRAC_MIN, 0), 1.05 - FRAC_MIN, GAP_MAX, color=RING, alpha=0.12, lw=0, zorder=1))
    for name in ("~uniform", "primacy"):
        C.scatter(ref[name]["ring_fraction"], ref[name]["max_gap"], marker="*", s=70, color=RING,
                  edgecolor="white", lw=0.4, zorder=5)
    C.text(0.83, 140, "shaded =\nring criterion", fontsize=6.5, color=INK2, ha="right", va="top")
    C.set(xlim=(0, 1.05), ylim=(0, 155), xlabel="ring fraction of slow points",
          ylabel="largest angular gap (deg,\ncapped at 150)")

    # ---- D: kernel shift per manipulation ---------------------------------------------
    style(D, "D", "Input: bounded nets respond like ring")
    manips = [("a_drive", -0.01, 0.01, "drive"), ("b_gain", 0.98, 1.02, "gain"),
              ("c_input", 0.5, 2.0, "input")]
    ring_ctrl = {(r["manip"], r["value"]): r["slope"] for r in ref["control"]}
    ring_span = {"a_drive": (-0.03, 0.03), "b_gain": (0.98, 1.02), "c_input": (0.5, 2.0)}
    for j, (m, lo, hi, _) in enumerate(manips):
        for k, g in enumerate(GROUPS):
            x = j + (k - 1.5) * 0.17
            y = slope_shift(man[g], m, lo, hi)
            D.scatter(x + RNG.uniform(-0.03, 0.03, len(y)), y, s=5, color=COL[g], lw=0, alpha=0.8, zorder=3)
            D.plot([x - 0.07, x + 0.07], [np.median(y)] * 2, color=INK, lw=1.2, zorder=4)
        a, b = ring_span[m]
        D.scatter(j + 0.43, ring_ctrl[(m, b)] - ring_ctrl[(m, a)], marker="*", s=70, zorder=5, lw=0.8,
                  facecolor="white" if m == "a_drive" else RING, edgecolor=RING)
    D.axhline(0, color=INK2, lw=0.5)
    D.set_xticks(range(3))
    D.set_xticklabels([t for *_, t in manips])
    D.set(ylabel="change in PK slope\n(+ toward recency)", xlim=(-0.5, 2.6))

    # ---- E: duration test -------------------------------------------------------------
    style(E, "E", "Long frames: bounded → recency")
    frames = [250.0, 500.0, 1000.0, 2000.0]
    for g in GROUPS:
        med = [np.median([r["slope"] for r in dur[g] if r["frame_ms"] == t]) for t in frames]
        hold = [np.mean([r["holds"] for r in dur[g] if r["frame_ms"] == t]) >= 0.5 for t in frames]
        E.plot(frames, med, color=COL[g], lw=1.4, zorder=3)
        E.scatter(frames, med, s=16, zorder=4, lw=1.0, edgecolor=COL[g],
                  facecolor=[COL[g] if h else "white" for h in hold])
    rd = sorted(ring_dur, key=lambda r: r["frame_ms"])
    E.plot([r["frame_ms"] for r in rd], [r["slope"] for r in rd], color=RING, lw=1.4, zorder=3)
    E.scatter([r["frame_ms"] for r in rd], [r["slope"] for r in rd], marker="*", s=70, zorder=5, lw=0.8,
              edgecolor=RING, facecolor=[RING if r["holds"] else "white" for r in rd])
    E.axhline(0, color=INK2, lw=0.5)
    E.set_xscale("log")
    E.set_xticks(frames)
    E.set_xticklabels(["250", "500", "1000", "2000"])
    E.minorticks_off()
    E.set(xlabel="frame duration (ms)", ylabel="PK slope at primacy drive\n(+ recency / − primacy)",
          ylim=(-0.65, 0.85))
    E.text(260, 0.8, "open = median fails\nRMSE < 10°", fontsize=6.5, color=INK2, va="top")

    # ---- F: rates vs r_max ------------------------------------------------------------
    style(F, "F", "Rates stay below the ceiling")
    for i, g in enumerate(GROUPS):
        rows = [r for r in rates[g[0]] if r["sigma"] == g[1]]
        strip(F, i - 0.15, np.array([r["p99"] for r in rows]) / R_MAX[g[1]], COL[g])
        strip(F, i + 0.15, np.array([r["max"] for r in rows]) / R_MAX[g[1]], COL[g], hollow=True)
    F.axhline(1.0, color=INK, lw=0.8, ls="--")
    F.text(3.45, 3.1, "-- r_max", fontsize=6.5, color=INK, ha="right", va="top")
    F.axhline(0.58, color=INK2, lw=0.6, ls=":")
    F.text(3.45, 2.8, "··· 10 % squeeze", fontsize=6.5, color=INK2, ha="right", va="top")
    F.text(3.45, 2.5, "filled: 99th pct.\nopen: max", fontsize=6.5, color=INK2, ha="right", va="top")
    group_ticks(F)
    F.set(ylabel="firing rate / r_max", ylim=(0, 3.2), xlim=(-0.5, 3.5))

    handles = [plt.Line2D([], [], color=COL[g], marker="o", lw=0, ms=5,
                          label=f"{FAM_NAME[g[0]]}, σ {g[1]:g} (n = {n[g]})") for g in GROUPS]
    handles.append(plt.Line2D([], [], color=RING, marker="*", lw=0, ms=8, label="hand-built ring"))
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.6, w_pad=1.0)

    os.makedirs("figures", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join("figures", f"fig_key_v2.{ext}"), dpi=300)
    open(os.path.join("figures", "fig_key_v2_caption.txt"), "w").write(caption(n, n_pass) + "\n")
    print("ring-criterion passes:", {f"{FAM_NAME[f]} {s:g}": v for (f, s), v in n_pass.items()})
    print("saved figures/fig_key_v2.png, .pdf and _caption.txt")
    return fig


def caption(n, n_pass):
    return (
        "A mildly saturating activation turns trained plane integrators into ring-like networks. "
        "Leaky RNNs (N = 128) trained on the 8-frame circular-averaging task of Esnaola-Acebes, Roxin & Wimmer "
        "(2022) at state noise sigma = 1.7 and 4.9, with the same seeds and training; only the activation differs: "
        "softplus vs bounded r = r_max tanh(softplus(x)/r_max), r_max fixed by a written rule before training "
        f"(190 and 336). Learned networks: softplus n = {n[('steps10000', 1.7)]}, {n[('steps10000', 4.9)]}; "
        f"bounded n = {n[('bounded', 1.7)]}, {n[('bounded', 4.9)]}. Orange stars: hand-built 200-neuron ring "
        "attractor (paper Eq. 3; noise-free, noise-equivalent drives). Black ticks: medians over networks. "
        "(A) Recovery 1 s after a 20 % radial push (ring: 0.78 at the uniform drive, 0.97 at the primacy drive; one network at two drives). "
        "(B) Second-slowest Jacobian eigenvalue at the slow points (median over slow points, v < 1e-3, in units of one 2.25-s trial). Softplus: ~0, i.e. a second marginal direction (a plane). Bounded: clearly stable (-6 to -8). Ring: -0.78 at the uniform drive and -6.07 at the primacy drive (fixed_points self-test), so at the uniform drive the bounded networks are more strongly stable off the ring than the ring itself. "
        "(C) Pre-registered ring criterion (shaded: largest gap < 30 deg and ring fraction > 0.8, v < 1e-3): "
        f"passed by the ring, {n_pass[('bounded', 1.7)] + n_pass[('bounded', 4.9)]} bounded and "
        f"{n_pass[('steps10000', 1.7)] + n_pass[('steps10000', 4.9)]} softplus networks; bounded networks are "
        "ring-like but not clean continuous attractors (gaps 30-45 deg, phase drift 1-2 deg/s vs 0.03 for the ring). "
        "(D) Change in PK slope between the ends of each manipulation (drive k -0.01 to +0.01, recurrent gain 0.98 to 1.02, input scale 0.5x to 2x), noise-free evaluation. RNN drive is in units "
        "of each network's state spread; the ring's drive (open star) is Delta I0 = -0.03 to +0.03 in paper units, "
        "so only its sign is comparable. Input strength shifts the bounded networks and the ring toward recency but barely changes the softplus networks; since input strength also changes the effective gain in saturating models (Shen et al. 2025), this is supporting rather than decisive evidence. "
        "(E) PK slope vs frame duration at a primacy-regime drive. The drives differ between models: for the RNNs each "
        "was fixed before the test by the same written rule, the largest drive in the manipulation sweep (D) at which "
        ">= 95 % of that family's networks still meet RMSE < 10 deg at every sigma (softplus k = +0.01, bounded "
        "k = +0.02, units of each network's state spread); the ring uses the paper's primacy drive I0 = 0.08 shifted "
        "by the noise correction -0.045 (I0 = +0.035). The 250-ms starting points therefore differ. Open markers: median network fails RMSE < 10 deg (kernel not "
        "interpreted). Amplitude growth R(8)/R(4) rises above the linear integrator's 1.87 for softplus (sigma 1.7 at "
        "1000 ms: 2.69, 15/20 networks still holding) and falls to 1.00 (saturation) for bounded networks and the ring. "
        "(F) Firing rates under training conditions relative to r_max (filled: 99th percentile, open: maximum; dotted: 0.58 r_max, where the activation compresses rates by 10 %). "
        "r_max is the ceiling later imposed on the bounded networks; the softplus networks never had one. Because "
        "r_max was defined as the median 99th-percentile rate of the softplus networks at each sigma, the softplus "
        "99th percentiles sit at 1.0 by construction. Bounded networks never reach the ceiling, so the change is not "
        "caused by hitting the cap; the remaining difference is the activation's mild curvature below it. "
        "PK slope: + recency, - primacy. Results concern trained RNNs only."
    )


if __name__ == "__main__":
    main()

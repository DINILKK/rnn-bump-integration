"""Train LeakyRNNs on the circular-averaging task.

Each step draws a FRESH batch of trials (no fixed training set), so there is no overfitting
to specific trials. A run is saved as runs/sigma{sigma}_seed{seed}.pt.

Usage (from the repo root):
    python -m src.train --seed 0 --sigma 0.1                 # one network
    python -m src.train --seeds 0-19 --sigma 0.1             # 20 seeds, one after another
    python -m src.train --seed 0 --sigma 0.1 --steps 300     # quick smoke test
    python -m src.train --seeds 0-19 --sigma 1.7 --bounded   # bounded activation (Dec 2) -> runs/bounded/
"""
import argparse
import os
import time

import numpy as np
import torch

from src.task import TASK_CONFIG, make_trials
from src.rnn import RNN_CONFIG, LeakyRNN, bounded_config, cosine_loss, trials_to_torch

TRAIN_CONFIG = dict(
    n_steps=10000,      # plan: ~5-10k; we check the plateau afterwards (see plateau_check)
    batch_size=128,
    lr=1e-4,           # DEVIATION from plan (1e-3): at 1e-3 softplus activity explodes within ~30 steps.
    grad_clip=1.0,     # max gradient norm. Our choice; guards against rare exploding gradients.
    sigma_train=0.1,   # state-noise level during training (provisional "one noise level")
    log_every=100,
    out_dir="runs",
)
BOUNDED_OUT_DIR = os.path.join("runs", "bounded")    # bounded runs never overwrite softplus runs


def run_path(sigma, seed, out_dir=TRAIN_CONFIG["out_dir"]):
    return os.path.join(out_dir, f"sigma{sigma:g}_seed{seed}.pt")


def plateau_check(losses, window=1000):
    """Relative change of the mean loss between the last two windows. Small (< ~0.02) = plateaued."""
    if len(losses) < 2 * window:
        return float("nan")
    last, prev = np.mean(losses[-window:]), np.mean(losses[-2 * window:-window])
    return (prev - last) / prev


def train_one(seed, sigma, cfg=TRAIN_CONFIG, device=None, verbose=True, rnn_cfg=RNN_CONFIG):
    """Train one network. Returns (model, history dict). Also saves a checkpoint (with its rnn_cfg)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    model = LeakyRNN(rnn_cfg, seed=seed).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    task_rng = np.random.default_rng(10_000 + seed)                   # trial stream, separate from init
    noise_gen = torch.Generator(device=device).manual_seed(20_000 + seed)

    losses, rates = [], []
    t0 = time.time()
    for step in range(1, cfg["n_steps"] + 1):
        u, target, mask = trials_to_torch(make_trials(cfg["batch_size"], rng=task_rng), device)
        out = model(u, sigma=sigma, noise_gen=noise_gen)
        loss = cosine_loss(out["y"], target, mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        losses.append(loss.item())
        rates.append(out["r"][:, -1].mean().item())                  # mean rate at trial end (blow-up monitor)
        if verbose and (step % cfg["log_every"] == 0 or step == 1):
            # 1 - cos(err) -> err in doubled space -> halve for orientation degrees
            mean_loss = np.mean(losses[-cfg["log_every"]:])
            err_deg = np.rad2deg(np.arccos(np.clip(1 - mean_loss, -1, 1))) / 2
            print(f"  seed {seed} step {step:5d}  loss {mean_loss:.4f}  (~{err_deg:.1f} deg)  "
                  f"rate@end {rates[-1]:.3g}  {time.time() - t0:.0f}s", flush=True)
            if not np.isfinite(rates[-1]) or rates[-1] > 1e6:
                print("  WARNING: activity has exploded (rate > 1e6); this run is not usable.", flush=True)

    history = dict(losses=np.array(losses), rates_end=np.array(rates), plateau=plateau_check(losses), seconds=time.time() - t0)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    torch.save(dict(state_dict=model.cpu().state_dict(), rnn_config=dict(rnn_cfg), task_config=TASK_CONFIG,
                    train_config=cfg, seed=seed, sigma=sigma, history=history),
               run_path(sigma, seed, cfg["out_dir"]))
    if verbose:
        print(f"  saved {run_path(sigma, seed, cfg['out_dir'])}  final loss {np.mean(losses[-100:]):.4f}  "
              f"plateau rel. change {history['plateau']:.3f}")
    return model, history


def load_run(path):
    """Load a saved run -> (model on CPU in eval mode, checkpoint dict)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = LeakyRNN(ckpt["rnn_config"], seed=ckpt["seed"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def _parse_seeds(text):
    """'0-19' -> [0..19]; '3' -> [3]; '0,4,7' -> [0, 4, 7]."""
    if "-" in text:
        a, b = text.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(s) for s in text.split(",")]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=str, default=None, help="single seed, e.g. 0")
    p.add_argument("--seeds", type=str, default=None, help="range or list, e.g. 0-19 or 0,3,5")
    p.add_argument("--sigma", type=float, default=TRAIN_CONFIG["sigma_train"])
    p.add_argument("--steps", type=int, default=TRAIN_CONFIG["n_steps"])
    p.add_argument("--lr", type=float, default=TRAIN_CONFIG["lr"])
    p.add_argument("--bounded", action="store_true", help="bounded activation, r_max from the Dec 2 rule")
    args = p.parse_args()
    seeds = _parse_seeds(args.seeds or args.seed or "0")
    cfg = dict(TRAIN_CONFIG, n_steps=args.steps, lr=args.lr)
    rnn_cfg = RNN_CONFIG
    if args.bounded:
        rnn_cfg = bounded_config(args.sigma)
        cfg["out_dir"] = BOUNDED_OUT_DIR
        print(f"bounded activation, r_max = {rnn_cfg['r_max']}, checkpoints in {cfg['out_dir']}/")
    for s in seeds:
        path = run_path(args.sigma, s, cfg["out_dir"])
        # Skip only if a run with the SAME number of steps exists (smoke tests get overwritten).
        if os.path.exists(path) and {k: load_run(path)[1]["train_config"][k] for k in ("n_steps", "lr")} == \
                dict(n_steps=args.steps, lr=args.lr):
            print(f"skip {path} (exists, same steps and lr)")
            continue
        train_one(s, args.sigma, cfg, rnn_cfg=rnn_cfg)

"""Run the Week 3 noise sweep: several sigma levels x 20 seeds, K training processes in parallel.

Each job is one call of the normal trainer, `python -m src.train --seed S --sigma SIG`, so the
networks are identical to ones trained by hand (same seeds, same config, same checkpoint names
runs/sigma{SIG}_seed{S}.pt). train.py already skips runs that exist with the same steps and lr,
so the sweep can be stopped (Ctrl+C) and restarted: finished networks are not retrained.

Jobs are ordered seed-major (seed 0 at every sigma, then seed 1, ...), so if the sweep is
stopped early, every noise level has (nearly) the same number of seeds.

One log file per job: runs/logs/sigma{SIG}_seed{S}.log

Usage (from the repo root, venv active):
    python -m src.launch_sweep --sigmas 0 MID HIGH --dry-run       # print the job plan only
    python -m src.launch_sweep --sigmas 0 MID HIGH                 # run (3 parallel workers)
    python -m src.launch_sweep --sigmas 0 --seeds 0 --steps 300    # quick smoke test
    python -m src.launch_sweep --sigmas 1.7 4.9 --bounded          # bounded activation -> runs/bounded/
"""
import argparse
import os
import queue
import subprocess
import sys
import threading
import time

from src.train import BOUNDED_OUT_DIR, TRAIN_CONFIG, _parse_seeds, load_run, run_path


def is_done(sig, seed, steps, out_dir, lr=TRAIN_CONFIG["lr"]):
    """True if a checkpoint with the same number of steps and lr exists (same test as train.py)."""
    path = run_path(sig, seed, out_dir)
    if not os.path.exists(path):
        return False
    cfg = load_run(path)[1]["train_config"]
    return cfg["n_steps"] == steps and cfg["lr"] == lr


def build_jobs(sigmas, seeds):
    """Seed-major order: [(sig0, seed0), (sig1, seed0), ..., (sig0, seed1), ...]."""
    return [(sig, s) for s in seeds for sig in sigmas]


def worker(wid, jobs, steps, lock, done, out_dir, bounded):
    """Take jobs from the shared queue until it is empty; one subprocess at a time."""
    while True:
        try:
            sig, seed = jobs.get_nowait()
        except queue.Empty:
            return
        log = os.path.join(out_dir, "logs", f"sigma{sig:g}_seed{seed}.log")
        if is_done(sig, seed, steps, out_dir):
            # Decide BEFORE opening the log: opening it with "w" would erase the finished run's log
            # (bug fixed Dec 2: the first restart overwrote the logs of seeds 0-17; histories are in the .pt files).
            with lock:
                done.append((sig, seed, 0))
                print(f"[worker {wid}] sigma {sig:g} seed {seed:2d}: skip (finished checkpoint exists)", flush=True)
            continue
        cmd = [sys.executable, "-u", "-m", "src.train", "--seed", str(seed), "--sigma", str(sig),
               "--steps", str(steps)] + (["--bounded"] if bounded else [])
        t0 = time.time()
        with open(log, "w") as f:
            code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
        with lock:
            done.append((sig, seed, code))
            status = "ok" if code == 0 else f"FAILED (exit {code}) -> see {log}"
            print(f"[worker {wid}] sigma {sig:g} seed {seed:2d}: {status}  "
                  f"{(time.time() - t0) / 60:.1f} min   ({len(done)} jobs finished)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sigmas", type=float, nargs="+", required=True)
    p.add_argument("--seeds", type=str, default="0-19")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--steps", type=int, default=TRAIN_CONFIG["n_steps"])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--bounded", action="store_true", help="bounded activation (Dec 2 r_max rule) -> runs/bounded/")
    args = p.parse_args()
    out_dir = BOUNDED_OUT_DIR if args.bounded else TRAIN_CONFIG["out_dir"]

    jobs_list = build_jobs(args.sigmas, _parse_seeds(args.seeds))
    existing = [j for j in jobs_list if os.path.exists(run_path(*j, out_dir))]
    print(f"{len(jobs_list)} jobs: sigmas {args.sigmas} x seeds {args.seeds}, {args.steps} steps, "
          f"{args.workers} parallel workers, {'BOUNDED' if args.bounded else 'softplus'} -> {out_dir}/")
    print(f"{len(existing)} checkpoints already exist (train.py skips them if steps and lr match; "
          f"otherwise they are RETRAINED and overwritten)")
    if args.dry_run:
        for j in jobs_list[:6]:
            print(f"  e.g. sigma {j[0]:g} seed {j[1]} -> {run_path(*j, out_dir)}")
        return

    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    jobs = queue.Queue()
    for j in jobs_list:
        jobs.put(j)
    lock, done = threading.Lock(), []
    t0 = time.time()
    threads = [threading.Thread(target=worker, args=(w, jobs, args.steps, lock, done, out_dir, args.bounded), daemon=True)
               for w in range(args.workers)]
    for t in threads:
        t.start()
    try:
        for t in threads:
            while t.is_alive():
                t.join(timeout=1.0)             # short timeouts keep Ctrl+C responsive on Windows
    except KeyboardInterrupt:
        print("\nInterrupted. Running trainings are stopped; finished checkpoints are kept. "
              "Re-run the same command to continue.")
        sys.exit(1)
    failed = [d for d in done if d[2] != 0]
    print(f"\nSweep finished in {(time.time() - t0) / 3600:.1f} h: {len(done) - len(failed)} ok, "
          f"{len(failed)} failed {[(f'sigma{s:g}', seed) for s, seed, _ in failed]}")


if __name__ == "__main__":
    main()

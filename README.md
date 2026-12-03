# rnn-bump-integration

**Do trained recurrent networks find a bump attractor or a linear integrator when they average a sequence of orientations?**

We train continuous-time rate RNNs on the circular-averaging task of
[Esnaola-Acebes, Roxin & Wimmer (2022, PNAS)](https://doi.org/10.1073/pnas.2214441119): 8 oriented frames of 250 ms,
then report their average orientation. In that paper a hand-built bump-attractor ("ring") network solves the task,
and a global excitatory drive moves its temporal weighting between recency, uniform and primacy. We ask which
solution trained networks find, what decides it, and whether they show the same behavioural signatures.
Every analysis is first validated on a hand-built ring network (the positive control).

Work in progress (Dec 2026). The claims below are about these trained RNNs, not about the brain.

## Main results so far

1. **Softplus RNNs find a linear "plane" integrator.** All 78 learned networks (training noise σ ∈ {0, 0.1, 1.7, 4.9},
   20 seeds each; 2 of 20 at σ 4.9 did not learn) are classified as Outcome A: no ring of slow points, two slow
   directions; at σ 0.1 the amplitude grows across frames like a perfect vector integrator (R(8)/R(4) ≈ 1.85 vs 1.87).
   With longer frames their primacy *grows* (self-amplifying integration), the opposite of the ring.
2. **A gently bounded activation gives ring-like networks.** Same seeds and training, with
   r = r_max·tanh(softplus(x)/r_max) (r_max fixed in advance from the softplus networks' rates). All 40 networks
   (σ 1.7, 4.9) become ring-like: the amplitude is restored after a push (radial recovery ≈ 0.97, ring: 0.78–0.97),
   one slow direction instead of two, amplitude no longer codes evidence strength. 2 networks pass the strict ring
   criterion (and are drive-controllable, Outcome C); 38 are "other" (gaps and phase drift of 1–2°/s).
   The networks never reach the ceiling (max ≈ 0.6 r_max): the curvature of the activation is enough.
3. **Their behaviour follows the dynamics.** With longer frames the bounded networks flip from primacy to recency,
   like the hand-built ring (250 → 500 ms: 80/80 bounded network-conditions toward recency vs 0/73 softplus), and
   their kernels depend strongly on input strength, as the ring's do.

Details, numbers and deviations from the paper are logged in the project plan (not part of this repo).

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install torch                       # or the CUDA build from https://pytorch.org
pip install -r requirements.txt
```

Tested with Python 3.12.10 on Windows (laptop, RTX 4050 6 GB). CPU works for everything; training is slower.

## Check that everything works

Every module in `src/` has a self-test. Run from the repository root:

```bash
python -m src.task          # task generator, angle doubling
python -m src.pvi           # perfect vector integrator: error ~0, flat kernel
python -m src.kernels       # temporal weighting kernels
python -m src.ring_model    # reduced amplitude/phase model of the paper
python -m src.ring_network  # 200-neuron hand-built ring (positive control)
python -m src.rnn           # RNN, loss, bounded activation
python -m src.population    # decoding of phase and amplitude
python -m src.fixed_points  # slow-point search, positive control on the ring (~1-2 min)
python -m src.dynamics_tests
python -m src.duration_test --self-test
python -m src.rate_stats --self-test
```

## Reproduce the results

Trained networks are included (`runs/`, `runs/bounded/`), so the analyses can be rerun without training.
All analysis outputs are written to `runs/analysis/` (CSV) and `figures/` (PNG).

**1. Train** (optional; ~45 min per network on the laptop GPU with 3 in parallel)

```bash
python -m src.launch_sweep --sigmas 0 0.1 1.7 4.9            # softplus networks -> runs/
python -m src.launch_sweep --sigmas 1.7 4.9 --bounded        # bounded networks  -> runs/bounded/
```

**2. Analyse** (same pipeline, same thresholds for both network types)

| step | softplus networks | bounded networks | figure |
|---|---|---|---|
| checkpoint summary | `python -m src.sweep_report` | `python -m src.sweep_report --runs "runs/bounded/sigma*_seed*.pt"` | – |
| ring criteria (slow points, Jacobian) | `python -m src.ring_sweep` | `python -m src.ring_sweep --runs "runs/bounded/sigma*_seed*.pt" --tag bounded` | fig05 |
| persistence, perturbation, outcome | `python -m src.classify` | `python -m src.classify --runs "runs/bounded/sigma*_seed*.pt" --tag bounded` | – |
| error and kernels per noise level | `python -m src.noise_kernels` | `python -m src.noise_kernels --tag bounded --run-dir runs/bounded` | fig06 |
| drive / gain / input manipulations | `python -m src.manipulations --sigmas <σ>` | `python -m src.manipulations --tag bounded --run-dir runs/bounded --sigmas <σ>` | fig07 |
| duration test | `python -m src.duration_test --sigmas <σ>` | `python -m src.duration_test --tag bounded --run-dir runs/bounded --primacy-k 0.02 --sigmas <σ>` | fig08 |
| firing-rate statistics | `python -m src.rate_stats` | `python -m src.rate_stats --tag bounded --run-dir runs/bounded` | fig09 |

Ring positive controls: `python -m src.manipulations --control`, `python -m src.duration_test --ring`.
Scripts that run one noise level at a time are combined with their `--summarize` option (see each script's docstring).

Fixed criteria (set before running): ring = slow points with max gap < 30° and ring fraction > 0.8 at speed
v < 1e-3; Outcome A = no ring, drift < 5°/s and radial recovery < 0.5; a condition "holds" if RMSE < 10°
(constant guess ≈ 52°).

## Repository layout

```
src/         reusable modules (task, models, training, analyses); each has a self-test and a usage docstring
notebooks/   01_task_and_ring_model.ipynb (task and reduced ring model, fig01)
runs/        trained softplus networks (sigma{σ}_seed{s}.pt), runs/bounded/ (bounded networks),
             runs/analysis/ (all analysis CSVs), runs/logs/ (training logs)
figures/     all figures
```

## References

- Esnaola-Acebes, Roxin & Wimmer (2022). Flexible integration of continuous sensory evidence in perceptual
  estimation tasks. *PNAS* 119(45): e2214441119. https://doi.org/10.1073/pnas.2214441119
- The hand-built ring network (`src/ring_network.py`) follows the equations and parameters of the authors' code,
  [wimmerlab/flexbump](https://github.com/wimmerlab/flexbump).

## License

MIT (see `LICENSE`).

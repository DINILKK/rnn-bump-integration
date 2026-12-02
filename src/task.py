"""Circular-averaging task (Esnaola-Acebes, Roxin & Wimmer 2022, PNAS).

Each trial shows 8 oriented frames (250 ms each). The goal is to report the
average orientation.

Orientations live on a half circle (theta and theta + 180 deg are the same
line), so we use ANGLE DOUBLING: frame orientation theta -> unit vector
(cos 2theta, sin 2theta). Averaging happens in this doubled space, and the
decoded angle is halved to get back to an orientation.

Run the self-test from the repo root:
    python -m src.task
"""
import numpy as np

# All task parameters live here. Times are in milliseconds.
TASK_CONFIG = dict(
    n_frames=8,          # number of stimulus frames per trial
    frame_ms=250.0,      # duration of each frame
    response_ms=250.0,   # input-free response window after the stimulus (our choice; paper reads out at stimulus end)
    dt_ms=10.0,          # simulation time step for the RNN input time series
    # Orientations are uniform in (-ori_half_range_deg, +ori_half_range_deg).
    # 45 -> doubled angles span (-90, 90) deg on the ring = the paper's ring-model stimulus.
    # 90 -> doubled angles span the full circle (PROJECT_PLAN v1 setting).
    ori_half_range_deg=45.0,
    # Each trial gets a random CENTER orientation, uniform on the full orientation circle
    # [-90, 90); frames are drawn within +/- ori_half_range_deg of it (then wrapped).
    # So trial averages cover the whole ring (needed to test for a ring attractor), while
    # each trial keeps the paper's spread. Decided Nov 29 (Week 2), after the fixed-center
    # task let RNNs reach a constant-guess shortcut. False = Week 1 behaviour (center 0).
    random_center=True,
    seed=0,
)


def wrap_ori_deg(x):
    """Wrap orientations (deg) into [-90, 90)."""
    return (np.asarray(x) + 90.0) % 180.0 - 90.0


def ori_diff_deg(a, b):
    """Signed orientation difference a - b in degrees, in [-90, 90)."""
    return wrap_ori_deg(np.asarray(a) - np.asarray(b))


def ori_to_vec(theta_deg):
    """Orientation (deg) -> doubled-angle unit vector. Output shape: theta.shape + (2,)."""
    phi = np.deg2rad(2.0 * np.asarray(theta_deg))
    return np.stack([np.cos(phi), np.sin(phi)], axis=-1)


def vec_to_ori(vec):
    """Doubled-angle vector (..., 2) -> orientation in degrees, in (-90, 90]."""
    vec = np.asarray(vec)
    return 0.5 * np.rad2deg(np.arctan2(vec[..., 1], vec[..., 0]))


def circular_mean_ori(frames_deg):
    """Circular mean of orientations along the last axis, computed in doubled space.

    Returns:
        mean_deg: average orientation in degrees, in (-90, 90].
        resultant_length: |mean of the doubled unit vectors|, in [0, 1].
            1 = all frames identical, ~0 = frames cancel out (no clear average).
    """
    mean_vec = ori_to_vec(frames_deg).mean(axis=-2)          # (..., 2)
    return vec_to_ori(mean_vec), np.linalg.norm(mean_vec, axis=-1)


def n_steps(cfg=TASK_CONFIG):
    """Number of time steps per trial (stimulus + response window)."""
    total_ms = cfg["n_frames"] * cfg["frame_ms"] + cfg["response_ms"]
    return int(round(total_ms / cfg["dt_ms"]))


def make_trials(n_trials, rng=None, cfg=TASK_CONFIG):
    """Generate a batch of trials.

    Args:
        n_trials: number of trials.
        rng: np.random.Generator (default: seeded from cfg["seed"]).
        cfg: task config dict.

    Returns a dict with:
        center_deg     (n_trials,)                trial center orientation, deg (0 if random_center is False)
        frames_deg     (n_trials, n_frames)       frame orientations, deg, wrapped to [-90, 90)
        frames_vec     (n_trials, n_frames, 2)    doubled-angle unit vectors
        inputs         (n_trials, n_steps, 2)     RNN input time series (zeros in the response window)
        target_deg     (n_trials,)                circular-mean orientation, deg
        target_vec     (n_trials, 2)              unit vector of the mean, doubled space (training target)
        resultant      (n_trials,)                resultant length |mean vector| (recorded, never supervised)
        response_mask  (n_steps,)                 True during the response window
        t_ms           (n_steps,)                 time of each step (start of the step), ms
    """
    if rng is None:
        rng = np.random.default_rng(cfg["seed"])
    h = cfg["ori_half_range_deg"]
    offsets = rng.uniform(-h, h, size=(n_trials, cfg["n_frames"]))
    if cfg.get("random_center", False):
        # Drawn AFTER the offsets, so random_center=False gives exactly the Week 1 frames.
        center_deg = rng.uniform(-90.0, 90.0, size=n_trials)
    else:
        center_deg = np.zeros(n_trials)
    frames_deg = wrap_ori_deg(center_deg[:, None] + offsets)
    frames_vec = ori_to_vec(frames_deg)

    # Build the input time series: each frame is held for frame_ms / dt_ms steps.
    steps_per_frame = int(round(cfg["frame_ms"] / cfg["dt_ms"]))
    T = n_steps(cfg)
    stim_steps = steps_per_frame * cfg["n_frames"]
    inputs = np.zeros((n_trials, T, 2))
    inputs[:, :stim_steps, :] = np.repeat(frames_vec, steps_per_frame, axis=1)

    target_deg, resultant = circular_mean_ori(frames_deg)
    response_mask = np.zeros(T, dtype=bool)
    response_mask[stim_steps:] = True

    return dict(
        center_deg=center_deg,
        frames_deg=frames_deg,
        frames_vec=frames_vec,
        inputs=inputs,
        target_deg=target_deg,
        target_vec=ori_to_vec(target_deg),
        resultant=resultant,
        response_mask=response_mask,
        t_ms=np.arange(T) * cfg["dt_ms"],
    )


def _self_test():
    """Sanity checks for the task generator."""
    cfg = TASK_CONFIG
    trials = make_trials(1000)

    # 1) Shapes.
    T = n_steps(cfg)
    assert T == 225, T                                # (8*250 + 250) / 10
    assert trials["inputs"].shape == (1000, T, 2)
    assert trials["frames_vec"].shape == (1000, 8, 2)
    assert trials["response_mask"].sum() == 25

    # 2) Inputs are unit vectors during the stimulus and zero in the response window.
    norms = np.linalg.norm(trials["inputs"], axis=-1)
    assert np.allclose(norms[:, :200], 1.0) and np.allclose(norms[:, 200:], 0.0)

    # 3) Angle doubling: 0 and 180 deg are the same orientation; 90 deg maps to (-1, 0).
    assert np.allclose(ori_to_vec(0.0), ori_to_vec(180.0))
    assert np.allclose(ori_to_vec(90.0), [-1.0, 0.0])

    # 4) Wrap-around: mean of 80 and -80 deg is 90 deg (the vertical line), NOT 0.
    m, R = circular_mean_ori(np.array([80.0, -80.0]))
    assert abs(ori_diff_deg(m, 90.0)) < 1e-9, m

    # 5) Identical frames -> mean equals the frame, resultant length 1.
    m, R = circular_mean_ori(np.full(8, 30.0))
    assert abs(m - 30.0) < 1e-9 and abs(R - 1.0) < 1e-12

    # 6) Opposite doubled vectors cancel: 0 and 90 deg -> resultant length 0.
    _, R = circular_mean_ori(np.array([0.0, 90.0]))
    assert R < 1e-12

    # 7) Frames stay within +/- half-range of their trial center; reproducible with the same seed.
    h = cfg["ori_half_range_deg"]
    assert np.abs(ori_diff_deg(trials["frames_deg"], trials["center_deg"][:, None])).max() <= h + 1e-9
    assert np.allclose(make_trials(5)["frames_deg"], make_trials(5)["frames_deg"])

    # 8) Random centers: trial averages cover the whole orientation circle (roughly uniform),
    #    and the mean stays close to its center (spread is only +/- h).
    if cfg["random_center"]:
        counts, _ = np.histogram(trials["target_deg"], bins=6, range=(-90, 90))
        assert counts.min() > 0.6 * counts.mean(), counts
        assert np.abs(ori_diff_deg(trials["target_deg"], trials["center_deg"])).max() < h

    # 9) random_center=False reproduces the Week 1 (fixed-center) trials exactly.
    old = make_trials(50, cfg=dict(cfg, random_center=False))
    rng_old = np.random.default_rng(cfg["seed"])
    assert np.allclose(old["frames_deg"], rng_old.uniform(-h, h, size=(50, cfg["n_frames"])))
    assert np.allclose(old["center_deg"], 0.0)

    print("task.py: all checks passed")
    print(f"  steps per trial: {T}  (stimulus {200}, response {25}) at dt = {cfg['dt_ms']} ms")
    print(f"  target range: [{trials['target_deg'].min():.1f}, {trials['target_deg'].max():.1f}] deg")
    print(f"  resultant length: mean {trials['resultant'].mean():.3f}, "
          f"range [{trials['resultant'].min():.3f}, {trials['resultant'].max():.3f}]")


if __name__ == "__main__":
    _self_test()

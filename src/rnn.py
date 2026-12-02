"""Continuous-time leaky rate RNN for the circular-averaging task (PyTorch).

Dynamics (PROJECT_PLAN section 4), Euler-discretized with alpha = dt / tau:
    x_{t+1} = x_t + alpha * (-x_t + W_rec r_t + W_in u_t + b) + sqrt(2 alpha) * sigma * xi_t
    r_t     = softplus(x_t)                       (firing rates, always >= 0)
    y_t     = W_out r_t + b_out                   (2-D output: (cos, sin) in doubled-angle space)

Noise is injected into the state x (outside the nonlinearity). The sqrt(2 alpha) factor
(convention of Yang et al. 2019) makes sigma roughly the noise SD of x, independent of dt.

Run the self-test from the repo root:
    python -m src.rnn
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.task import TASK_CONFIG, make_trials

RNN_CONFIG = dict(
    n_units=128,      # N
    tau_ms=20.0,      # membrane time constant
    dt_ms=TASK_CONFIG["dt_ms"],
    n_in=2,           # (cos 2theta, sin 2theta)
    n_out=2,          # (cos, sin) of the doubled-angle estimate
    g_rec=0.9,        # W_rec init: N(0, g^2 / N). Our choice (init scale is on the Later list).
    w_in_std=1.0,     # W_in init: N(0, w_in_std^2). Our choice.
)


class LeakyRNN(nn.Module):
    """Vanilla leaky rate RNN with softplus rates and additive state noise."""

    def __init__(self, cfg=RNN_CONFIG, seed=0):
        super().__init__()
        self.cfg = dict(cfg)
        self.alpha = cfg["dt_ms"] / cfg["tau_ms"]
        N = cfg["n_units"]
        gen = torch.Generator().manual_seed(seed)          # init is reproducible per seed
        self.W_rec = nn.Parameter(torch.randn(N, N, generator=gen) * cfg["g_rec"] / np.sqrt(N))
        self.W_in = nn.Parameter(torch.randn(N, cfg["n_in"], generator=gen) * cfg["w_in_std"])
        self.b = nn.Parameter(torch.zeros(N))
        self.W_out = nn.Parameter(torch.randn(cfg["n_out"], N, generator=gen) / N)
        self.b_out = nn.Parameter(torch.zeros(cfg["n_out"]))

    def forward(self, u, sigma=0.0, noise_gen=None, x0=None):
        """Simulate a batch.

        Args:
            u: (B, T, n_in) input time series.
            sigma: state-noise level (0 = deterministic).
            noise_gen: optional torch.Generator for reproducible noise.
            x0: optional (B, N) initial state (default zeros).
        Returns dict with x (B, T, N) states, r (B, T, N) rates, y (B, T, 2) outputs.
        x[:, t] is the state AFTER the input u[:, t] was applied.
        """
        B, T, _ = u.shape
        N = self.cfg["n_units"]
        x = torch.zeros(B, N, dtype=u.dtype, device=u.device) if x0 is None else x0
        noise_scale = np.sqrt(2.0 * self.alpha) * sigma
        xs = []
        for t in range(T):
            r = F.softplus(x)
            drive = r @ self.W_rec.T + u[:, t] @ self.W_in.T + self.b
            x = x + self.alpha * (-x + drive)
            if sigma > 0:
                xi = torch.randn(B, N, generator=noise_gen, dtype=u.dtype, device=u.device)
                x = x + noise_scale * xi
            xs.append(x)
        x_all = torch.stack(xs, dim=1)
        r_all = F.softplus(x_all)
        y_all = r_all @ self.W_out.T + self.b_out
        return dict(x=x_all, r=r_all, y=y_all)


def cosine_loss(y, target_vec, response_mask):
    """Loss = 1 - cos(theta_hat - theta_target), in doubled-angle space, averaged over the response window.

    Args:
        y: (B, T, 2) network output.
        target_vec: (B, 2) unit target vector.
        response_mask: (T,) bool, True in the response window.
    Only the output DIRECTION matters (its length is free). Range [0, 2].
    """
    y_resp = y[:, response_mask]                                   # (B, K, 2)
    cos = (y_resp * target_vec[:, None, :]).sum(-1) / (y_resp.norm(dim=-1) + 1e-8)
    return 1.0 - cos.mean()


def estimate_vec(y, response_mask):
    """Network estimate: mean output vector over the response window, shape (B, 2)."""
    return y[:, response_mask].mean(dim=1)


def trials_to_torch(trials, device="cpu"):
    """Convert the numpy trial dict from task.make_trials into the tensors training needs."""
    return (
        torch.tensor(trials["inputs"], dtype=torch.float32, device=device),
        torch.tensor(trials["target_vec"], dtype=torch.float32, device=device),
        torch.tensor(trials["response_mask"], dtype=torch.bool, device=device),
    )


def _self_test():
    torch.manual_seed(0)
    trials = make_trials(64)
    u, target, mask = trials_to_torch(trials)

    # 1) Shapes.
    net = LeakyRNN(seed=0)
    out = net(u)
    assert out["x"].shape == (64, 225, 128) and out["y"].shape == (64, 225, 2)
    assert (out["r"] >= 0).all()

    # 2) Same seed -> same weights and same noisy run; different seed -> different weights.
    a, b2 = LeakyRNN(seed=3), LeakyRNN(seed=3)
    assert torch.equal(a.W_rec, b2.W_rec) and not torch.equal(a.W_rec, LeakyRNN(seed=4).W_rec)
    y1 = a(u, sigma=0.1, noise_gen=torch.Generator().manual_seed(7))["y"]
    y2 = a(u, sigma=0.1, noise_gen=torch.Generator().manual_seed(7))["y"]
    assert torch.equal(y1, y2)

    # 3) Noise scaling: with all weights zero, x is a pure leaky noise process.
    #    Stationary var = 2 alpha sigma^2 / (1 - (1 - alpha)^2) = sigma^2 * 2 / (2 - alpha).
    z = LeakyRNN(seed=0)
    with torch.no_grad():
        for p in (z.W_rec, z.W_in, z.b):
            p.zero_()
    sigma = 0.5
    xs = z(torch.zeros(256, 400, 2), sigma=sigma, noise_gen=torch.Generator().manual_seed(1))["x"]
    sd_emp = xs[:, 100:].std().item()                              # skip the transient
    sd_theory = sigma * np.sqrt(2.0 / (2.0 - z.alpha))
    assert abs(sd_emp / sd_theory - 1) < 0.02, (sd_emp, sd_theory)

    # 4) Loss: 0 for perfect direction (any length), 2 for opposite, 1 for orthogonal.
    T = mask.shape[0]
    perfect = 3.0 * target[:, None, :].expand(-1, T, -1)
    assert cosine_loss(perfect, target, mask).item() < 1e-6
    assert abs(cosine_loss(-perfect, target, mask).item() - 2.0) < 1e-6
    ortho = torch.stack([-target[:, 1], target[:, 0]], -1)[:, None, :].expand(-1, T, -1)
    assert abs(cosine_loss(ortho, target, mask).item() - 1.0) < 1e-6

    # 5) Learning works: train on one small fixed batch for 150 steps with the TRAINING settings
    #    (lr 1e-4, clip 1.0; lr 1e-3 is unstable). Per-step loss is noisy, so we average the
    #    last 20 steps and compare with chance (loss 1.0 = random direction).
    #    Measured on init seeds 0-3: last-20 average 0.44-0.56, so 0.75 leaves a safe margin.
    net = LeakyRNN(seed=0)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    losses = []
    for _ in range(150):
        opt.zero_grad()
        loss = cosine_loss(net(u)["y"], target, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    loss0, loss_end = np.mean(losses[:20]), np.mean(losses[-20:])
    assert loss_end < 0.75, (loss0, loss_end)

    print("rnn.py: all checks passed")
    print(f"  alpha = dt/tau = {net.alpha}")
    print(f"  noise SD of x: empirical {sd_emp:.4f}, theory {sd_theory:.4f} (sigma = {sigma})")
    print(f"  fit 64 fixed trials: loss (20-step avg) {loss0:.3f} -> {loss_end:.3f} in 150 steps "
          f"(chance = 1.0, pass < 0.75)")


if __name__ == "__main__":
    _self_test()

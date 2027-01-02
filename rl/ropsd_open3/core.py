"""Batched DiffusionART rollout, covariance direction, stratified timestep subsampling, and KL objective."""
import math
import random
import torch


def schedule(steps: int, shift: float):
    if steps < 1 or not 0 < shift < math.inf:
        raise ValueError("invalid ODE schedule")
    u = [1.0 - i / steps for i in range(steps + 1)]
    return [shift * t / (1.0 + (shift - 1.0) * t) for t in u]


def stratified_indices(total_steps: int, num_samples: int, rng: random.Random):
    if num_samples >= total_steps:
        return list(range(total_steps))
    picks = []
    for k in range(num_samples):
        lo = (k * total_steps) // num_samples
        hi = ((k + 1) * total_steps) // num_samples
        hi = max(hi, lo + 1)
        picks.append(rng.randrange(lo, min(hi, total_steps)))
    return picks


@torch.no_grad()
def collect_batched(policy, effective_prompt: str, cfg: dict, seed: int):
    policy.model.eval()
    condition = policy.encode(effective_prompt)
    grid = schedule(cfg["steps"], cfg["shift"])
    xs = []
    for j in range(4):
        g = torch.Generator(device=policy.device).manual_seed(seed + j)
        xs.append(torch.randn(policy.shape, generator=g, device=policy.device))
    cur = torch.cat(xs, dim=0)
    K = int(cfg.get("collect_batch", 4))
    paths = [[] for _ in range(4)]

    for s, following in zip(grid, grid[1:]):
        dt = following - s
        if K >= 4:
            old = policy.predict_batch(cur, s, condition, cfg["cfg"]).float()
        else:
            outs = []
            for start in range(0, 4, K):
                outs.append(policy.predict_batch(cur[start:start+K], s, condition, cfg["cfg"]).float())
            old = torch.cat(outs, dim=0)
        for j in range(4):
            paths[j].append((
                cur[j:j+1].to(dtype=torch.bfloat16, device="cpu"),
                float(s),
                float(dt),
                old[j:j+1].to(dtype=torch.float32, device="cpu"),
            ))
        cur = cur + dt * old

    if not torch.isfinite(cur).all():
        raise FloatingPointError("nonfinite endpoint")
    cond_cpu = (condition[0].detach().cpu(), condition[1].detach().cpu())
    return cond_cpu, paths, cur.detach().cpu()


@torch.no_grad()
def direction(ends: torch.Tensor, rewards: list):
    r = torch.as_tensor(rewards, dtype=torch.float64)
    if r.shape != (4,) or len(ends) != 4 or not torch.isfinite(r).all():
        raise ValueError("expected four valid scores and endpoints")
    x = ends.double()
    cov = torch.einsum("i,i...->...", r - r.mean(), x - x.mean(0)) / 3.0
    rms = cov.square().mean().sqrt().item()
    if not math.isfinite(rms):
        raise FloatingPointError("invalid covariance")
    return (cov / rms).float().unsqueeze(0) if rms > 0 else None, rms


def objective(v, old, s, dt, delta, noise, threshold):
    residual = old - delta - v
    with torch.no_grad():
        drift = v - old
        initial = abs(s - 1.0) <= 1e-5
        variance = noise**2 if initial else noise**2 * s * (-dt) / (1.0 - s)
        coef = dt if initial else dt * (1.0 + noise**2 / 2.0)
        energy = coef**2 * drift.square().mean() / (2.0 * max(variance, 1e-10))
        outward = (drift * residual).mean() > 0
        masked = (energy >= threshold) & outward
    return s * residual.square().mean() * (~masked), masked, energy

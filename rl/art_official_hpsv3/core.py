"""DiffusionART Anti-Noise Core:
1. 2D FFT spatial band-limit (cutoff=0.375) on covariance direction before unit-RMS normalization
   to eliminate high-frequency Monte Carlo covariance speckles on flat/smooth backgrounds.
2. Explicit frozen-base velocity KL anchor (kl_base * ||v - v_ref||^2) to prevent unbounded LoRA drift.
3. Focused mid-high timestep sampling [s_min=0.28, s_max=0.88] leaving final cleanup steps on pristine Base.
"""
import math
import random
import torch


def schedule(steps: int, shift: float):
    if steps < 1 or not 0 < shift < math.inf:
        raise ValueError("invalid ODE schedule")
    u = [1.0 - i / steps for i in range(steps + 1)]
    return [shift * t / (1.0 + (shift - 1.0) * t) for t in u]


def focused_step_indices(grid: list, s_min: float = 0.28, s_max: float = 0.88) -> list:
    """Return ODE step indices whose noise level s lies in [s_min, s_max]."""
    valid = [i for i in range(len(grid) - 1) if s_min <= grid[i] <= s_max]
    return valid if valid else list(range(len(grid) - 1))


def stratified_focused_indices(valid_indices: list, num_samples: int, rng: random.Random) -> list:
    n = len(valid_indices)
    if num_samples >= n:
        return list(valid_indices)
    picks = []
    for k in range(num_samples):
        lo = (k * n) // num_samples
        hi = ((k + 1) * n) // num_samples
        hi = max(hi, lo + 1)
        picks.append(valid_indices[rng.randrange(lo, min(hi, n))])
    return picks


def band_limit_2d(x: torch.Tensor, cutoff: float = 0.375) -> torch.Tensor:
    """Zero 2D spatial FFT frequencies with max(|fx|, |fy|) >= cutoff (Nyquist = 0.5)."""
    if cutoff is None or cutoff <= 0.0 or cutoff >= 0.5:
        return x
    h, w = x.shape[-2], x.shape[-1]
    fy = torch.fft.fftfreq(h, device=x.device).abs().view(-1, 1)
    fx = torch.fft.fftfreq(w, device=x.device).abs().view(1, -1)
    mask = (torch.maximum(fy, fx) < float(cutoff)).to(x.dtype)
    xf = torch.fft.fft2(x)
    return torch.fft.ifft2(xf * mask).real


@torch.no_grad()
def collect_batched_cached(policy, cond_gpu: tuple, cfg: dict, seed: int, k_images: int = 8):
    """Roll out k_images trajectories using pre-encoded text conditioning, recording only focused steps."""
    policy.model.eval()
    grid = schedule(cfg["steps"], cfg["shift"])
    valid_set = set(focused_step_indices(grid, float(cfg.get("s_min", 0.28)), float(cfg.get("s_max", 0.88))))
    xs = [
        torch.randn(policy.shape, generator=torch.Generator(device=policy.device).manual_seed(seed + j), device=policy.device)
        for j in range(k_images)
    ]
    cur = torch.cat(xs, dim=0)
    mb = int(cfg.get("collect_batch", 4))
    paths = [[] for _ in range(k_images)]

    for step_idx, (s, following) in enumerate(zip(grid, grid[1:])):
        dt = following - s
        if mb >= k_images:
            old = policy.predict_batch(cur, s, cond_gpu, cfg["cfg"]).float()
        else:
            outs = []
            for start in range(0, k_images, mb):
                outs.append(policy.predict_batch(cur[start : start + mb], s, cond_gpu, cfg["cfg"]).float())
            old = torch.cat(outs, dim=0)
        if step_idx in valid_set:
            for j in range(k_images):
                paths[j].append((
                    cur[j : j + 1].to(dtype=torch.bfloat16, device="cpu"),
                    float(s),
                    float(dt),
                    old[j : j + 1].to(dtype=torch.float32, device="cpu"),
                ))
        cur = cur + dt * old

    if not torch.isfinite(cur).all():
        raise FloatingPointError("nonfinite endpoint")
    return paths, cur.detach().cpu()


@torch.no_grad()
def direction(ends: torch.Tensor, rewards: list, band_limit: float = 0.375):
    r = torch.as_tensor(rewards, dtype=torch.float64)
    k = len(rewards)
    if k < 2 or r.shape != (k,) or len(ends) != k or not torch.isfinite(r).all():
        raise ValueError(f"expected {k} valid scores and endpoints")
    x = ends.double()
    cov = torch.einsum("i,i...->...", r - r.mean(), x - x.mean(0)) / float(k - 1)
    if band_limit is not None and 0.0 < float(band_limit) < 0.5:
        cov = band_limit_2d(cov, cutoff=float(band_limit))
    rms = cov.square().mean().sqrt().item()
    if not math.isfinite(rms):
        raise FloatingPointError("invalid covariance")
    return (cov / rms).float().unsqueeze(0) if rms > 0 else None, rms


def objective(v, old, s, dt, delta, noise, threshold, v_ref=None, kl_base: float = 0.0):
    residual = old - delta - v
    with torch.no_grad():
        drift = v - old
        initial = abs(s - 1.0) <= 1e-5
        variance = noise**2 if initial else noise**2 * s * (-dt) / (1.0 - s)
        coef = dt if initial else dt * (1.0 + noise**2 / 2.0)
        energy = coef**2 * drift.square().mean() / (2.0 * max(variance, 1e-10))
        outward = (drift * residual).mean() > 0
        masked = (energy >= threshold) & outward
    loss_art = s * residual.square().mean() * (~masked)
    if v_ref is not None and float(kl_base) > 0.0:
        base_mse = (v - v_ref).square().mean()
        loss = loss_art + float(kl_base) * base_mse
        base_drift = base_mse.detach()
    else:
        loss = loss_art
        base_drift = torch.zeros((), device=v.device, dtype=v.dtype)
    return loss, masked, energy, base_drift

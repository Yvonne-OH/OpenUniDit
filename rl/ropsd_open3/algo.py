import torch
from reward import pixels


def norm(x):
    return x.flatten(1).norm(dim=1).view(-1, *([1] * (x.ndim - 1)))


def unit(x):
    n = norm(x)
    if not torch.isfinite(n).all() or (n <= 1e-12).any():
        raise ValueError("invalid direction")
    return x / n


def band_limit_2d(x, cutoff=7.0 / 16.0):
    """R-OPSD+ Appendix E 2D FFT spatial band limit: zero freqs with max(|fx|, |fy|) >= cutoff."""
    h, w = x.shape[-2], x.shape[-1]
    fy = torch.fft.fftfreq(h, device=x.device).abs().view(-1, 1)
    fx = torch.fft.fftfreq(w, device=x.device).abs().view(1, -1)
    mask = (torch.maximum(fy, fx) < cutoff).to(torch.float32)
    xf = torch.fft.fft2(x.float())
    out = torch.fft.ifft2(xf * mask).real
    return out.to(x.dtype)


def targets(y, score, base, sigma, generator, rho=0.10, n=2, band_limit=False, cutoff=7.0 / 16.0):
    y = y.detach().float()
    radius = rho * norm(y)

    def grad(z):
        z = z.detach().requires_grad_(True)
        return unit(torch.autograd.grad(score(z).sum(), z)[0])

    first = grad(y)
    ds = []
    for sign in (1, -1):
        middle = y + sign * 0.5 * radius * first
        ds.append(middle + sign * 0.5 * radius * grad(middle) - y)
    return reconstruct(y, ds, base, sigma, generator, n, band_limit=band_limit, cutoff=cutoff)


@torch.no_grad()
def reconstruct(y, ds, base, sigma, generator, n, band_limit=False, cutoff=7.0 / 16.0):
    sums = [torch.zeros_like(y) for _ in ds]
    for _ in range(n):
        eps = torch.randn(y.shape, device=y.device, generator=generator)

        def phi(v):
            z = (1 - sigma) * v + sigma * eps
            return z - sigma * base(z, sigma).float()

        anchor = phi(y)
        for i, d in enumerate(ds):
            sums[i].add_(phi(y + d) - anchor)
    out = []
    for v, d in zip(sums, ds):
        disp = norm(d) * unit(v / n)
        if band_limit:
            disp = norm(d) * unit(band_limit_2d(disp, cutoff=cutoff))
        out.append(y + disp)
    return tuple(out)


def objective(pred, y, pos, neg, w, beta=0.1, clip=5.0):
    v = beta * (pred - y)

    def branch(err):
        a = err.flatten(1)
        return a.square().mean(1) / a.detach().abs().mean(1).clamp_min(1e-5)

    return clip * (w * branch(y + v - pos) + (1 - w) * branch(y - v - neg)).mean()

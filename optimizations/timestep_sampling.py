"""Training-time flow matching draws for homogeneous latent microbatches."""
import math

import torch


def _positive(name, value):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"scheduler.{name} must be a finite positive number")
    return float(value)


class TrainingSigmaSampler:
    """Sample one sigma per target. The base shift is the odds at the median."""

    def __init__(self, scheduler):
        self.mode = scheduler.get("timestep_sampling", "uniform")
        if self.mode not in ("uniform", "logit_normal"):
            raise ValueError("scheduler.timestep_sampling must be uniform or logit_normal")
        self.shift = _positive("shift", scheduler.get("shift"))
        self.std = _positive("logit_std", scheduler.get("logit_std", 1.0))
        self.dynamic = scheduler.get("dynamic_shift", False)
        if type(self.dynamic) is not bool:
            raise ValueError("scheduler.dynamic_shift must be a boolean")
        self.reference = scheduler.get("shift_reference_tokens", 1024)
        if type(self.reference) is not int or self.reference < 1:
            raise ValueError("scheduler.shift_reference_tokens must be a positive integer")
        self.exponent = _positive("shift_exponent", scheduler.get("shift_exponent", 0.25))

    def effective_shift(self, latent_shape, patch_size):
        if not self.dynamic:
            return self.shift
        # Count only target T,H,W after patchification, excluding batch, text and references.
        if len(latent_shape) != 5 or len(patch_size) != 3 or any(
            size <= 0 or patch <= 0 or size % patch
            for size, patch in zip(latent_shape[-3:], patch_size)
        ):
            raise ValueError(f"Invalid latent shape {latent_shape} for patch size {patch_size}")
        tokens = math.prod(latent_shape[-3:]) // math.prod(patch_size)
        return self.shift * (tokens / self.reference) ** self.exponent

    def __call__(self, latents, patch_size):
        shift = self.effective_shift(latents.shape, patch_size)
        if self.mode == "uniform":
            # Preserve the original arithmetic and RNG consumption for existing runs.
            u = torch.rand(latents.shape[0], device=latents.device)
            return u * shift / (1 + (shift - 1) * u)
        # The odds shift is additive in logit space. Apply it exactly once.
        z = torch.randn(latents.shape[0], device=latents.device, dtype=torch.float32)
        return torch.sigmoid(z * self.std + math.log(shift))

"""Row layout for dense DiT blocks. Samples are contiguous in FA3 order."""
from dataclasses import dataclass
from optimizations.attn185 import wrap_attention

import torch
import torch.nn.functional as F


@dataclass
class SequenceLayout:
    lengths: tuple
    offsets: torch.Tensor
    bound: int

    @classmethod
    def from_lengths(cls, lengths, device, bound):
        sizes = torch.tensor(lengths, device=device, dtype=torch.int32)
        offsets = F.pad(sizes.cumsum(0, dtype=torch.int32), (1, 0))
        return cls(tuple(lengths), offsets, bound)

    @wrap_attention
    def attention(self, q, k, v, fa3):
        if q.shape[0] == 0:
            return q + k + v
        if fa3 is not None and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
            return fa3(q, k, v, self.offsets, self.offsets, self.bound, self.bound)
        # Portable reference. Each SDPA call receives exactly one sample.
        parts = []
        for qi, ki, vi in zip(*(item.split(self.lengths) for item in (q, k, v))):
            if qi.shape[0]:
                parts.append(F.scaled_dot_product_attention(
                    qi.transpose(0, 1).unsqueeze(0), ki.transpose(0, 1).unsqueeze(0),
                    vi.transpose(0, 1).unsqueeze(0)
                ).squeeze(0).transpose(0, 1))
        return torch.cat(parts)


class PackedLayout:
    def __init__(self, mask, visual, target, bound, fused_ops=False):
        batch, length = mask.shape
        if visual + length > bound:
            raise ValueError(f"Packed sequence exceeds RoPE/FA3 bound {bound}")
        # One host length read per forward, outside the checkpointed blocks.
        sizes = tuple(mask.sum(1).tolist())
        self.text_rows = mask.nonzero(as_tuple=True)
        device = mask.device
        self.text = SequenceLayout.from_lengths([n for n in sizes if n], device, max(length, 1))
        self.sequence = SequenceLayout.from_lengths([visual + n for n in sizes], device, bound)
        self.text_sizes = sizes
        self.visual = visual
        if fused_ops:
            # Build once, outside activation checkpointing. Match the FA3 row order.
            self.batch_ids = torch.arange(batch, device=device, dtype=torch.int32).repeat_interleave(
                self.sequence.offsets.diff(), output_size=batch * visual + self.text_rows[0].numel())
        self.segments = tuple(n for size in sizes for n in (visual, size))
        visual_pos = torch.arange(visual, device=device)
        text_pos = self.text_rows[1] + visual
        self.positions = self.join(visual_pos.expand(batch, -1), text_pos)
        self.target_rows = (self.sequence.offsets[:-1, None].long()
                            + torch.arange(target, device=device)).flatten()

    def join(self, visual, text):
        chunks = zip(visual.unbind(), text.split(self.text_sizes))
        return torch.cat([item for pair in chunks for item in pair])

    def coefficients(self, image, text):
        # Views over [B,D] heads. No [sum(lengths),D] modulation tables.
        return tuple(item for pair in zip(image.unbind(), text.unbind()) for item in pair)

    def modulate(self, y, scale, shift):
        return torch.cat([rows * (1 + factor) + bias for rows, factor, bias in
                          zip(y.split(self.segments), scale, shift)])

    def residual(self, x, delta, gate):
        return torch.cat([rows + update * factor for rows, update, factor in
                          zip(x.split(self.segments), delta.split(self.segments), gate)])

"""Packed AdaLN affine and gated residual, after the original BF16 RMSNorm."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["N_IMG"], do_not_specialize_on_alignment=["N_IMG"])
def _forward(X, UPDATE, IMG, TXT, BI, BT, Y, IDS, POS, N_IMG,
             SI: tl.constexpr, ST: tl.constexpr, SBI: tl.constexpr, SBT: tl.constexpr,
             D: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    off = i.to(tl.int64) * D + col
    b = tl.load(IDS + i)
    image = tl.load(POS + i) < N_IMG
    x = tl.load(X + off, col < D, 0.)
    scale = tl.load(tl.where(image, IMG + b * SI, TXT + b * ST) + col, col < D, 0.)
    if UPDATE is not None:
        y = x + tl.load(UPDATE + off, col < D, 0.) * scale
    else:
        shift = tl.load(tl.where(image, BI + b * SBI, BT + b * SBT) + col, col < D, 0.)
        y = x * (1. + scale) + shift
    tl.store(Y + off, y, col < D)


@triton.jit(do_not_specialize=["N_IMG", "GI"], do_not_specialize_on_alignment=["N_IMG", "GI"])
def _backward(DY, X, IMG, TXT, DX, PARTIAL, OFFSETS, N_IMG, GI,
              SI: tl.constexpr, ST: tl.constexpr, D: tl.constexpr,
              BLOCK: tl.constexpr, GATE: tl.constexpr):
    g, b = tl.program_id(0), tl.program_id(1)
    groups = tl.num_programs(0)
    image = g < GI
    base = tl.load(OFFSETS + b)
    length = tl.load(OFFSETS + b + 1) - base
    start = tl.where(image, g, N_IMG + g - GI)
    end = tl.where(image, N_IMG, length)
    stride = tl.where(image, GI, groups - GI)
    col = tl.arange(0, BLOCK)
    scale = tl.load(tl.where(image, IMG + b * SI, TXT + b * ST) + col, col < D, 0.)
    ds = tl.full((BLOCK,), 0., tl.float32)
    db = tl.full((BLOCK,), 0., tl.float32)
    if not GATE:
        scale = 1. + scale
    for i in range(start, end, stride):
        off = (base + i).to(tl.int64) * D + col
        x = tl.load(X + off, col < D, 0.)
        dy = tl.load(DY + off, col < D, 0.)
        ds += (dy * x).to(tl.float32)
        if not GATE:
            db += dy.to(tl.float32)
        tl.store(DX + off, dy * scale, col < D)
    if GATE:
        tl.store(PARTIAL + (b * groups + g) * D + col, ds, col < D)
    else:
        p = PARTIAL + (b * groups + g) * 2 * D + col
        tl.store(p, ds, col < D)
        tl.store(p + D, db, col < D)


class _JointModulation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, update, pack, *banks):
        n, d = x.shape
        y = torch.empty_like(x)
        scales = banks[:2]
        biases = banks[2:] if update is None else (None, None)
        strides = [bank.stride(0) if bank is not None else 0 for bank in (*scales, *biases)]
        _forward[(n,)](x, update, *scales, *biases, y, pack.batch_ids, pack.positions,
                       pack.visual, *strides, d, triton.next_power_of_2(d), num_warps=8,
                       enable_fp_fusion=False)
        ctx.gate = update is not None
        ctx.save_for_backward(update if ctx.gate else x, *scales)
        ctx.pack = pack
        return y

    @staticmethod
    def backward(ctx, dy):
        x, *scales = ctx.saved_tensors
        pack = ctx.pack
        d = x.shape[-1]
        b = len(pack.text_sizes)
        limit = triton.cdiv(512, b)
        groups = (min(limit, pack.visual), min(limit, max(pack.text_sizes)))
        dx = torch.empty_like(x)
        partial = torch.empty((b, sum(groups), 1 if ctx.gate else 2, d),
                              dtype=torch.float32, device=x.device)
        _backward[(sum(groups), b)](
            dy.contiguous(), x, *scales, dx, partial, pack.sequence.offsets, pack.visual, groups[0],
            *(bank.stride(0) for bank in scales), d, triton.next_power_of_2(d), ctx.gate,
            num_warps=8, enable_fp_fusion=False)
        sums = [part.sum(1) for part in partial.split(groups, 1)]
        ds = [part[:, 0].to(x.dtype) for part in sums]
        if ctx.gate:
            return dy, dx, None, *ds
        db = [part[:, 1].to(x.dtype) for part in sums]
        return dx, None, None, *ds, *db


def modulated_norm(x, weight, scales, shifts, pack):
    # Preserve the original reduction order, including its backward pass.
    h = torch.nn.functional.rms_norm(x, (x.shape[-1],), weight, 1e-6)
    return _JointModulation.apply(h.contiguous(), None, pack, *scales, *shifts)


def gated_residual(x, update, gates, pack):
    return _JointModulation.apply(x.contiguous(), update.contiguous(), pack, *gates)

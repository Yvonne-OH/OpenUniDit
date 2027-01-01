"""Half-split RoPE for packed image DiT. Keep PyTorch RMSNorm numerics."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(Q, K, C, S, OQ, OK, H: tl.constexpr, BACKWARD: tl.constexpr):
    row = tl.program_id(0)
    is_q = tl.program_id(1) == 0
    head = tl.arange(0, 32)[:, None]
    col = tl.arange(0, 64)[None, :]
    idx = (row.to(tl.int64) * H + head) * 128 + col
    x = tl.where(is_q, Q, K)
    y = tl.where(is_q, OQ, OK)
    a = tl.load(x + idx, head < H, 0.).to(tl.float32)
    b = tl.load(x + idx + 64, head < H, 0.).to(tl.float32)
    c = tl.load(C + row * 128 + col)
    s = tl.load(S + row * 128 + col)
    if BACKWARD:
        s = -s
    tl.store(y + idx, a * c - b * s, head < H)
    tl.store(y + idx + 64, b * c + a * s, head < H)


def _apply(q, k, cos, sin, backward):
    q, k = q.contiguous(), k.contiguous()
    oq, ok = torch.empty_like(q), torch.empty_like(k)
    _rotate[(q.shape[0], 2)](q, k, cos, sin, oq, ok, q.shape[1], backward,
                              enable_fp_fusion=False)
    return oq, ok


class _PackedRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _apply(q, k, cos, sin, False)

    @staticmethod
    def backward(ctx, dq, dk):
        cos, sin = ctx.saved_tensors
        return *_apply(dq, dk, cos, sin, True), None, None


def packed_rope(q, k, cos, sin):
    """FP32 SpacetimeRoPE tables repeat the same phase for both 64-wide halves."""
    if (q.ndim != 3 or q.shape != k.shape or q.shape[-1] != 128 or q.shape[1] > 32
            or cos.shape != (q.shape[0], 128) or sin.shape != cos.shape
            or cos.dtype != torch.float32 or sin.dtype != torch.float32):
        raise ValueError("Expected packed Q/K [N,H,128] and FP32 [N,128] RoPE tables")
    return _PackedRoPE.apply(q, k, cos.contiguous(), sin.contiguous())

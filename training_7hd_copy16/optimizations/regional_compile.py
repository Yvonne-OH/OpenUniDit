"""Opt-in compilation of dense DiT tensor regions; attention stays eager.

No modules/parameters are replaced. Warmup uses private Parameter copies, never
production parameters or the DeepSpeed engine, and preserves RNG state.
"""
from collections import Counter
from contextlib import nullcontext
import os
import re
import time

import torch
from torch.nn import functional as F

_EAGER_CALLS = Counter()


def _norm_mod(x, weight, scale, shift, eps):
    if not torch.compiler.is_compiling():
        _EAGER_CALLS['norm_mod'] += 1
    return F.rms_norm(x, (x.shape[-1],), weight, eps) * (1 + scale[:, None]) + shift[:, None]


def _ffn(x, up, down):
    if not torch.compiler.is_compiling():
        _EAGER_CALLS['ffn'] += 1
    return F.linear(F.silu(F.linear(x, up)), down)


def _residual(x, update, gate):
    if not torch.compiler.is_compiling():
        _EAGER_CALLS['residual'] += 1
    return x + update * gate[:, None]


def _prime_dynamo_helpers():
    # PyTorch 2.10 emits these calls before a dynamic graph. Their first call
    # lazily imports torch._dynamo, which would trace the elastic agent's
    # import-hook generator under fullgraph. Populate the normal caches here.
    from torch._dynamo import utils
    enter = getattr(utils, 'record_pregraph_bytecode_enter', None)
    leave = getattr(utils, 'record_pregraph_bytecode_exit', None)
    if enter is not None and leave is not None:
        leave(enter())
    if hasattr(utils, 'call_size'):
        utils.call_size(torch.empty(1, device='cpu'), 0)


class RegionalOps:
    def __init__(self, backend='inductor'):
        _prime_dynamo_helpers()
        self.functions = {
            'norm_mod': torch.compile(_norm_mod, backend=backend, fullgraph=True),
            'ffn': torch.compile(_ffn, backend=backend, fullgraph=True),
            'residual': torch.compile(_residual, backend=backend, fullgraph=True),
        }
        self.disabled = set()
        self.sealed = False
        self.calls = Counter()
        self.eager_baseline = Counter()

    def _call(self, name, *args):
        self.calls[name] += 1
        if name in self.disabled:
            return {'norm_mod': _norm_mod, 'ffn': _ffn, 'residual': _residual}[name](*args)
        # This policy catches guard misses, not runtime/compile exceptions.
        # Never suppress OOM, kernel errors, or numerical failures.
        stance = torch.compiler.set_stance('eager_on_recompile') if self.sealed else nullcontext()
        with stance:
            return self.functions[name](*args)

    def norm_mod(self, x, norm, scale, shift):
        # Normalize slice strides outside the graph; otherwise each image/text
        # combination can specialize the batch stride and exhaust the cache.
        x = x.contiguous()
        torch._dynamo.mark_dynamic(x, 1)
        return self._call('norm_mod', x, norm.weight, scale, shift, norm.eps)

    def ffn(self, x, ff):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        torch._dynamo.mark_dynamic(flat, 0)
        return self._call('ffn', flat, ff[0].weight, ff[2].weight).reshape(shape)

    def residual(self, x, update, gate):
        x, update = x.contiguous(), update.contiguous()
        torch._dynamo.mark_dynamic(x, 1)
        torch._dynamo.mark_dynamic(update, 1)
        return self._call('residual', x, update, gate)

    def seal(self):
        self.sealed = True
        self.calls.clear()
        self.eager_baseline = _EAGER_CALLS.copy()

    def metrics(self):
        return {**{f'compile/regional_calls/{k}': v for k, v in self.calls.items()},
                **{f'compile/regional_eager_calls/{k}': _EAGER_CALLS[k] - self.eager_baseline[k]
                   for k in self.functions}}


def attach_regional_ops(model, backend='inductor'):
    if getattr(model, 'has_moe', False) or not getattr(model, 'mod_adaln', False):
        raise ValueError('regional_compile currently supports dense dual/basis DiT only')
    ops = RegionalOps(backend)
    for block in model.blocks:
        block._regional_ops = ops  # plain Python object: state_dict stays unchanged
    model._regional_ops = ops
    return ops


def warmup_plan(cfg):
    """Use only configured Wan image buckets, actual batch sizes and text limit."""
    dataset = cfg['dataset']
    patch = cfg['model'].get('patch_size', (1, 1, 1))
    if tuple(patch) != (1, 1, 1):
        raise ValueError('regional warmup currently requires Wan image patch_size=[1,1,1]')
    pairs = set()
    for bucket in dataset['buckets']:
        name = bucket.split(':')[-1]
        match = re.fullmatch(r'(\d+)(?:x(\d+)|_square)', name)
        if match is None:
            raise ValueError(f'Unsupported regional warmup image bucket: {bucket}')
        width, height = int(match[1]), int(match[2] or match[1])
        if width % 16 or height % 16:
            raise ValueError(f'Wan image bucket must be divisible by 16: {bucket}')
        sizes = dataset.get('bucket_batch_sizes', {})
        batch = int(sizes.get(bucket, sizes.get(name, cfg['training']['batch_size_per_device'])))
        pairs.add((batch, (width // 16) * (height // 16)))
    maximum = int(cfg['components']['text_encoder'].get('max_length', 1280))
    lengths = sorted({max(2, min(n, maximum)) for n in (2, 128, 512, maximum)})
    plan = [(b, image, text) for b, image in sorted(pairs) for text in lengths]
    # H800, BF16, width 3840, B=4: the norm_mod guard for 342..480
    # is missed by both the 128 and 512 text cases. One pair covers it.
    images = [image for b, image in pairs if b == 4]
    if cfg['model'].get('dim') == 3840 and images and maximum >= 342:
        middle = (4, min(images), min(maximum, 400))
        if middle not in plan:
            plan.append(middle)
    return plan


def _warm_region(model, cfg, ops, name):
    """Use private parameters and the same batch, stride and dynamic axes as training."""
    from types import SimpleNamespace
    block = model.blocks[0]
    weight = block.ff[0].weight
    device, dtype, dim = weight.device, weight.dtype, weight.shape[1]
    if device.type != 'cuda':
        raise ValueError('Production regional warmup requires CUDA')

    def private(p):
        return torch.nn.Parameter(p.detach().clone())

    params = []
    if name == 'ffn':
        up, down = private(weight), private(block.ff[2].weight)
        params = [up, down]
        ff = [SimpleNamespace(weight=up), None, SimpleNamespace(weight=down)]
    elif name == 'norm_mod':
        params = [private(block.norm1.weight)]
        norm = SimpleNamespace(weight=params[0], eps=block.norm1.eps)
    with torch.random.fork_rng(devices=[device.index]):
        for batch, image, text in warmup_plan(cfg):
            def random(*shape):
                return torch.randn(*shape, device=device, dtype=dtype, requires_grad=True)

            x = random(batch, image + text, dim)
            inputs = [x]
            if name == 'ffn':
                out = ops.ffn(x, ff)
                out_img = ops.ffn(x[:, :image].contiguous(), ff)
                loss = out.float().square().mean() + out_img.float().square().mean()
            else:
                mods = random(batch, dim * 6)
                inputs.append(mods)
                shift, scale, gate, _, _, _ = mods.chunk(6, -1)
                if name == 'norm_mod':
                    a = ops.norm_mod(x[:, :image], norm, scale, shift)
                    b = ops.norm_mod(x[:, image:], norm, scale, shift)
                else:
                    update = random(*x.shape)
                    inputs.append(update)
                    a = ops.residual(x[:, :image], update[:, :image], gate)
                    b = ops.residual(x[:, image:], update[:, image:], gate)
                loss = a.float().square().mean() + b.float().square().mean()
            loss.backward()
            if not torch.isfinite(loss).item() or not all(
                    torch.isfinite(p.grad).all().item() for p in inputs + params):
                raise FloatingPointError(f'Nonfinite {name} warmup loss or gradient')
            for p in params:
                p.grad = None
    torch.cuda.synchronize(device)


def _recoverable(exc):
    """Fail closed on wrapped errors and Unsupported subclasses such as UserError."""
    from torch._dynamo.exc import Unsupported
    return (type(exc) is Unsupported and exc.__cause__ is None and exc.__context__ is None
            and not re.search(r'cuda|nccl|out.?of.?memory|\boom\b|\bnan\b|\binf\b|non.?finite|'
                              r'overflow|numerical|floating.?point|division by zero|device.side assert',
                              str(exc), flags=re.I))


def _warm_phase(model, cfg, ops, logger, name, phase, active, status):
    # Preallocated before the attempt. All peers vote even if only local leaders
    # warmed up. A fatal failure takes priority over a recoverable refusal.
    error = None
    code = 0
    if active:
        try:
            with torch._dynamo.config.patch(verbose=True):
                _warm_region(model, cfg, ops, name)
        except Exception as exc:
            if _recoverable(exc):
                code = 1
                import inspect
                import traceback
                for frame, _ in traceback.walk_tb(exc.__traceback__):
                    obj = frame.f_locals.get('code')
                    if inspect.iscode(obj) and obj.co_flags & inspect.CO_GENERATOR:
                        logger.warning('Dynamo generator: %s %s:%s', obj.co_name,
                                       obj.co_filename, obj.co_firstlineno)
                        break
                logger.warning('regional warmup %s %s: Dynamo Unsupported: %s',
                               phase, name, str(exc).splitlines()[:1])
            else:
                error, code = exc, 2
    if status is not None:
        status.fill_(code)
        torch.distributed.all_reduce(status, op=torch.distributed.ReduceOp.MAX)
        code = int(status.item())
    if error is not None:
        raise error
    if code == 2:
        raise RuntimeError(f'Fatal regional warmup error on another rank: {phase} {name}')
    if code == 1:
        ops.disabled.add(name)
        logger.warning('regional warmup %s: disabling %s on all ranks (Dynamo Unsupported)',
                       phase, name)


def _warm_all(model, cfg, ops, logger, distributed):
    start = time.perf_counter()
    phases = [('local', True)]
    status = None
    if distributed:
        leader = int(os.environ.get('LOCAL_RANK', '0')) == 0
        phases = [('leader', leader), ('followers', not leader)]
        status = torch.zeros(1, device=model.blocks[0].ff[0].weight.device, dtype=torch.int32)
    for phase, active in phases:
        for name in ('ffn', 'residual', 'norm_mod'):
            if name not in ops.disabled:
                _warm_phase(model, cfg, ops, logger, name, phase, active, status)
    ops.seal()
    enabled = sorted(set(ops.functions) - ops.disabled)
    if not enabled:
        for block in model.blocks:
            del block._regional_ops
        del model._regional_ops
    logger.info('regional compile warmup complete: %.1fs; enabled=%s disabled=%s; guard misses use eager',
                time.perf_counter() - start, enabled, sorted(ops.disabled))


def warmup_regional(model, cfg, ops, logger):
    _warm_all(model, cfg, ops, logger, False)


def warmup_regional_distributed(model, cfg, ops, logger):
    """Vote on every region before moving from node-local leaders to followers."""
    dist = torch.distributed
    _warm_all(model, cfg, ops, logger, dist.is_available() and dist.is_initialized())

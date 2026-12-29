"""Trigger a single frozen VAE encode as the last microbatch reaches block 0 in backward."""
from contextlib import contextmanager

@contextmanager
def once_on_backward(block, launch):
    # Remove the forward hook before any checkpoint recomputation.
    import torch
    placed = []
    def capture(module, args, output):
        if placed or not torch.is_tensor(output) or not output.requires_grad:
            raise RuntimeError('unexpected activation for early VAE')
        def on_grad(grad):
            if not placed or placed[0] != 1:
                raise RuntimeError('duplicate early VAE')
            placed[0] = 2
            with torch.no_grad():
                launch()
            return None
        output.register_hook(on_grad)
        placed.append(1)
    handle=block.register_forward_hook(capture)
    try:
        yield
        if placed!=[1]:raise RuntimeError('missing forward hook')
    finally:
        handle.remove()

def timing_candidate(ref, control):
    # Only use the measured 720p VAE pipeline. No concurrent workspace
    # for other resolutions, H2D-only anchors, or near-limit configurations.
    from .schedule3_185 import ok
    return (tuple(ref)==(2,6,1,'tail',6,0) and ok(control)
            and control['peak']<=68 and control['free']>=6.25)

def early_tag(tag):
    return tag in ('early','EB1','EB2')

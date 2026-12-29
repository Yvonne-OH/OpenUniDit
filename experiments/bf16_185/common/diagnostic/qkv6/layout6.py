"""Isolated interleaved-to-planar QKV layout candidate. No global activation on import."""
import torch

def split_projection(packed,heads):
    if packed.ndim!=2 or packed.shape[1]!=3*heads*128 or not packed.is_contiguous():
        raise ValueError('expected packed contiguous QKV projection')
    width=heads*128
    q,k,v=torch.ops.aten.split_with_sizes_copy.default(packed,[width,width,width],1)
    return q.view(-1,heads,128),k.view(-1,heads,128),v.view(-1,heads,128)

def planar_attention(module,block,y,cos,sin,sequence):
    # Do not keep a second reference to the interleaved projection during RMSNorm.
    q,k,v=split_projection(block.qkv(y),block.heads)
    q,k=block.q_norm(q),block.k_norm(k)
    if y.is_cuda:
        if not (module._FA3 and block.fused_ops and block.heads==30 and
                q.dtype==k.dtype==v.dtype==torch.bfloat16):
            raise ValueError('ineligible fused GPU path')
        from models.fused_rope import packed_rope
        q,k=packed_rope(q,k,cos[:,0],sin[:,0])
    else:
        q,k=q.float(),k.float()
        q=(q*cos+module.rotate_half(q)*sin).to(v.dtype)
        k=(k*cos+module.rotate_half(k)*sin).to(v.dtype)
    return sequence.attention(q,k,v,module._fa3_varlen if module._FA3 else None).flatten(1)

class Switch:
    def __init__(self,module,blocks):
        self.original=module._packed_attention
        self.module=module
        self.targets=frozenset(id(b) for b in blocks)
        if len(self.targets)!=36:raise ValueError('DiT blocks only')
        self.calls=0
    def dispatch(self,block,y,cos,sin,sequence):
        if id(block) not in self.targets:
            return self.original(block,y,cos,sin,sequence)
        self.calls+=1
        return planar_attention(self.module,block,y,cos,sin,sequence)
    def configure(self,yes):
        if self.module._packed_attention not in (self.original,self.dispatch):
            raise RuntimeError('unexpected attention wrapper')
        self.calls=0
        self.module._packed_attention=self.dispatch if yes else self.original

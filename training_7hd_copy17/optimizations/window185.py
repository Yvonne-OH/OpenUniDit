"""Per-window attention retention, configured before the first microbatch."""
from .attn185 import AttentionCache, fit_layers

# Cache size follows actual packed rows; the FA3 kernel keeps its original
# max_seqlen argument. Include the full configured text limit, even for CFG.
TOKEN_LIMITS=(3600+2048,4096+2048,8160+2048,16384+2048)

def budget(row, max_tokens_per_sample=None):
    if max_tokens_per_sample is None:
        max_tokens_per_sample=TOKEN_LIMITS[row['k']] if 'k' in row else 18432
    # row must use global MIN(free) and MAX(peak, retry, fallback, mismatch)
    if any(row[key] for key in ('retry','fallback','mismatch')):
        return 0
    if not (0 < max_tokens_per_sample <= 18432 and row['b'] in (1,2,4)):
        raise ValueError('unexpected image bound or microbatch')
    return len(fit_layers(range(row['ac']),row['free'],row['peak'],row['b']*max_tokens_per_sample))

def begin(model, count, op=None):
    if not isinstance(count,int) or not 0 <= count <= len(model._ac_block_ids):
        raise ValueError('invalid attention retention count')
    if count and not (model.activation_checkpointing and model.packed_dit and model.training):
        raise ValueError('requires checkpointed packed training')
    ids=frozenset(sorted(model._ac_block_ids)[:count])
    model._retain_attention_ids=ids
    model._attention_cache=AttentionCache(op) if count else None
    return tuple(sorted(ids))

def counts(model, steps, gas, calls_per_block=1):
    cache=model._attention_cache
    expected=steps*gas*calls_per_block*len(model._retain_attention_ids)
    saved,reused=(cache.saved,cache.reused) if cache is not None else (0,0)
    return dict(attn_saved=saved, attn_reused=reused, attn_expected=expected,
                attn_bad=int(saved!=expected or reused!=expected))

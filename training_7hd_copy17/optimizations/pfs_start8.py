"""Only permute whole local requests within shape and the first save interval."""
from pathlib import Path
import hashlib,json,io
import numpy as np

def front(stream,requests):
    opt=stream.options.get('pfs_start8')
    if not opt or stream.cursor.frontier>=opt['size']:return requests
    sampler=stream.sampler
    folder=Path(opt['directory'])
    raw=(folder/'index.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=opt['digest']:raise ValueError('PFS start index mismatch')
    spec=json.loads(raw)
    if not (stream.cursor.epoch==0 and not stream.cursor.frontier and not stream.cursor.ranges
            and sampler.world_size==256 and spec['plan']==sampler.plan_id
            and opt['size']==spec['size']==stream.training_cfg['checkpointing_steps']
            and spec['pfs'][:2]==[0,1]):
        raise ValueError('PFS start only on fresh verified plan')
    rank=sampler.rank
    raw=(folder/f'{rank}.npy').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=spec['files'][rank]:raise ValueError('invalid local PFS plan')
    ids=np.load(io.BytesIO(raw),allow_pickle=False)
    if ids.shape!=(spec['size'],4) or ids.dtype!=np.int32:raise ValueError('bad PFS plan shape')
    stream.pfs_first=True
    stream.logger.info('PFS8 first two updates local, %d PFS batches in startup, BOS downloads asynchronous',len(spec['pfs']))
    def mapped():
        for req in requests:
            e,t,_=req[0]
            if t<len(ids):
                if t in spec['pfs'] and stream.data.bos_prefetch_specs(ids[t].tolist()):
                    raise ValueError('PFS startup contained BOS data')
                yield [(e,t,int(i)) for i in ids[t]]
            else:yield req
    return mapped()

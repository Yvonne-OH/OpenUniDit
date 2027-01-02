"""Emergency whole updates from untouched PFS plan tails, exact pixel dimensions."""
from pathlib import Path
from copy import copy
import hashlib, json, os, time
import numpy as np
from data.datasets.video_decode import MediaDecodeError,MediaTransientIOError,MediaDeadlineError
RECOVERABLE=(MediaDecodeError,MediaTransientIOError,MediaDeadlineError)

class Reserve:
    def __init__(self, settings, rank):
        self.rank=rank
        root=Path(settings['directory'])
        self.ledger=root/'ledger'
        self.pools={}
        for k,sha in sorted(settings['files'].items(),reverse=True):
            p=root/('standby-'+k+'.npy')
            if hashlib.sha256(p.read_bytes()).hexdigest()!=sha:
                raise ValueError('PFS standby fingerprint')
            v=np.load(p,mmap_mode='r',allow_pickle=False)
            if v.shape[1:]!=(256,4) or v.dtype!=np.int32 or not 0<=rank<256:
                raise ValueError('PFS standby dimensions')
            self.pools[k]=v
        # Copy18 frozen tail extension. Keep the configured base and ledger intact.
        if [len(self.pools[k]) for k in ('1024_square','512_square','256_square')] != [512,5,2]:
            raise ValueError('unexpected base reserve layout')
        import io
        raw=Path(__file__).with_name('standby-1024_square.npy').read_bytes()
        if hashlib.sha256(raw).hexdigest()!='6befc60e1c7af02f2318a124fd74d41fbd0cbb53e99ef3005d89e9992237dd4a':
            raise ValueError('reserve extension fingerprint')
        expanded=np.load(io.BytesIO(raw),allow_pickle=False)
        if (expanded.dtype!=np.int32 or expanded.shape!=(918,256,4)
                or not np.array_equal(expanded[:512],self.pools['1024_square'])):
            raise ValueError('reserve extension prefix')
        expanded.flags.writeable=False
        self.pools['1024_square']=expanded
        self.groups=[(k,i) for k in ('1024_square','512_square','256_square')
                     for i in range(len(self.pools[k]))]
        # Append rather than renumbering the 135 previously published groups.
        self.groups.sort(key=lambda t: t[0]=='1024_square' and t[1]>=128)
        self.capacity=len(self.groups)

    def assign(self, tag, original, attempt):
        # Only rank zero writes. Reuse the exact same group on prefetch rollback.
        if self.rank!=0:raise ValueError('non-owner standby allocation')
        key=f'{tag[0]}-{tag[1]}-{attempt}'
        file=self.ledger/(key+'.json')
        if file.exists():
            record=json.loads(file.read_text())
            if record['original']!=original:raise ValueError('standby plan changed')
            return record['group']
        used={json.loads(p.read_text())['group'] for p in self.ledger.glob('*.json')}
        group=next((g for g,(k,i) in enumerate(self.groups) if k!=original and g not in used),-1)
        if group<0:
            # When no other bucket remains, a full native batch is still valid.
            group=next((g for g in range(self.capacity) if g not in used),-1)
        if group<0:raise RuntimeError('native standby exhausted')
        tmp=file.with_suffix('.tmp-'+str(os.getpid()))
        tmp.write_text(json.dumps(dict(original=original,group=group,actual=self.groups[group][0])))
        os.link(tmp,file)
        tmp.unlink()
        return group

    def load(self, stream, group):
        if not 0<=group<self.capacity:raise RuntimeError('invalid standby group')
        k,i=self.groups[group]
        reader=copy(stream.data)
        reader.preprocess_style='native185'
        end=time.monotonic()+30.
        items=[]
        for j in self.pools[k][i,self.rank]:
            r=reader.records[int(j)]
            if (r['bucket']!=k or not r['image_path'].startswith('tar://')
                    or r.get('is_edit') or int(j) in reader.large_images.rows):
                raise ValueError('invalid native standby record')
            items.append(reader._load_item(int(j),deadline=end))
        return stream._collate.collate_fn(items)

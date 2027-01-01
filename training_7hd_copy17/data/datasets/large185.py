"""Bounded, identity-pinned RGB side cache for the copy6 frozen plan."""
import hashlib
import json
from pathlib import Path

def identity(row, bucket):
    assert not row.get('is_edit')
    fields = [row['image_path'], (row.get('metadata') or {}).get('bos',{}).get('sha256'), bucket, 'cover']
    return hashlib.sha256(json.dumps(fields,sort_keys=True).encode()).hexdigest()

class LargeImages:
    def __init__(self, settings):
        self.root = Path(settings['directory'])
        raw = (self.root/'index.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != settings['digest']:
            raise ValueError('image cache manifest mismatch')
        self.rows = {int(k): v for k,v in json.loads(raw).items()}
        if len(self.rows) != settings['entries']:
            raise ValueError('image cache coverage mismatch')

    def load(self,index,row,bucket,style):
        import numpy as np
        from data.datasets.image_database import parse_bucket
        k, digest = self.rows[index]
        if style!='cover' or identity(row,bucket)!=k:
            raise ValueError('image cache identity mismatch')
        w,h=parse_bucket(bucket)
        path=self.root/(k+'.rgb')
        if path.stat().st_size!=3*w*h:
            raise ValueError('image cache length mismatch')
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=digest:
            raise ValueError('image cache payload mismatch')
        return np.frombuffer(raw,dtype=np.uint8).reshape(3,1,h,w)

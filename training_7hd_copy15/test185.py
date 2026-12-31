"""CPU-only checks for the two launchers. No model or dataset access."""
import sys
import tempfile
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import torch
import yaml
ROOT=Path(__file__).resolve().parent
def build(tree):pass
def check(mode,stage):return None,yaml.safe_load((ROOT/'../configs/stage_1_5b_qwen35_9b_tar_7hd_copy13.yaml').read_text())
from runtime185 import split, ordered, Policy, KEYS

sys.path.insert(0, str(ROOT))
from data.samplers.bucket_sampler import BucketBatchSampler


def fake_batch(key):
    w,h = (map(int,key.split('x')) if 'x' in key else [int(key.split('_')[0])]*2)
    return dict(captions=list('abcd'), image_paths=list('ABCD'), sample_metadata=list(range(4)),
                pixel_values=np.broadcast_to(np.float32(0), (4,3,1,h,w)))


class Test185(unittest.TestCase):
    def test_split(self):
        cfg=check('fast',1)[1]
        policy=dict(cfg['fast_185'],buckets=cfg['dataset']['buckets'])
        for name in policy['buckets']:
            batch=fake_batch(name)
            k,parts=split(batch,(0,1),policy)
            self.assertEqual(k,name)
            self.assertEqual(len(parts),2 if k in policy['profiles'] else 1)
            for field in ('captions','image_paths','sample_metadata'):
                self.assertEqual(sum([x[field] for x,c in parts],[]),batch[field])
            self.assertEqual(sum(len(x['pixel_values']) for x,c in parts)*256,1024)
            self.assertEqual(len(set(c for x,c in parts)),len(parts))
    def test_reorder(self):
        rows=[((2,i),None,None) for i in (1,3,0,2)]
        stream=NS(cursor=NS(epoch=2,frontier=0),_warm_buffer=deque(rows[:1]),iterator=iter(rows[1:]))
        for i in range(4):
            stream.cursor.frontier=i
            ordered(stream)
            self.assertEqual(stream._warm_buffer.popleft()[0],(2,i))

    def test_lookahead(self):
        cfg=check('fast',3)[1]
        p=Policy.__new__(Policy)
        p.policy=dict(cfg['fast_185'],buckets=cfg['dataset']['buckets'])
        raw=(fake_batch('1024_square'),(2,17),1.,.5)
        def plan(parts,cached,tokenize):
            return [NS(source_index=i,batch=x,cursor=c) for i,(x,c) in reversed(list(enumerate(parts)))]
        queue,ordered_plan,first=p.prefetch(lambda slot:raw,None,plan)
        self.assertIs(queue[0],raw)
        self.assertEqual(first[0]['captions'],list('cd'))
        self.assertEqual(first[1],(2,67))
        self.assertEqual(ordered_plan[1].cursor,(2,65))
        self.assertEqual(p.pending_name,'1024_square')
        with self.assertRaises(RuntimeError):
            p.prefetch(lambda slot:(None,None,0.,0.),None,plan)
        with self.assertRaises(ValueError):
            split(fake_batch('512x256'),(0,1),p.policy)

    def test_transition(self):
        with tempfile.TemporaryDirectory() as tmp:
            build(Path(tmp))
            sys.path.insert(0,tmp)
            try:
                from optimizations import window185
                import consensus185, overlap185
                _,cfg=check('fast',3)
                p=Policy.__new__(Policy)
                p.policy=dict(cfg['fast_185'],buckets=cfg['dataset']['buckets'])
                from comm6 import Comm
                p.comm=Comm(cfg,NS(bit16_groups=[[torch.zeros(1)]]),torch.cuda,Mock(),1)
                p.dev='cpu'
                p.gc=p.major=None
                p.gdn=NS(fallbacks=0)
                p.rank=1
                p.busy=False
                p.seen=set()
                p.budgets={}
                p.ff,p.qkv,p.router,p.project=Mock(),Mock(),Mock(),Mock()
                e=p.e=Mock(micro_steps=0)
                e.module=NS(training=True,packed_dit=True)
                e.train_batch_size.return_value=1024
                e.gradient_accumulation_steps.side_effect=lambda:1024//(256*e.set_train_micro_batch_size.call_args.args[0])
                with patch.object(torch.distributed,"get_world_size",return_value=256), patch.object(window185,'AttentionCache',side_effect=lambda op:NS(saved=0,reused=0)), \
                     patch.object(consensus185,'gather',side_effect=lambda x:x.repeat(256,1)), \
                     patch.object(overlap185,'clean',return_value=e.optimizer), \
                     patch.object(torch.cuda,'memory_stats',return_value={'num_alloc_retries':0}), \
                     patch.object(torch.cuda,'reset_peak_memory_stats'):
                    for i,k in enumerate(p.policy['buckets'],1):
                        p.begin((fake_batch(k),(0,i)),None,i)
                        for j in range(p.gas):
                            p.micro(j)
                            e.set_gradient_accumulation_boundary.assert_called_with(j==p.gas-1)
                            e.micro_steps+=1
                        self.assertEqual(e.optimizer.gradient_accumulation_steps,2 if k in p.policy['profiles'] else 1)
                        self.assertEqual(len(e.module._ac_block_ids),p.policy['profiles'].get(k,{}).get('checkpoint_blocks',0))
                        p.busy=False
                    with patch.object(consensus185,'gather',side_effect=lambda x:x.repeat(256,1)+1):
                        with self.assertRaisesRegex(RuntimeError,'ranks disagree'):
                            p.begin((fake_batch(KEYS[0]),(0,6)),None,6)
            finally:
                sys.path.remove(tmp)


if __name__=='__main__':
    unittest.main()

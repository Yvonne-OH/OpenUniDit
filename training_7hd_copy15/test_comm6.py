from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import unittest
import yaml,torch
from comm6 import BASE,SMALL,Trial,Comm,validate
from runtime185 import Policy
from test185 import fake_batch
cfg=yaml.safe_load(Path('../configs/stage_1_5b_qwen35_9b_tar_7hd_copy6.yaml').read_text())
opts=cfg['fast_185']['communication']

class CommTest(unittest.TestCase):
    def fake(self):
        return Comm(cfg,NS(bit16_groups=[[torch.zeros(1)]]),torch.cuda,Mock(),0)
    def test_guard(self):
        with self.assertRaises(ValueError):
            validate(opts,dict(cfg['distributed']['zero_optimization'],reduce_scatter=True))
        with self.assertRaises(ValueError):
            Comm(cfg,NS(bit16_groups=[[NS(numel=lambda:SMALL+1)]]),torch.cuda,Mock(),0)
    def test_choices(self):
        for key in cfg['dataset']['buckets']:
            hd=key in cfg['fast_185']['profiles']
            c=self.fake()
            self.assertEqual(c.choose(key,0,hd,False,1)[:2],(False,BASE))
            for i in range(50):
                enabled,size,probe=c.choose(key,4 if hd else 0,hd,True,i+2)
                trial=13<=i<=37
                self.assertEqual((enabled,size,probe),(hd or trial, SMALL if trial and hd else BASE,i in (0,13)))
                c.finish(i+2,[900 if trial else 1000,1530 if trial else 1600,250],probe,0,12,62,24,100)
            self.assertTrue(c.trial.decision)
            self.assertEqual(c.choose(key,4 if hd else 0,hd,True,52)[:2],(True,SMALL if hd else BASE))
    def test_fallback(self):
        for reason in ('slow','p95','reverse','wall','gdn','free','nan'):
            t=Trial(opts)
            for i in range(48):
                b=12<=i<36
                v=920 if b else 1000
                if b and (reason=='slow' or (reason=='p95' and i in (21,29)) or (reason=='reverse' and i>=24)):
                    v=1150
                if reason=='nan' and b:v=float('nan')
                t.add(v,1700 if b and reason=='wall' else v+500,check=False,
                      fallback=reason=='gdn' and b,free=5.4 if reason=='free' and b else 11,peak=60)
            self.assertIs(t.decision,False,reason)
    def test_native_reduction(self):
        p=Policy.__new__(Policy)
        p.comm=self.fake()
        p.gas=2;p.name='1024_square';p.n=4;p.expected=21;p.verify=False;p.sequences={}
        p.original=Mock(side_effect=lambda x,ty:x)
        for step in (1,15,41,60):
            p.comm.choose(p.name,p.n,True,True,step);p.comm.sample=False
            p.bucket=SMALL if step==15 else BASE
            p.entries=[];p.ar_elements=p.ar_calls=0
            for j in range(2):
                p.index=j
                for n in ([5,6,10] if p.bucket==SMALL else [10,11]):
                    x=torch.ones(n,dtype=torch.bfloat16)
                    self.assertTrue(p.reduce(x,x.dtype) is x)
                p.backward_done()
            self.assertEqual(p.ar_elements,42)
        self.assertEqual(p.original.call_count,18)
        p.entries=[(3,'torch.bfloat16')]
        with self.assertRaises(RuntimeError):p.backward_done()
    def test_switch(self):
        from optimizations import window185
        import consensus185,overlap185
        p=Policy.__new__(Policy)
        p.policy=dict(cfg['fast_185'],buckets=cfg['dataset']['buckets'])
        p.comm=self.fake();p.gc=p.major=None;p.dev='cpu';p.rank=1
        p.gdn=NS(fallbacks=0);p.seen=set();p.budgets={};p.busy=False
        p.ff,p.qkv,p.router,p.project=Mock(),Mock(),Mock(),Mock()
        e=p.e=Mock(micro_steps=0)
        e.module=NS(training=True,packed_dit=True)
        e.train_batch_size.return_value=1024
        e.gradient_accumulation_steps.side_effect=lambda:4//e.set_train_micro_batch_size.call_args.args[0]
        with patch.object(torch.distributed,'get_world_size',return_value=256),patch.object(window185,'AttentionCache',side_effect=lambda op:NS(saved=0,reused=0)),patch.object(consensus185,'gather',side_effect=lambda x:x.repeat(256,1)),patch.object(overlap185,'clean',return_value=e.optimizer),patch.object(overlap185,'allowance',return_value=True),patch.object(torch.cuda,'memory_stats',return_value={'num_alloc_retries':0}),patch.object(torch.cuda,'reset_peak_memory_stats'):
            for name in p.policy['buckets']:
                hd=name in p.policy['profiles'];keep=p.policy['profiles'].get(name,{}).get('ffn_keep',0)
                p.budgets[name,0]=p.budgets[name,keep]=(15,60)
                for i in range(50):
                    p.begin((fake_batch(name),(0,i)),None,2001+i)
                    b=13<=i<=37
                    self.assertEqual(e.optimizer.reduce_bucket_size,SMALL if hd and b else BASE)
                    self.assertEqual(e.optimizer.overlap_comm,hd or b)
                    p.comm.finish(2001+i,[800 if b else 1000,1100 if b else 1300,180],p.verify,0,10,65,24,30)
                    p.seen.add(p.arm);p.busy=False
                self.assertTrue(p.comm.trial.decision)
if __name__=='__main__':unittest.main()

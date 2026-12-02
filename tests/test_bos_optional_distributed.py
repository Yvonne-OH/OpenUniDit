"""Real two-rank trainer collectives: one/all BOS lanes unavailable."""
import ast
import datetime
import json
import logging
from pathlib import Path
import tempfile
import time
import unittest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank,path):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+path+'/store',rank=rank,world_size=2,
                            timeout=datetime.timedelta(seconds=40))
    import test_bos_optional as fixture
    from optimizations.opportunistic_bos import IndependentQuotaSampler,OptionalBosStream
    from optimizations.ready_data_stream import gather_data_state,select_data_state,REQUEST_KEY
    source=Path(__file__).resolve().parents[1]/'scripts/train/train_giga_exp.py'
    tree=ast.parse(source.read_text());scope={'torch':torch,'dist':dist,'time':time}
    funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {'next_training_batch','_data_error_category'}]
    exec(compile(ast.Module(body=funcs,type_ignores=[]),str(source),'exec'),scope)
    fixture.Tests.setUpClass()
    results=[]
    try:
        for case in ('one_dead','all_dead'):
            context=fixture.Tests('runTest');context.setUp()
            context.network['delay']=5 if case=='all_dead' or rank==1 else 0
            data=fixture.MixedDataset(context.cfg,context.spec,pfs=32,bos=16)
            sampler=IndependentQuotaSampler(data,2,batch_size=2,rank=rank,world_size=2,seed=42)
            stream=OptionalBosStream(data,sampler,{'num_workers':1,'prefetch_factor':2},logging.getLogger(case),
                                     signature='two-rank',collate_fn=fixture.collate)
            try:
                stream.wait_ready(2,3)
                if case=='one_dead' and rank==0:
                    deadline=time.monotonic()+4
                    while stream._bos_queue.empty() and time.monotonic()<deadline:time.sleep(.01)
                    assert not stream._bos_queue.empty()
                dist.barrier();start=time.monotonic();values=[];tags=[]
                while True:
                    batch=scope['next_training_batch'](stream,torch.device('cpu'),logging.getLogger(case),0,len(tags))
                    if stream.quota_exhausted:break
                    assert batch is not None
                    values+=batch['values'];tags.append(batch[REQUEST_KEY])
                elapsed=time.monotonic()-start
                assert len(values)==32 and all(i<32 for i in values)
                assert len(set(tags))==16 and stream._pfs_remaining==0 and stream._bos_remaining==8
                assert elapsed<2.5,elapsed
                saved=gather_data_state(stream)
                local=select_data_state(json.loads(json.dumps(saved)),'two-rank',rank,2,len(sampler))
                assert local is not None
                results.append({'case':case,'rank':rank,'pfs_samples':len(values),'bos_samples':0,
                                'elapsed_seconds':elapsed,'remaining_bos_batches':stream._bos_remaining})
            finally:stream.close();context.tearDown()
        Path(path,f'rank-{rank}.json').write_text(json.dumps(results))
        dist.barrier()
    finally:
        fixture.Tests.tearDownClass();dist.destroy_process_group()


class Tests(unittest.TestCase):
    def test_one_and_all_dead_bos_keep_both_ranks_on_pfs(self):
        with tempfile.TemporaryDirectory() as path:
            mp.spawn(worker,args=(path,),nprocs=2,join=True)
            rows=[json.loads(p.read_text()) for p in Path(path).glob('rank-*.json')]
            self.assertEqual(len(rows),2)
            print('OPTIONAL_BOS_GLOO',json.dumps(rows))

if __name__=='__main__':unittest.main()

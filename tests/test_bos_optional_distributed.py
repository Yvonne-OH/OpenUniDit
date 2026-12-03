"""Real two-rank trainer collectives: one/all BOS lanes unavailable."""
import ast
import datetime
import json
import logging
import os
from pathlib import Path
import tempfile
import time
import unittest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank,path):
    # torchrun sets this in production. Without it, the slow fixture rank can
    # reserve the whole test cache before the healthy rank can reserve a batch.
    os.environ["LOCAL_WORLD_SIZE"] = "2"
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+path+'/store',rank=rank,world_size=2,
                            timeout=datetime.timedelta(seconds=40))
    import test_bos_optional as fixture
    from optimizations.opportunistic_bos import IndependentQuotaSampler,OptionalBosStream
    from optimizations.ready_data_stream import gather_data_state,select_data_state,REQUEST_KEY
    source=Path(__file__).resolve().parents[1]/'scripts/train/train_giga_exp.py'
    tree=ast.parse(source.read_text());scope={'torch':torch,'dist':dist,'time':time}
    funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {'next_training_batch','_data_error_category','sample_loss_scale'}]
    exec(compile(ast.Module(body=funcs,type_ignores=[]),str(source),'exec'),scope)
    fixture.Tests.setUpClass()
    results=[]
    try:
        for case in ('one_dead','all_dead','one_denied'):
            context=fixture.Tests('runTest');context.setUp()
            context.network['delay']=5 if case=='all_dead' or (case=='one_dead' and rank==1) else 0
            if case == 'one_denied' and rank == 1:
                context.network['status'] = 403
            shared = Path(path, case)
            context.cfg['cache_dir'] = str(shared)
            context.cfg['cache_bytes'] *= 4
            data=fixture.MixedDataset(context.cfg,context.spec,pfs=32,bos=16)
            sampler=IndependentQuotaSampler(data,2,batch_size=2,rank=rank,world_size=2,seed=42)
            stream=OptionalBosStream(data,sampler,{'num_workers':1,'prefetch_factor':2},logging.getLogger(case),
                                     signature='two-rank',collate_fn=fixture.collate)
            try:
                stream.wait_ready(2,3)
                if case!='all_dead' and rank==0:
                    deadline=time.monotonic()+12
                    while stream._bos_queue.empty() and time.monotonic()<deadline:time.sleep(.01)
                    assert not stream._bos_queue.empty(), (case, stream._bos_error)
                dist.barrier();start=time.monotonic();values=[];tags=[];padding=0
                while True:
                    batch=scope['next_training_batch'](stream,torch.device('cpu'),logging.getLogger(case),0,len(tags))
                    if stream.quota_exhausted:break
                    assert batch is not None
                    if batch.get('_optional_bos_padding'):
                        before = stream.state_dict()
                        stream.defer_batch(batch)
                        assert stream.state_dict() == before
                        assert stream.state_dict(pending_batch=batch, unconsumed_batches=[batch]) == before
                        padding += 1
                    else:
                        values += batch['values']
                        tags.append(batch[REQUEST_KEY])
                    count = 0 if batch.get('_optional_bos_padding') else len(batch['values'])
                    scale = scope['sample_loss_scale'](count, 1, torch.device('cpu'))
                    model_param = torch.tensor(2., requires_grad=True)
                    pred = model_param.expand(2)
                    loss = pred[:0].sum() if count == 0 else pred.sum() * scale
                    gradient, = torch.autograd.grad(loss, model_param)
                    dist.all_reduce(gradient)
                    assert gradient.item() / 2 == 1.
                elapsed=time.monotonic()-start
                bos_samples = sum(i >= 32 for i in values)
                assert len([i for i in values if i < 32]) == 32
                assert stream._pfs_remaining == 0
                assert len(set(tags)) == len(tags) == len(values) // 2
                if case == 'all_dead' or rank == 1:
                    assert bos_samples == 0 and stream._bos_remaining == 8
                    if case != 'all_dead':
                        assert padding > 0
                else:
                    assert bos_samples > 0
                    assert stream._bos_remaining == 8 - bos_samples // 2
                    assert padding == 0
                roots = list(shared.glob('node-download-*'))
                assert len(roots) == 1
                starts = [json.loads(line) for line in (roots[0] / 'events.jsonl').read_text().splitlines()]
                assert sum(row['event'] == 'node_scheduler_started' for row in starts) == 1
                assert elapsed<2.5,elapsed
                saved=gather_data_state(stream)
                local=select_data_state(json.loads(json.dumps(saved)),'two-rank',rank,2,len(sampler))
                assert local is not None
                results.append({'case':case,'rank':rank,'pfs_samples':len(values)-bos_samples,'bos_samples':bos_samples,
                                'elapsed_seconds':elapsed,'padding_batches':padding,'remaining_bos_batches':stream._bos_remaining})
            finally:stream.close();context.tearDown()
        Path(path,f'rank-{rank}.json').write_text(json.dumps(results))
        dist.barrier()
    finally:
        fixture.Tests.tearDownClass();dist.destroy_process_group()


class Tests(unittest.TestCase):
    def test_ready_rank_consumes_even_when_peer_times_out_or_fails(self):
        with tempfile.TemporaryDirectory() as path:
            mp.spawn(worker,args=(path,),nprocs=2,join=True)
            rows=[json.loads(p.read_text()) for p in Path(path).glob('rank-*.json')]
            self.assertEqual(len(rows),2)
            print('OPTIONAL_BOS_GLOO',json.dumps(rows))

if __name__=='__main__':unittest.main()

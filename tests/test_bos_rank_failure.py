"""Exercise the trainer's actual failure collective on two CPU/Gloo ranks."""
import ast
import datetime
import logging
from pathlib import Path
import tempfile
import time
import unittest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def run(rank, rendezvous):
    dist.init_process_group('gloo',init_method='file://'+rendezvous,rank=rank,world_size=2,timeout=datetime.timedelta(seconds=20))
    try:
        tree=ast.parse((Path(__file__).resolve().parents[1]/'scripts/train/train_giga_exp.py').read_text())
        names={'_data_error_category','next_training_batch'}
        module=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[])
        scope={'torch':torch,'dist':dist,'time':time}
        exec(compile(module,'trainer_failure_functions','exec'),scope)
        from data.datasets.video_decode import MediaExecutorBugError
        from optimizations.ready_data_stream import TaggedDataError
        class Stream:
            ready_first=False
            def next_batch(self):
                if rank==0:
                    raise TaggedDataError((0,1),{'category':'executor_bug','message':'BOS retry budget exhausted'})
                return {'pixels':'ready'}
        try:scope['next_training_batch'](Stream(),torch.device('cpu'),logging.getLogger('test'),0,0)
        except RuntimeError as e:assert 'fatal DataLoader' in str(e)
        else:raise AssertionError('Both ranks must stop before backward')
        dist.barrier()
    finally:dist.destroy_process_group()


class Tests(unittest.TestCase):
    def test_both_ranks_abort_before_backward(self):
        with tempfile.TemporaryDirectory() as t:mp.spawn(run,args=(t+'/store',),nprocs=2,join=True)

if __name__=='__main__':unittest.main()

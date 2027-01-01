"""Run from training_7hd_copy17: CUDA_VISIBLE_DEVICES='' python -B test_cpu_plan16.py.
Optional torchrun --standalone --nproc-per-node=2 for local Gloo.
"""
import ast
import os
from pathlib import Path
import runpy
from statistics import median
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import torch
import torch.distributed as dist
import yaml

from optimizations.cpu_plan16 import CpuPlan
from runtime185 import Policy

root = Path(__file__).resolve().parent
cfg = yaml.safe_load((root.parent/'configs/stage_1_5b_qwen35_9b_tar_7hd_copy17.yaml').read_text())
tc = cfg['components']['text_encoder']
text = runpy.run_path(str(root/'models/text_encoding.py'))
tokenizer = text['build_tokenizer'](tc)
assert tokenizer.is_fast and tokenizer.backend_tokenizer.model.dropout is None
chat_format_prompts = text['chat_format_prompts']
rank = int(os.getenv('RANK', '0'))
if int(os.getenv('WORLD_SIZE', '1')) > 1:
    dist.init_process_group('gloo')
owner = threading.get_ident()
fast = Policy.__new__(Policy)
fast.policy = dict(cfg['fast_185'], buckets=cfg['dataset']['buckets'])
fast.diag = NS(row={})
# Load actual functions and branch without importing the CUDA/DeepSpeed stack.
source = (root/'scripts/train/train_giga_exp.py').read_text()
tree = ast.parse(source)
names = {'draw_prompts', 'tokenize_prompts', 'tokenize_captions', 'order_microbatches'}
functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names]
assert len(functions) == 4
exec(compile(ast.Module(functions, []), 'trainer', 'exec'))
loop = next(n for n in ast.walk(tree) if isinstance(n, ast.For) and
            ast.unparse(n.target) == '(micro_idx, (batch, cursor))')
def section(start, stop):
    a = next(i for i,n in enumerate(loop.body) if ast.unparse(n).startswith(start))
    b = next(i for i,n in enumerate(loop.body) if ast.unparse(n).startswith(stop))
    assert a < b
    return compile(ast.Module(loop.body[a:b], []), 'trainer', 'exec')

launch = section('next_requests =', "fast.diag.mark('fw_start')")
join = section('prepared_text = None', 'if next_input is not None')
real_encode = tokenize_prompts
real_draw = draw_prompts
calls = []
def draw_prompts(*args):
    assert threading.get_ident() == owner
    return real_draw(*args)

def tokenize_prompts(*args):
    assert (threading.get_ident() != owner) == expect_worker
    if delay:
        time.sleep(delay)
    return real_encode(*args)

def fetch_microbatch(slot):
    assert slot == 0 and threading.get_ident() == owner
    calls.append(slot)
    if dist.is_initialized():
        vote = torch.tensor([next_step, len(calls)])
        dist.all_reduce(vote, op=dist.ReduceOp.MIN)
        assert vote.tolist() == [next_step, len(calls)]
    return raw

def request(name, step):
    w,h = (map(int,name.split('x')) if 'x' in name else [int(name.split('_')[0])]*2)
    return (dict(captions=['一只猫 and a dog ' * 210, ' ', 'c', '雨夜'],
                 pixel_values=np.broadcast_to(np.float32(0), (4,3,1,h,w))),
            (3,step), 0.012, 0.005)

def compare(a,b):
    assert len(a) == len(b)
    for x,y in zip(a,b):
        assert (x.cursor,x.source_index,x.cost,x.tokens[1],x.batch['captions']) == (
            y.cursor,y.source_index,y.cost,y.tokens[1],y.batch['captions'])
        assert x.tokens[0].keys() == y.tokens[0].keys()
        for key,value in x.tokens[0].items():
            assert value.device.type == 'cpu' and torch.equal(value,y.tokens[0][key])

def fail(*args):
    raise ValueError('injection')

def exercise():
    global cpu_plan, raw, next_step, grad_accum, micro_idx, window, plan, text_stream
    global validation_due, checkpoint_due, max_steps, device, expect_worker, delay
    from unittest.mock import patch
    device = 'cpu'
    text_stream = NS(wait_stream=lambda stream: None)
    validation_due = checkpoint_due = False
    max_steps = 999
    delay = 0
    pool = CpuPlan()
    def run(on, forward=0):
        global cpu_plan, expect_worker
        cpu_plan = pool if on else None
        expect_worker = on and grad_accum == 2 and micro_idx == 1 and not (
            validation_due or checkpoint_due or next_step == max_steps)
        start = time.perf_counter()
        exec(launch, globals())
        if forward:
            time.sleep(forward)
        exec(join, globals())
        elapsed = time.perf_counter() - start
        assert pool.future is None
        if next_plan:
            assert next_requests[0] is raw and next_input[0] is next_plan[0].batch
            assert next_input[1] == next_plan[0].cursor
        return next_plan, elapsed

    try:
        with patch.object(torch.cuda,'current_stream',return_value=None):
            state = torch.get_rng_state()
            grad_accum, micro_idx = 2,1
            drops = 0
            for next_step,name in enumerate(fast.policy['buckets'],1):
                raw = request(name,next_step)
                plan = window = [1,2]
                a,_ = run(False)
                b,_ = run(True)
                compare(a,b)
                drops += sum(sum(x.tokens[1]) for x in a)
                assert fast.diag.row['cpu_plan']['target_step'] == next_step+1
                assert fast.diag.row['cpu_plan']['target_gas'] == len(b)
                grad_accum,micro_idx = len(b),len(b)-1
                if grad_accum == 1:
                    raw = request('1024_square',next_step+1)
                    compare(run(False)[0],run(True)[0])
                    grad_accum,micro_idx = 2,1
            assert drops and torch.equal(state,torch.get_rng_state())
            count = len(calls)
            for validation_due,checkpoint_due,max_steps,micro_idx in (
                    (True,False,999,1),(False,True,999,1),(False,False,next_step,1),(False,False,999,0)):
                assert run(True)[0] is None
            assert len(calls) == count
            micro_idx = 1
            for delay in (0,0.020):
                times = [[],[]]
                for j in range(9):
                    for on in (j%2,1-j%2):
                        result, elapsed = run(bool(on),0.05)
                        times[on].append(elapsed*1000)
                print(rank, 'delay/part',delay,'fetch through simulated forward + join p50 ms',
                      list(map(median,times)),fast.diag.row,flush=True)
            delay = 0
            for fetch,draw,encode in ((fail,real_draw,real_encode),(fetch_microbatch,fail,real_encode),
                                      (fetch_microbatch,real_draw,fail)):
                try:
                    pool.start(fast,fetch,draw,encode,order_microbatches,1,None)
                    pool.finish()
                except ValueError as error:
                    assert str(error) == 'injection'
                else:
                    raise AssertionError('failure swallowed')
            pool.start(fast,fetch_microbatch,real_draw,real_encode,order_microbatches,1,None)
            try:
                pool.start(fast,fail,fail,fail,fail,1,None)
            except RuntimeError:
                pass
            else:
                raise AssertionError('duplicate accepted')
            # Simulate a foreground failure before finish.
    finally:
        pool.close()
    assert not any(t.name.startswith('cpu-plan') for t in threading.enumerate())
    assert not torch.cuda.is_initialized()
    print('PASS',rank,'buckets',len(fast.policy['buckets']),'drops',drops,'fetches',len(calls))

if __name__ == '__main__':
    try:
        exercise()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

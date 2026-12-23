"""Run CPU regressions, --gpu for BF16/FA3 or torchrun with --distributed for rank failures."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest
import logging
from unittest.mock import patch
from torch._dynamo.exc import Unsupported

import torch

ROOT = Path(os.environ.get('GIGA_REPO_ROOT', Path(__file__).resolve().parents[1]))
sys.path[:0] = [str(ROOT/'thirdparty'), str(ROOT)]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


regional = load('regional_test_ops', os.environ.get('GIGA_REGIONAL_SOURCE', ROOT/'optimizations/regional_compile.py'))
model_module = load('models.regional_test_model', os.environ.get('GIGA_MODEL_SOURCE', ROOT/'models/giga_transformer.py'))


def make_model():
    return model_module.GigaExpTransformer(
        in_channels=4, out_channels=4, text_dim=32, dim=256, ffn_dim=768,
        heads=2, layers=2, rope_axes_dims=(16,48,48,16), adaln_type='basis',
        adaln_rank=8, text_trans=False, final_image_only=True,
        activation_checkpointing=True, activation_checkpointing_ratio=0.5)


def inputs(device, dtype, height, width, length):
    return (torch.randn(2,4,1,height,width,device=device,dtype=dtype),
            torch.tensor([120.,850.],device=device),
            torch.randn(2,length,32,device=device,dtype=dtype),
            torch.arange(length,device=device)[None,:] < torch.tensor([max(2,length//2),length],device=device)[:,None])


def compare(a, b, args, tolerance):
    a.zero_grad(set_to_none=True); b.zero_grad(set_to_none=True)
    y = a(*args); z = b(*args)
    y.float().square().mean().backward(); z.float().square().mean().backward()
    errors=[]
    for (name,p), (other,q) in zip(a.named_parameters(),b.named_parameters()):
        assert name == other
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            assert torch.isfinite(q.grad).all(), name
            error=((p.grad.float()-q.grad.float()).norm()/p.grad.float().norm().clamp_min(1e-8)).item()
            errors.append((error,name))
    out=((y.float()-z.float()).norm()/y.float().norm().clamp_min(1e-8)).item()
    assert out <= tolerance, ('output',out)
    assert max(errors)[0] <= tolerance, max(errors)
    return {'output_relative_l2':out,'worst_gradient':max(errors)}


class RegionalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch._dynamo.reset()
        torch.manual_seed(42)

    def test_dynamic_graph_helpers_are_ready_before_first_region(self):
        from contextlib import ExitStack
        from torch._dynamo import utils
        names = ('record_pregraph_bytecode_enter', 'record_pregraph_bytecode_exit', 'call_size')
        if not all(hasattr(utils, name) for name in names):
            self.skipTest('Dynamo version without the PyTorch 2.10 pregraph helpers')
        # Simulate cold lazy wrappers even when an earlier test compiled a graph.
        with ExitStack() as stack:
            cold = []
            for name in names:
                def helper(*args, original=getattr(utils, name)):
                    return original(*args)
                cold.append(helper)
                stack.enter_context(patch.object(utils, name, torch._disable_dynamo(helper)))
            regional.RegionalOps()
            for name, helper in zip(names, cold):
                self.assertIsNotNone(getattr(helper, '__dynamo_disable', None), name)

    def test_model_gradients_state_dict_and_sealed_guard_misses(self):
        eager=make_model(); candidate=copy.deepcopy(eager); compiled=[]
        def backend(gm, example_inputs):
            compiled.append(gm)
            return gm.forward
        ops=regional.attach_regional_ops(candidate, backend)
        assert list(eager.state_dict()) == list(candidate.state_dict())
        args=inputs('cpu',torch.float32,4,4,9)
        compare(eager,candidate,args,1e-5)
        self.assertGreater(len(compiled),0)
        ops.seal(); before=len(compiled)
        for h,w,length in [(4,3,13),(3,4,17),(4,4,9)]:
            compare(eager,candidate,inputs('cpu',torch.float32,h,w,length),1e-5)
        self.assertEqual(len(compiled),before)
        self.assertGreater(sum(v for k,v in ops.metrics().items() if '/regional_calls/' in k),0)

    def test_plan_only_uses_configured_shapes_and_real_batches(self):
        cfg={'model':{'patch_size':[1,1,1]},'training':{'batch_size_per_device':4},
             'components':{'text_encoder':{'max_length':1280}},
             'dataset':{'buckets':['256_square','256x192','192x256','512_square','512x384','384x512'],
                        'bucket_batch_sizes':{k:8 for k in ['256_square','256x192','192x256','512_square','512x384','384x512']}}}
        plan=regional.warmup_plan(cfg)
        self.assertEqual({b for b,_,_ in plan},{8})
        self.assertEqual({n for _,n,_ in plan},{192,256,768,1024})
        self.assertEqual({n for _,_,n in plan},{2,128,512,1280})
        self.assertEqual(len(plan),16)

    def test_moe_is_rejected(self):
        from types import SimpleNamespace
        model=SimpleNamespace(has_moe=True, mod_adaln=True)
        with self.assertRaises(ValueError):regional.attach_regional_ops(model)

    def test_production_plan_adds_one_middle_case_only(self):
        cfg = {'model': {'dim': 3840}, 'training': {'batch_size_per_device': 4},
               'dataset': {'buckets': ['256x192', '256_square', '512x384', '512_square']},
               'components': {'text_encoder': {'max_length': 640}}}
        plan = regional.warmup_plan(cfg)
        self.assertEqual(len(plan), 17)
        self.assertEqual(plan[-1], (4, 192, 400))

    def run_phase(self, rank, fail=None, remote=None):
        model = make_model()
        ops = regional.attach_regional_ops(model, backend='eager')
        events = []

        def warm(_, cfg, ops, name):
            events.append(name)
            if fail:
                fail(name)

        def reduce(status, op):
            self.assertEqual(op, torch.distributed.ReduceOp.MAX)
            events.append(int(status.item()))
            if remote and len(events) == remote[0]:
                status.fill_(remote[1])

        with patch.dict(os.environ, {'LOCAL_RANK': str(rank)}), \
             patch.object(torch.distributed, 'is_initialized', return_value=True), \
             patch.object(torch.distributed, 'all_reduce', side_effect=reduce), \
             patch.object(regional, '_warm_region', side_effect=warm):
            regional.warmup_regional_distributed(model, {}, ops, logging.getLogger('regional'))
        self.assertTrue(ops.sealed)
        return model, ops, events

    def test_node_leader_warms_before_followers(self):
        work = ['ffn', 0, 'residual', 0, 'norm_mod', 0]
        for rank, expected in [(0, work + [0]*3), (1, [0]*3 + work)]:
            model, ops, events = self.run_phase(rank)
            self.assertEqual(events, expected)
            self.assertFalse(ops.disabled)
            self.assertIs(model._regional_ops, ops)

    def test_single_rank_refusal_disables_region_everywhere(self):
        def refuse(name):
            if name == 'norm_mod':
                raise Unsupported('Attempt to trace generator')

        for rank, fail, remote, count in [(0, refuse, None, 8), (1, None, (3, 1), 7),
                                          (0, None, (9, 1), 9), (1, refuse, None, 9)]:
            model, ops, events = self.run_phase(rank, fail, remote)
            self.assertEqual(ops.disabled, {'norm_mod'})
            self.assertIs(model._regional_ops, ops)
            self.assertTrue(all(block._regional_ops is ops for block in model.blocks))
            self.assertEqual(len(events), count)

    def test_total_refusal_restores_native_model(self):
        def refuse(name):
            raise Unsupported('unavailable')

        model, ops, events = self.run_phase(0, refuse)
        self.assertEqual(ops.disabled, set(ops.functions))
        self.assertFalse(hasattr(model, '_regional_ops'))
        self.assertTrue(all(not hasattr(b, '_regional_ops') for b in model.blocks))
        self.assertEqual(events, ['ffn', 1, 'residual', 1, 'norm_mod', 1])

    def test_fatal_errors_propagate_even_if_wrapped(self):
        for error in (torch.OutOfMemoryError('OOM'), RuntimeError('CUDA error'),
                      RuntimeError('NCCL error'), FloatingPointError('nonfinite gradient')):
            for mode in ('raw', 'cause', 'context'):
                def fail(name):
                    if mode == 'raw':
                        raise error
                    try:
                        raise error
                    except Exception:
                        if mode == 'cause':
                            raise Unsupported('wrapper') from error
                        raise Unsupported('wrapper') from None

                with self.subTest(error=error, mode=mode):
                    with self.assertRaises(type(error) if mode == 'raw' else Unsupported):
                        self.run_phase(0, fail)
        with self.assertRaisesRegex(RuntimeError, 'another rank'):
            self.run_phase(1, remote=(1, 2))
        for message in ['CUDA error', 'NCCL error', 'NaN', 'Out of memory', 'numerical issue',
                        'Inf', 'OutOfMemoryError', 'FloatingPointError']:
            self.assertFalse(regional._recoverable(Unsupported(message)))

    def test_unsupported_after_warmup_is_fatal(self):
        model = make_model()
        ops = regional.attach_regional_ops(model, backend='eager')
        ops.seal()
        with patch.dict(ops.functions, {'ffn': unittest.mock.Mock(side_effect=Unsupported('late'))}):
            with self.assertRaisesRegex(Unsupported, 'late'):
                ops.ffn(torch.zeros(2, 3, 256), model.blocks[0].ff)
        self.assertFalse(ops.disabled)


def gpu_check():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.1)
    assert model_module._FA3, 'FA3 must be available for the GPU path'
    torch.manual_seed(42)
    eager=make_model().to('cuda',dtype=torch.bfloat16)
    candidate=copy.deepcopy(eager)
    before={k:v.clone() for k,v in candidate.state_dict().items()}
    ops=regional.attach_regional_ops(candidate)
    cfg={'model':{'patch_size':[1,1,1]},'training':{'batch_size_per_device':2},
         'components':{'text_encoder':{'max_length':32}},
         'dataset':{'buckets':['64_square','64x48'],'bucket_batch_sizes':{'64_square':2,'64x48':2}}}
    import logging
    logging.basicConfig(level=logging.INFO)
    rng=torch.cuda.get_rng_state().clone()
    regional.warmup_regional(candidate,cfg,ops,logging.getLogger('regional-test'))
    assert torch.equal(rng,torch.cuda.get_rng_state()), 'warmup modified RNG'
    assert all(torch.equal(before[k],v) for k,v in candidate.state_dict().items())
    assert all(p.grad is None for p in candidate.parameters()), 'warmup touched live gradients'
    results=[]
    for h,w,length in [(4,4,9),(4,3,13),(3,4,31)]:
        results.append(compare(eager,candidate,inputs('cuda',torch.bfloat16,h,w,length),0.04))
    print(json.dumps({'gpu_numerics':results,'metrics':ops.metrics(),
                      'peak_gib':torch.cuda.max_memory_allocated()/2**30},indent=2))


def distributed_check():
    """torchrun --nproc-per-node=8 tests/test_regional_compile.py --distributed"""
    from datetime import timedelta
    from torch._dynamo.utils import counters
    dist = torch.distributed
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device, timeout=timedelta(minutes=5))
    rank = dist.get_rank()
    assert dist.get_world_size() >= 2 and model_module._FA3
    follower = dist.get_world_size() - 1
    cfg = {'model': {}, 'training': {'batch_size_per_device': 2},
           'components': {'text_encoder': {'max_length': 32}},
           'dataset': {'buckets': ['64_square', '64x48']}}
    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger('regional-test')
    warm = regional._warm_region

    def generator(x):
        yield x

    def inject(model, config, ops, name):
        if rank == target and mode == 'fatal':
            raise Unsupported('wrapped') from torch.OutOfMemoryError('test OOM')
        if rank == target and name in refused:
            # Real Dynamo refusal of a deliberately substituted generator.
            torch.compile(generator, fullgraph=True)(torch.ones(1, device=device))
            raise AssertionError('generator was not refused')
        warm(model, config, ops, name)

    try:
        for mode, target, refused in [
                ('normal', -1, set()), ('leader', 0, {'norm_mod'}),
                ('follower', follower, {'ffn'}), ('total', 0, {'ffn', 'norm_mod', 'residual'}),
                ('fatal', follower, set())]:
            torch._dynamo.reset()
            torch.manual_seed(42)
            eager = make_model().to(device, dtype=torch.bfloat16)
            eager.activation_checkpointing = False
            candidate = copy.deepcopy(eager)
            ops = regional.attach_regional_ops(candidate)
            rng = torch.cuda.get_rng_state().clone()
            try:
                with patch.object(regional, '_warm_region', side_effect=inject):
                    regional.warmup_regional_distributed(candidate, cfg, ops, log)
            except (Unsupported, RuntimeError) as exc:
                if mode != 'fatal':
                    raise
                if rank == target:
                    assert isinstance(exc.__cause__, torch.OutOfMemoryError)
                else:
                    assert 'another rank' in str(exc)
                dist.barrier()
                print('FATAL_PROPAGATED', rank, flush=True)
                continue
            assert mode != 'fatal' and ops.disabled == refused and ops.sealed
            assert torch.equal(rng, torch.cuda.get_rng_state())
            assert all(p.grad is None for p in candidate.parameters())
            assert hasattr(candidate, '_regional_ops') == (mode != 'total')
            graphs = counters['stats']['unique_graphs']
            opt = torch.optim.AdamW(candidate.parameters(), lr=0.001)
            result = compare(eager, candidate, inputs(device, torch.bfloat16, 4, 4, 9), 0.04)
            assert counters['stats']['unique_graphs'] == graphs
            metrics = ops.metrics()
            hits = {k: ops.calls[k] - metrics[f'compile/regional_eager_calls/{k}']
                    for k in ops.functions}
            assert {k for k, v in hits.items() if v > 0} == set(ops.functions) - refused, hits
            opt.step()
            changed = any(not torch.equal(a, b) for a, b in zip(candidate.parameters(), eager.parameters()))
            assert changed and all(torch.isfinite(p).all() for p in candidate.parameters())
            dist.barrier()
            print('REGIONAL_PASS', json.dumps(dict(rank=rank, mode=mode, hits=hits,
                  result=result, changed=changed, graphs=graphs)), flush=True)
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    if '--gpu' in sys.argv:gpu_check()
    elif '--distributed' in sys.argv:distributed_check()
    else:unittest.main()

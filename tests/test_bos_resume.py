import ast,hashlib,json,logging,unittest
from pathlib import Path
from types import SimpleNamespace
import torch.distributed as dist

class Sampler:
    seed=42;world_size=1;batch_size=2;bucket_batch_sizes=None;weights=None
    randomize_order_on_start=True;max_repeat_per_epoch=None;bucket_indices={'256_square':list(range(8))}
    def __len__(self):return 4

class Tests(unittest.TestCase):
    def test_fingerprint_and_exact_resume(self):
        source=(Path(__file__).resolve().parents[1]/'scripts/train/train_giga_exp.py').read_text()
        tree=ast.parse(source);names={'sampler_signature','restore_data_cursor'}
        scope={'hashlib':hashlib,'json':json,'dist':dist,'_dist_rank':lambda:0,'checkpoint_distributed':lambda:False}
        exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),'trainer_cursor','exec'),scope)
        signature=scope['sampler_signature'];restore=scope['restore_data_cursor'];s=Sampler();baseline=signature(s)
        s.bos_index_fingerprint='manifest-A';a=signature(s);self.assertNotEqual(a,baseline)
        cursor={'version':2,'stream_kind':'ready_first_distributed','world_size':1,'rank_cursors':[
            {'version':2,'stream_kind':'ready_first','epoch':0,'batch_offset':2,'consumed_ranges':[],
             'future_epochs':[],'epoch_length':4,'sampler_signature':a}]}
        e=SimpleNamespace(giga_data_cursor=cursor,giga_ready_pipeline_enabled=True)
        self.assertEqual(restore(e,s,1,2,logging.getLogger('test')),(0,2))
        s.bos_index_fingerprint='manifest-B'
        with self.assertRaises(ValueError):restore(e,s,1,2,logging.getLogger('test'))
        del s.bos_index_fingerprint
        self.assertEqual(signature(s),baseline)
        self.assertEqual(restore(e,s,1,2,logging.getLogger('test')),(0,2))

if __name__=='__main__':unittest.main()

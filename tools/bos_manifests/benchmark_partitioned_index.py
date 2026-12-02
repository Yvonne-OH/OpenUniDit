"""Bounded benchmark using 16 existing normalized parquet shards; no image GETs."""
import argparse,json,time,copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import yaml
from data.datasets.bos_dataset import load_sources,_BosRows
from data.datasets.stream_index import write_stream_index
from data.datasets.partitioned_index import prepare_bos,compose,load_part

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--shards-per-source',type=int,default=4);a=p.parse_args()
    root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
    c=yaml.safe_load(Path('configs/stage_1_5b_qwen35_9b_tar.yaml').read_text())['dataset']['bos_dataset']
    sources=load_sources(c)
    sources=[(n,d,dict(m,shards=m['shards'][:a.shards_per_source])) for n,d,m in sources[:4]]
    def owner(path,workers):
        return SimpleNamespace(bos_sources=sources,bos_config=dict(c,index_workers=workers),
            read_stats={},index_cache_dir=path,_cache_paths=lambda f:(path/f,None))
    report={};o=owner(root/'legacy',1)
    t=time.monotonic();old,_=write_stream_index(o,'index',_BosRows(o),[])
    report['legacy_seconds']=time.monotonic()-t;report['samples']=len(old)
    for workers in (1,2):
        o=owner(root/f'w{workers}',workers)
        t=time.monotonic();parts,n=prepare_bos(o);build=time.monotonic()-t
        t=time.monotonic();got=compose(o.index_cache_dir/'combined','combined',parts,n,0,o.read_stats);merge=time.monotonic()-t
        for col in ('sid','w','h','src','stem','is_edit','blob_off','blob_size'):
            np.testing.assert_array_equal(getattr(old,col),getattr(got,col))
        # Compare every long/short caption, metadata, URI and sample identity.
        for i in range(n):
            assert old.row_dict(i)==got.row_dict(i),i
        o.read_stats={};t=time.monotonic();prepare_bos(o);resume=time.monotonic()-t
        t=time.monotonic();load_part(o.index_cache_dir/'combined');warm=time.monotonic()-t
        report[f'workers_{workers}']=dict(build_s=build,compose_s=merge,resume_parts_s=resume,warm_load_s=warm,all_rows_equal=True)
        (root/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()

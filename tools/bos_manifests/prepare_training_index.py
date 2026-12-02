"""Prepare BOS columnar partitions on CPU, using the training cache namespace."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import yaml
from data.datasets.bos_dataset import load_sources
from data.datasets.partitioned_index import prepare_bos

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--workers',type=int,default=2,choices=range(1,9))
    a=p.parse_args()
    dataset=yaml.safe_load(Path(a.config).read_text())['dataset']
    config=dict(dataset['bos_dataset'],index_workers=a.workers)
    root=Path(dataset['index_cache_dir'])
    owner=SimpleNamespace(bos_sources=load_sources(config),bos_config=config,
                          index_cache_dir=root,read_stats={})
    parts,n=prepare_bos(owner)
    print(f'BOS_INDEX_PREPARED parts={len(parts)} caption_samples={n:,} cache={root}/bos_parts_v1',flush=True)
if __name__=='__main__':main()

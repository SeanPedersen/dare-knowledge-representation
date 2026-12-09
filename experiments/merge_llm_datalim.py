"""Merge disjoint incremental result files only after checking comparable data."""
from __future__ import annotations
import argparse, json
from pathlib import Path


def merge(paths):
    blobs=[json.loads(path.read_text()) for path in paths]
    first=blobs[0]; runs={}; sources=[]
    for path,blob in zip(paths,blobs):
        for field in ('train_sha256','val_sha256'):
            if blob[field] != first[field]: raise ValueError(f'{path}: {field} mismatch')
        cfg=blob['config']; ref=first['config']
        for key in ('train_tokens','seq_len','batch_size','steps','seed','dim','layers','heads','hidden'):
            if cfg[key] != ref[key]: raise ValueError(f'{path}: {key} mismatch')
        if bool(cfg.get('exclude_audited_overlap')) != bool(ref.get('exclude_audited_overlap')):
            raise ValueError(f'{path}: overlap exclusion mismatch')
        overlap=runs.keys() & blob['runs'].keys()
        if overlap: raise ValueError(f'duplicate method names: {sorted(overlap)}')
        runs.update(blob['runs']); sources.append({'path':str(path),'config':cfg,'revision':blob.get('revision'),'source_sha256':blob.get('source_sha256')})
    return {'train_sha256':first['train_sha256'],'val_sha256':first['val_sha256'],
            'sources':sources,'runs':runs}


def main():
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path,nargs='+');p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();result=merge(args.inputs);args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()

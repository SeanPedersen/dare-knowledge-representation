"""Check exact shared token spans across the separately loaded train/validation splits.

Uses a vectorized 64-bit rolling hash to shortlist matches, then verifies each
matched token window exactly. Long common spans indicate duplicate content,
not that validation rows were sampled by the training loader.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch


def hashes(tokens, width):
    n=len(tokens)-width+1
    if n < 1: raise ValueError('split shorter than window')
    h=np.zeros(n,dtype=np.uint64)
    t=np.asarray(tokens,dtype=np.uint64)
    with np.errstate(over='ignore'):
        for i in range(width):
            h *= np.uint64(0x100000001b3)
            h += t[i:i+n]+np.uint64(1)
    return h


def audit(train, val, width):
    a=hashes(train,width); b=hashes(val,width)
    matches=np.flatnonzero(np.isin(b,a))
    confirmed=[]; training_matches=set()
    if matches.size:
        order=np.argsort(a); sorted_hashes=a[order]
        for vi in matches:
            l=np.searchsorted(sorted_hashes,b[vi],side='left'); r=np.searchsorted(sorted_hashes,b[vi],side='right')
            exact=[int(ti) for ti in order[l:r] if np.array_equal(train[ti:ti+width],val[vi:vi+width])]
            if exact:
                confirmed.append(int(vi)); training_matches.update(exact)
    def merge(starts):
        spans=[]
        for start in sorted(starts):
            end=start+width
            if spans and start <= spans[-1][1]: spans[-1][1]=max(spans[-1][1],end)
            else: spans.append([start,end])
        return spans
    spans=merge(confirmed); train_spans=merge(training_matches)
    return {'window_tokens':width, 'train_sha256':hashlib.sha256(train.tobytes()).hexdigest(),
            'val_sha256':hashlib.sha256(val.tobytes()).hexdigest(), 'training_windows':len(a),'validation_windows':len(b),
            'matching_validation_windows':len(confirmed),'matching_validation_spans_half_open':spans,
            'matching_validation_token_count':sum(end-start for start,end in spans),
            'matching_training_spans_half_open':train_spans,
            'matching_training_token_count':sum(end-start for start,end in train_spans)}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--cache',type=Path,default=Path('/content/data/wt103/wt103_gpt2_2m_fullval.pt'))
    p.add_argument('--output',type=Path,default=Path('/content/results/exp_llm_datalim_split_audit.json')); p.add_argument('--width',type=int,default=64)
    args=p.parse_args(); blob=torch.load(args.cache,map_location='cpu',weights_only=True)
    result=audit(blob['train'].numpy(),blob['val'].numpy(),args.width)
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(result,indent=2)); print(json.dumps(result),flush=True)
if __name__=='__main__': main()

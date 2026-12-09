"""Re-evaluate final checkpoints after excluding audited overlapping blocks."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import torch
from exp_llm_wikitext import load_wikitext_tokens, pack_blocks, LLMSpec
from exp_llm_datalim import make_model, evaluate


def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoints',type=Path,default=Path('/content/checkpoints/datalim'))
    p.add_argument('--cache-dir',type=Path,default=Path('/content/data/wt103'))
    p.add_argument('--audit',type=Path,default=Path('/content/results/exp_llm_datalim_split_audit.json'))
    p.add_argument('--results',type=Path,default=Path('/content/results/exp_llm_datalim_results.json'))
    p.add_argument('--methods',default='vanilla,dropout,full,factorization,diversity,relational')
    p.add_argument('--train-tokens',type=int,default=2_000_000); p.add_argument('--seq-len',type=int,default=256); p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--output',type=Path,default=Path('/content/results/exp_llm_datalim_clean_val.json'))
    args=p.parse_args(); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train,val,vocab=load_wikitext_tokens(args.cache_dir,args.train_tokens,full_validation=True)
    blocks=pack_blocks(val,args.seq_len); audit=json.loads(args.audit.read_text()); measurements=json.loads(args.results.read_text())
    hashes = {'train_sha256':hashlib.sha256(train.numpy().tobytes()).hexdigest(),
              'val_sha256':hashlib.sha256(val.numpy().tobytes()).hexdigest()}
    for key,value in hashes.items():
        if measurements.get(key) != value or audit.get(key) != value:
            raise ValueError(f'{key} mismatch in token cache, audit, or results')
    excluded=sorted({i for start,end in audit['matching_validation_spans_half_open'] for i in range(start//args.seq_len,(end-1)//args.seq_len+1) if i<len(blocks)})
    if not excluded or len(excluded) == len(blocks): raise ValueError('Audit must exclude a nonempty proper subset of validation blocks')
    keep=torch.ones(len(blocks),dtype=torch.bool); keep[excluded]=False
    result={'excluded_blocks':excluded,'total_blocks':len(blocks),'clean_blocks':int(keep.sum()),'methods':{}}
    for name in args.methods.split(','):
        checkpoint=torch.load(args.checkpoints/f'{name}.pt',map_location='cpu',weights_only=True)
        opts=checkpoint['args']; spec=LLMSpec(**checkpoint['spec']); model=make_model(spec,vocab,opts['seq_len'],opts['dim'],opts['layers'],opts['heads'],opts['hidden'])
        model.load_state_dict(checkpoint['model']); del checkpoint; model.to(device)
        full=measurements['runs'][name]['curve'][-1]['val_ce']
        clean=evaluate(model,blocks[keep],args.batch_size,device); overlap=evaluate(model,blocks[excluded],args.batch_size,device)
        result['methods'][name]={'recorded_full_val_ce':full,'no_audited_overlap_val_ce':clean,'excluded_blocks_val_ce':overlap,
                                 'clean_minus_full_ce':clean-full}
        args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(result,indent=2,allow_nan=False))
        print(name,result['methods'][name],flush=True); del model
        if device.type=='cuda': torch.cuda.empty_cache()

if __name__=='__main__': main()

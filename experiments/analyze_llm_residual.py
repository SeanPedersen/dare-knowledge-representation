"""Post-training residual geometry on fixed validation token positions.

Run sequentially on the experiment VM after training; checkpoints stay remote.
All methods use the same passages, last context-token position, and contiguous
12 x 64 channel partition. Estimates depend on this arbitrary partition.
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import torch
from exp_llm_wikitext import load_wikitext_tokens, pack_blocks
from exp_llm_datalim import LLMSpec, make_model
from kr.llm import attention_diversity_loss
from kr.metrics import representation_diagnostics


def diagnostics(x: torch.Tensor, groups: int = 12) -> dict:
    x = x.float().cpu(); n, d = x.shape
    if d % groups: raise ValueError('residual dimension must divide into 12 slots')
    z = x.reshape(n, groups, d//groups)
    center = z - z.mean(0, keepdim=True)
    flat = center.reshape(n,d)
    sv = torch.linalg.svdvals(flat)
    sv_norm = sv / sv.sum().clamp_min(1e-12)
    erank = torch.exp(-(sv_norm * sv_norm.clamp_min(1e-12).log()).sum()).item()
    cov = torch.einsum('nkd,nje->kjde', center, center) / max(1,n-1)
    mask = ~torch.eye(groups, dtype=torch.bool)
    return {**representation_diagnostics(z), 'n':n, 'svd_effective_rank':erank,
            'singular_value_indices': torch.linspace(0, len(sv)-1, min(32,len(sv))).long().tolist(),
            'singular_values_sampled': sv[torch.linspace(0, len(sv)-1, min(32,len(sv))).long()].tolist(), 'cross_slot_cov_rms':cov[mask].square().mean().sqrt().item(),
            'slot_variance':center.square().mean(dim=(0,2)).tolist(),
            'slot_norm':z.norm(dim=-1).mean(dim=0).tolist()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoints',type=Path,default=Path('/content/checkpoints/datalim'))
    p.add_argument('--cache-dir',type=Path,default=Path('/content/data/wt103'))
    p.add_argument('--methods',default='vanilla,dropout,full,factorization,diversity,relational')
    p.add_argument('--output',type=Path,default=Path('/content/results/exp_llm_datalim_residual.json'))
    p.add_argument('--passages',type=int,default=512); p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--train-tokens',type=int,default=2_000_000); p.add_argument('--seq-len',type=int,default=256)
    args=p.parse_args(); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _, val, vocab=load_wikitext_tokens(args.cache_dir, max_train_tokens=args.train_tokens, full_validation=True)
    blocks=pack_blocks(val,args.seq_len)[:args.passages]
    result={'position':'last input token of each fixed validation block', 'validation_blocks':len(blocks), 'methods':{}}
    for name in args.methods.split(','):
        checkpoint=torch.load(args.checkpoints/f'{name}.pt',map_location='cpu',weights_only=True)
        opts=checkpoint['args']; spec=LLMSpec(**checkpoint['spec'])
        model=make_model(spec,vocab,opts['seq_len'],opts['dim'],opts['layers'],opts['heads'],opts['hidden'])
        model.load_state_dict(checkpoint['model']); del checkpoint
        model.to(device).eval()
        activations=[[] for _ in model.blocks]
        hooks=[]
        tap_slots={i:[] for i in model.drega_layers}
        overlap={i:[] for i in model.drega_layers}
        for i, block in enumerate(model.blocks):
            def capture(module, inputs, output, index=i):
                activations[index].append(output[:, -1, :].float().cpu())
            hooks.append(block.register_forward_hook(capture))
        with torch.no_grad():
            for batch in blocks.split(args.batch_size):
                with torch.amp.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                    _, slots, attns, _ = model(batch[:,:-1].to(device))
                for i in model.drega_layers:
                    tap_slots[i].append(slots[i].float().cpu())
                    overlap[i].append((attention_diversity_loss(attns[i]).item(),len(batch)))
        for hook in hooks: hook.remove()
        residual={str(i):diagnostics(torch.cat(values)) for i,values in enumerate(activations)}
        taps={}
        for i,values in tap_slots.items():
            z=torch.cat(values); diag=diagnostics(z.reshape(z.shape[0],-1),groups=z.shape[1])
            diag['attention_overlap']=sum(x*n for x,n in overlap[i])/sum(n for _,n in overlap[i])
            taps[str(i)]=diag
        result['methods'][name]={'residual':residual,'auxiliary_slots':taps}
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,separators=(',',':'),allow_nan=False))
        print(name, 'residual diagnostics saved', flush=True)
        del model
        if device.type=='cuda': torch.cuda.empty_cache()

if __name__=='__main__': main()

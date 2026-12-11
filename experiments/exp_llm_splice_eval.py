"""Evaluate cached final checkpoints on fixed distant-splice and shuffle probes.

Distant block offsets are only a heuristic for unrelated source articles; no
same-topic labels or article-boundary guarantees are supplied by this probe.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from sklearn.metrics import average_precision_score
from exp_llm_wikitext import load_wikitext_tokens, pack_blocks, LLMSpec, build_real_text_ood_splits, score_passages
from exp_llm_datalim import make_model
from kr.direct import DirectDREGALLM
from kr.metrics import auroc, knn_ood_scores


@torch.no_grad()
def collect(model, blocks, refs, batch_size, device):
    per_layer={i:[] for i in model.direct_layers} if isinstance(model,DirectDREGALLM) and model.direct_use_ebm else {}
    hooks=[]
    for layer in per_layer:
        def capture(module, inputs, output, index=layer):
            z=output[:,-1,:].reshape(output.shape[0],model.num_slots,model.slot_dim).float()
            per_layer[index].append(model.direct_energies[str(index)](z).detach())
        hooks.append(model.blocks[layer].register_forward_hook(capture))
    try:
        values=score_passages(model,blocks,refs,batch_size,device)
    finally:
        for hook in hooks:hook.remove()
    if per_layer:
        for layer,parts in per_layer.items(): values[f'drega_E{layer}']=torch.cat(parts)
        terms=[]
        for layer in per_layer:
            x=values[f'drega_E{layer}']
            terms.append((x-refs[layer][0])/refs[layer][1] if refs is not None else x)
        values['drega_energy']=torch.stack(terms).mean(0)
    return values


def summarize(normal,abnormal):
    a=normal.detach().cpu().float(); b=abnormal.detach().cpu().float()
    labels=[0]*len(a)+[1]*len(b); values=torch.cat([a,b]).tolist()
    return {'n':len(a),'auroc':auroc(a,b),'auprc':float(average_precision_score(labels,values)),
            'paired_accuracy':float(((b>a).float()+.5*(b==a).float()).mean().item()),
            'normal_mean':a.mean().item(),'normal_std':a.std(unbiased=False).item(),
            'abnormal_mean':b.mean().item(),'abnormal_std':b.std(unbiased=False).item(),
            'quantiles':[.05,.25,.5,.75,.95],
            'normal_quantiles':torch.quantile(a,torch.tensor([.05,.25,.5,.75,.95])).tolist(),
            'abnormal_quantiles':torch.quantile(b,torch.tensor([.05,.25,.5,.75,.95])).tolist()}


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoints',type=Path,default=Path('/content/checkpoints/datalim'))
    p.add_argument('--cache-dir',type=Path,default=Path('/content/data/wt103'));p.add_argument('--methods',default='dropout')
    p.add_argument('--output',type=Path,default=Path('/content/results/exp_llm_splice_eval.json'));p.add_argument('--passages',type=int,default=512)
    args=p.parse_args();device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train,val,vocab=load_wikitext_tokens(args.cache_dir,2_000_000,full_validation=True)
    ref=pack_blocks(train,256)[:args.passages]; blocks=pack_blocks(val,256)[:args.passages]
    normal,splice,shuffle,_=build_real_text_ood_splits(blocks)
    result={'protocol':'fixed validation blocks; distant-block half splice and four-chunk shuffle; distant does not prove unrelated articles',
            'passages':len(blocks),'methods':{}}
    for name in args.methods.split(','):
        ckpt=torch.load(args.checkpoints/f'{name}.pt',map_location='cpu',weights_only=True);opts=ckpt['args'];spec=LLMSpec(**ckpt['spec'])
        model=make_model(spec,vocab,opts['seq_len'],opts['dim'],opts['layers'],opts['heads'],opts['hidden'])
        model.load_state_dict(ckpt['model']);del ckpt;model.to(device).eval()
        base=collect(model,ref,None,16,device)
        layers=model.direct_layers if isinstance(model,DirectDREGALLM) and model.direct_use_ebm else model.drega_layers if model.use_ebm else ()
        refs={i:(base[f'drega_E{i}'].mean(),base[f'drega_E{i}'].std().clamp_min(1e-6)) for i in layers}
        a=collect(model,normal,refs or None,16,device);b=collect(model,splice,refs or None,16,device);c=collect(model,shuffle,refs or None,16,device)
        refpool=base['pooled']; ar=knn_ood_scores(refpool,a['pooled'],k=10)
        a['knn']=ar;b['knn']=knn_ood_scores(refpool,b['pooled'],k=10);c['knn']=knn_ood_scores(refpool,c['pooled'],k=10)
        keys=['nll','msp','knn']+(['drega_energy'] if 'drega_energy' in a else [])
        result['methods'][name]={kind:{key:summarize(a[key],value[key]) for key in keys} for kind,value in [('distant_splice',b),('chunk_shuffle',c)]}
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2,allow_nan=False))
        print(name,'scored',flush=True);del model
        if device.type=='cuda':torch.cuda.empty_cache()

if __name__=='__main__':main()

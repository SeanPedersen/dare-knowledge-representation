"""Controlled BioS weight-edit pilot: vanilla vs residual-preserving DREGA.

No dropout. Both models see identical corpus samples and start from identical
shared backbone weights. The test edits only facts both models answer correctly
in two question forms. This is a synthetic, one-seed exploratory experiment.
"""
from __future__ import annotations
import argparse, gzip, hashlib, json, os, sys, time
from dataclasses import asdict
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from kr.lm import SequenceDREGAGPT, build_factual_lm_corpus
from kr.bios_editing import ATTRIBUTES, profiles_from_corpus, question_prefix, alternate_training_ids, batch_prefixes, answer_logits, edit_weight
from kr.losses import scale_free_factorization_loss, projection_orthogonality_loss, drega_ebm_loss
from kr.metrics import representation_diagnostics


def atomic_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    payload=json.dumps(data,separators=(',',':'),allow_nan=False).encode()
    tmp.write_bytes(payload);os.replace(tmp,path)
    compressed=path.with_suffix(path.suffix+'.gz');tmp_compressed=compressed.with_suffix('.tmp')
    tmp_compressed.write_bytes(gzip.compress(payload));os.replace(tmp_compressed,compressed)


def init_model(corpus,dim,layers,heads,drega):
    layers_used=tuple(range(max(0,layers-2),layers)) if drega else ()
    return SequenceDREGAGPT(vocab_size=len(corpus.vocab),max_seq_len=corpus.seq_len,d_model=dim,n_layer=layers,n_head=heads,num_slots=8,drega_layers=layers_used,use_ebm=drega,ebm_normalize=True)


def train(model,train_ids,corpus,args,device):
    optimizer=torch.optim.AdamW(model.parameters(),lr=6e-4,betas=(.9,.95),weight_decay=.1)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.steps,eta_min=3e-5)
    gen=torch.Generator(device=device).manual_seed(args.seed+7819)
    if device.type=='cuda': torch.cuda.synchronize()
    started=time.perf_counter(); model.train(); diagnostics={}
    for step in range(1,args.steps+1):
        rows=torch.randint(0,len(train_ids),(args.batch_size,),generator=gen,device=device)
        batch=train_ids[rows];inp=batch[:,:-1];tgt=batch[:,1:]
        with torch.amp.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            logits,slots,_=model(inp,inp!=corpus.pad_id)
            ce=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),tgt.reshape(-1),ignore_index=corpus.pad_id)
        loss=ce.float()
        if model.drega_layers:
            fac=loss.new_zeros(());ortho=loss.new_zeros(());rel=loss.new_zeros(())
            for i in model.drega_layers:
                z=slots[i].float();tap=model.drega_taps[str(i)]
                fac=fac+scale_free_factorization_loss(z)
                ortho=ortho+projection_orthogonality_loss(tap.proj_w.float())
                rel=rel+drega_ebm_loss(tap.ebm,z,margin=1.)[0]
            ramp=min(1.,step/200);n=len(model.drega_layers)
            loss=loss+ramp*(.2*fac+.05*ortho+.15*rel)/n
        if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
        if model.drega_layers and step in (1,args.steps):
            target=model.blocks[-1].mlp[2].weight
            gm=torch.autograd.grad(ce,target,retain_graph=True)[0]
            ga=torch.autograd.grad(loss-ce.float(),target,retain_graph=True)[0]
            diagnostics[str(step)]={'aux_to_lm_grad_norm':float(ga.norm()/gm.norm().clamp_min(1e-12)),
                                    'gradient_cosine':float(F.cosine_similarity(ga.flatten(),gm.flatten(),dim=0))}
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();scheduler.step()
        if step%400==0 or step==args.steps:print('train', 'drega' if model.drega_layers else 'vanilla',step,'lm_loss',round(ce.item(),4),flush=True)
    if device.type=='cuda':torch.cuda.synchronize()
    return time.perf_counter()-started,diagnostics


@torch.no_grad()
def predict(model,entries,profiles,corpus,device,batch_size=128):
    model.eval();out=[]
    for start in range(0,len(entries),batch_size):
        chunk=entries[start:start+batch_size]
        prefixes=[question_prefix(profiles[i],a,corpus.vocab,v) for i,a,v in chunk]
        logits=answer_logits(model,prefixes,corpus.pad_id,device)
        out.extend(logits.argmax(-1).cpu().tolist())
    return out


def mean(values):return sum(values)/len(values) if values else None


@torch.no_grad()
def evaluate_controls(model,controls,profiles,corpus,device):
    prefixes=[question_prefix(profiles[i],a,corpus.vocab,v) for i,a,v in controls]
    logits=answer_logits(model,prefixes,corpus.pad_id,device)
    labels=torch.tensor([profiles[i].values[a] for i,a,v in controls],device=device)
    probs=logits.softmax(-1)
    return {'correct':logits.argmax(-1).eq(labels).cpu(), 'log_probs':probs.clamp_min(1e-12).log().cpu()}


@torch.no_grad()
def geometry(model,entries,profiles,corpus,device,batch_size=128):
    """Fixed held-out prompts, the same residual-channel partitions in both models."""
    model.eval();residual=[[] for _ in model.blocks];side={i:[] for i in model.drega_layers}
    for start in range(0,len(entries),batch_size):
        chunk=entries[start:start+batch_size]
        prompts=[question_prefix(profiles[i],a,corpus.vocab,v) for i,a,v in chunk]
        ids,last=batch_prefixes(prompts,corpus.pad_id,device)
        _,slots,hidden=model(ids,ids!=corpus.pad_id)
        rows=torch.arange(len(chunk),device=device)
        for layer,x in enumerate(hidden):residual[layer].append(x[rows,last].float())
        for layer,z in slots.items():side[layer].append(z.float())
    def summarize(z):
        z=z.float();centered=z-z.mean(0,keepdim=True);dim=z.shape[-1]
        cov=torch.einsum('nkd,nje->kjde',centered,centered)/max(1,len(z)-1)
        mask=~torch.eye(z.shape[1],dtype=torch.bool,device=z.device)
        singular=torch.linalg.svdvals(centered.reshape(len(z),-1))
        indices=torch.linspace(0,len(singular)-1,min(16,len(singular)),device=z.device).long()
        return {**representation_diagnostics(z),'cross_slot_cov_rms':float(cov[mask].square().mean().sqrt()),
                'slot_variance':centered.square().mean((0,2)).tolist(),
                'slot_norm':z.norm(dim=-1).mean(0).tolist(),
                'singular_value_indices':indices.tolist(),'singular_values':singular[indices].tolist()}
    residual_stats={str(i):summarize(torch.cat(xs).reshape(-1,model.num_slots,model.slot_dim)) for i,xs in enumerate(residual)}
    return {'prompts':len(entries),'residual':residual_stats,
            'auxiliary_slots':{str(i):summarize(torch.cat(xs)) for i,xs in side.items()}}


def control_groups(profile_idx,attr,new_value,profiles,test_indices):
    p=profiles[profile_idx];other=[i for i in test_indices if i!=profile_idx]
    shared_old=[(i,attr,0) for i in other if profiles[i].values[attr]==p.values[attr]][:8]
    shared_new=[(i,attr,0) for i in other if profiles[i].values[attr]==new_value][:8]
    same=[(profile_idx,a,0) for a in range(len(ATTRIBUTES)) if a!=attr]
    unrelated=[(i,(attr+1)%len(ATTRIBUTES),0) for i in other if profiles[i].values[attr] not in (p.values[attr],new_value)][:16]
    return {'same_entity_other_attributes':same,'other_entities_old_value':shared_old,'other_entities_new_value':shared_new,'unrelated_facts':unrelated}


def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=1600);p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--corpus-seed',type=int,default=42);p.add_argument('--people',type=int,default=320)
    p.add_argument('--dim',type=int,default=512);p.add_argument('--layers',type=int,default=4);p.add_argument('--heads',type=int,default=8)
    p.add_argument('--edit-layer',type=int,default=2);p.add_argument('--max-edits',type=int,default=12);p.add_argument('--edit-steps',type=int,default=25)
    p.add_argument('--edit-step-size',type=float,default=.2);p.add_argument('--budgets',default='0.1,0.3,1.0');p.add_argument('--rank-one',action='store_true')
    p.add_argument('--training-only-smoke',action='store_true',help='Stop after validating both training paths; no edit claims')
    p.add_argument('--output',type=Path,default=Path('/content/results/exp_bios_editing_results.json'));p.add_argument('--checkpoint-dir',type=Path,default=Path('/content/checkpoints/bios_editing'))
    args=p.parse_args();device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');torch.backends.cudnn.benchmark=True
    if args.people<8 or args.dim%8 or args.dim%args.heads or args.edit_layer>=args.layers:raise ValueError('Invalid architecture or population')
    corpus=build_factual_lm_corpus(num_known_people=args.people,num_unknown_people=min(60,400-args.people),seed=args.corpus_seed)
    profiles=profiles_from_corpus(corpus)
    perm=torch.randperm(args.people,generator=torch.Generator().manual_seed(2026)).tolist()
    alt_train=perm[:len(perm)//2];test_indices=perm[len(perm)//2:]
    data=torch.cat([corpus.train_ids,alternate_training_ids(corpus,profiles,alt_train)],dim=0).to(device)
    torch.manual_seed(args.seed);reference=init_model(corpus,args.dim,args.layers,args.heads,False)
    backbone={k:v.clone() for k,v in reference.state_dict().items()};del reference
    args.checkpoint_dir.mkdir(parents=True,exist_ok=True)
    result={'config':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'device':str(device),'dropout':0.,
            'protocol':'alternate question forms trained on half the entities and held out for test entities; independently reset one MLP matrix per edit',
            'alternate_train_entities':len(alt_train),'test_entities':len(test_indices),'models':{},'edits':[],
            'source_sha256':{str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in (Path(__file__).resolve(),ROOT/'src/kr/bios_editing.py',ROOT/'src/kr/lm.py',ROOT/'src/kr/losses.py')}}
    models={}
    for name in ('vanilla','drega'):
        torch.manual_seed(args.seed);model=init_model(corpus,args.dim,args.layers,args.heads,name=='drega')
        missing,unexpected=model.load_state_dict(backbone,strict=False)
        if unexpected or any(not k.startswith('drega_taps.') for k in missing):raise RuntimeError('Backbone initialization mismatch')
        model.to(device);elapsed,diagnostics=train(model,data,corpus,args,device);model.eval()
        torch.save({'model':model.state_dict(),'config':result['config'],'method':name},args.checkpoint_dir/(name+'.pt'))
        models[name]=model;result['models'][name]={'train_seconds':elapsed,'parameters':sum(x.numel() for x in model.parameters()),'gradient_diagnostics':diagnostics}
        atomic_json(args.output,result)
    if args.training_only_smoke:
        if not result['models']['drega']['gradient_diagnostics'].get(str(args.steps),{}).get('aux_to_lm_grad_norm',0)>0:
            raise RuntimeError('No DREGA gradient reached the last backbone block')
        result['smoke_complete']=True;atomic_json(args.output,result);print('TRAINING_SMOKE_COMPLETE',flush=True);return
    entries=[(i,a,v) for i in test_indices for a in range(len(ATTRIBUTES)) for v in (0,1)]
    labels=[profiles[i].values[a] for i,a,v in entries];predictions={name:predict(model,entries,profiles,corpus,device) for name,model in models.items()}
    for name,model in models.items():
        result['models'][name]['geometry']=geometry(model,entries[:min(512,len(entries))],profiles,corpus,device)
    for name,pred in predictions.items():
        result['models'][name]['canonical_accuracy']=sum(pred[j]==labels[j] for j in range(0,len(entries),2))/(len(entries)//2)
        result['models'][name]['heldout_form_accuracy']=sum(pred[j]==labels[j] for j in range(1,len(entries),2))/(len(entries)//2)
        result['models'][name]['known_both_forms']=sum(pred[j]==labels[j] and pred[j+1]==labels[j+1] for j in range(0,len(entries),2))
    eligible=[]
    for j in range(0,len(entries),2):
        i,a,_=entries[j]
        if all(predictions[n][j]==labels[j] and predictions[n][j+1]==labels[j+1] for n in models):
            candidates=[profiles[k] for k in test_indices if k!=i and k%8==i%8 and profiles[k].values[a]!=profiles[i].values[a]]
            if candidates:eligible.append((i,a,candidates[0].values[a]))
    result['eligible_common_facts']=len(eligible);result['candidate_facts']=len(test_indices)*len(ATTRIBUTES)
    if not eligible:raise RuntimeError('No facts known in both question forms by both models')
    order=torch.randperm(len(eligible),generator=torch.Generator().manual_seed(args.seed+9191)).tolist()
    chosen=[eligible[i] for i in order[:args.max_edits]];result['selected_facts']=len(chosen);atomic_json(args.output,result)
    parameter=f'blocks.{args.edit_layer}.mlp.2.weight'
    for fact_index,(i,a,new_value) in enumerate(chosen):
        profile=profiles[i];prefix=question_prefix(profile,a,corpus.vocab,0);alternate=question_prefix(profile,a,corpus.vocab,1)
        groups=control_groups(i,a,new_value,profiles,test_indices)
        for name,model in models.items():
            parameter_ref=dict(model.named_parameters())[parameter];original=parameter_ref.detach().clone()
            before={k:evaluate_controls(model,v,profiles,corpus,device) for k,v in groups.items() if v}
            for budget in [float(x) for x in args.budgets.split(',')]:
                with torch.no_grad():parameter_ref.copy_(original)
                if not torch.equal(parameter_ref,original):raise RuntimeError('Edit reset failed')
                if device.type=='cuda':torch.cuda.synchronize()
                edit_started=time.perf_counter()
                edit=edit_weight(model,parameter,prefix,new_value,corpus.pad_id,device,budget,args.edit_step_size,args.edit_steps,args.rank_one)
                if device.type=='cuda':torch.cuda.synchronize()
                edit['edit_seconds']=time.perf_counter()-edit_started
                if edit['weight_delta_norm']>budget+1e-5:raise RuntimeError('Edit exceeded update budget')
                with torch.no_grad():
                    alt=answer_logits(model,[alternate],corpus.pad_id,device).softmax(-1)[0]
                    controls={}
                    for group,pre in before.items():
                        post=evaluate_controls(model,groups[group],profiles,corpus,device)
                        correct=pre['correct'];kl=(pre['log_probs'].exp()*(pre['log_probs']-post['log_probs'])).sum(-1)
                        controls[group]={'n':len(correct),'pre_correct':int(correct.sum()),
                          'preserved_among_pre_correct':float(post['correct'][correct].float().mean()) if bool(correct.any()) else None,
                          'prediction_accuracy_after':float(post['correct'].float().mean()),'mean_kl':float(kl.mean())}
                result['edits'].append({'fact_index':fact_index,'entity_index':i,'attribute':ATTRIBUTES[a],
                    'old_token':profile.values[a],'new_token':new_value,'model':name,'budget':budget,**edit,
                    'alternate_new_probability':float(alt[new_value]),'alternate_predicts_new':int(alt.argmax())==new_value,'controls':controls})
                atomic_json(args.output,result)
                print('edit',fact_index,name,ATTRIBUTES[a],'budget',budget,'success',edit['success'],'delta',round(edit['weight_delta_norm'],4),flush=True)
            with torch.no_grad():parameter_ref.copy_(original)
    result['complete']=True;atomic_json(args.output,result);print('EDITING_COMPLETE',len(chosen),flush=True)
if __name__=='__main__':main()

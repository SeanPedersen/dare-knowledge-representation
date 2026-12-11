"""Paired BioS editing comparison: side/direct DREGA and intercomponent UFO.

UFO adapts fl97inc/are-ufos-real's intercomponent MLP method (Apache-2.0):
per-layer per-feature batch normalization, layer metadata, bottleneck AE,
separate stopped-gradient organizer update, lowest-error selection per layer.
For variable-length biographies, the readout position is the colon after
Answer when present, otherwise the final non-padding input token. Direct
DREGA partitions the unmodified residual at that same per-row position.
"""
from __future__ import annotations
import argparse,hashlib,math,sys,time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from kr.lm import build_factual_lm_corpus
from kr.bios_editing import ATTRIBUTES,profiles_from_corpus,question_prefix,alternate_training_ids,answer_logits,edit_weight
from kr.modules import BilinearEnergyHead
from kr.losses import scale_free_factorization_loss,projection_orthogonality_loss,drega_ebm_loss
from exp_bios_editing import init_model,atomic_json,predict,evaluate_controls,control_groups

METHODS=('vanilla','side_drega','direct_drega','ufo_selective','ufo_all')
LAYERS=(2,3)
class Organizer(nn.Module):
 def __init__(self,width):
  super().__init__();self.net=nn.Sequential(nn.Linear(width+2,128),nn.ReLU(),nn.Linear(128,2),nn.Linear(2,128),nn.ReLU(),nn.Linear(128,width))
 def forward(self,rows):return self.net(rows)

def readout_positions(inp,corpus):
 valid=inp.ne(corpus.pad_id);last=valid.sum(1)-1
 answer=inp.eq(corpus.vocab['Answer']) & valid
 has=answer.any(1);colon=answer.long().argmax(1)+1
 if bool((has & ((colon>=inp.shape[1]) | (inp.gather(1,colon.clamp(max=inp.shape[1]-1).unsqueeze(1)).squeeze(1)!=corpus.vocab[':']))).any()):raise RuntimeError('Invalid Answer prefix')
 return torch.where(has,colon,last)

def ufo_rows(features,positions):
 rows=[]; b=len(positions);idx=torch.arange(b,device=positions.device)
 for i in LAYERS:
  x=features[i][idx,positions].float(); x=(x-x.mean(0,keepdim=True))/x.std(0,unbiased=False,keepdim=True).clamp_min(1e-6)
  metadata=F.one_hot(torch.full((b,),i-LAYERS[0],device=x.device),num_classes=2).to(x.dtype)
  rows.append(torch.cat((metadata,x),-1))
 return torch.cat(rows)

def build_model(corpus,args,method,backbone,device):
 torch.manual_seed(args.seed); model=init_model(corpus,args.dim,4,8,method=='side_drega')
 missing,unexpected=model.load_state_dict(backbone,strict=False)
 if unexpected or any(not k.startswith('drega_taps.') for k in missing):raise RuntimeError('Unmatched backbone')
 if not all(torch.equal(value,model.state_dict()[key]) for key,value in backbone.items()):raise RuntimeError('Backbone differs')
 if method=='direct_drega':
  model.direct_energies=nn.ModuleDict({str(i):BilinearEnergyHead(8,args.dim//8,normalize=True) for i in LAYERS})
 assert all(getattr(m,'dropout',0)==0 for m in model.modules() if isinstance(getattr(m,'dropout',0),(int,float)))
 return model.to(device)

def train(model,method,data,corpus,args,device):
 optimizer=torch.optim.AdamW(model.parameters(),lr=6e-4,betas=(.9,.95),weight_decay=.1)
 schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.steps,eta_min=3e-5)
 organizer=Organizer(args.dim*4).to(device) if method.startswith('ufo_') else None
 if organizer is not None:
  torch.manual_seed(args.seed+417);organizer.apply(lambda m: m.reset_parameters() if hasattr(m,'reset_parameters') else None)
  org_opt=torch.optim.Adam(organizer.parameters(),lr=1e-3)
  org_initial=next(organizer.parameters()).detach().clone()
 gen=torch.Generator(device=device).manual_seed(args.seed+7819);sampling=hashlib.sha256();diagnostics={}; last_loss={}
 features={};handles=[]
 if organizer is not None:
  for i in LAYERS:
   def hook(module,inputs,out,layer=i):features[layer]=out
   handles.append(model.blocks[i].mlp[1].register_forward_hook(hook))
 torch.cuda.synchronize();started=time.perf_counter();model.train()
 for step in range(1,args.steps+1):
  rows=torch.randint(0,len(data),(args.batch_size,),generator=gen,device=device)
  if step in (1,args.steps):sampling.update(rows.cpu().numpy().tobytes())
  batch=data[rows];inp=batch[:,:-1];tgt=batch[:,1:];positions=readout_positions(inp,corpus)
  with torch.amp.autocast(device_type='cuda',dtype=torch.bfloat16):
   logits,slots,hidden=model(inp,inp!=corpus.pad_id)
   ce=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),tgt.reshape(-1),ignore_index=corpus.pad_id)
  aux=ce.new_zeros((),dtype=torch.float32); org_rows=None; ramp=min(1.,step/200)
  if method=='side_drega':
   for layer in LAYERS:
    z=slots[layer].float();tap=model.drega_taps[str(layer)]
    aux=aux+ramp*(.2*scale_free_factorization_loss(z)+.05*projection_orthogonality_loss(tap.proj_w.float())+.15*drega_ebm_loss(tap.ebm,z,margin=1.)[0])/len(LAYERS)
  elif method=='direct_drega':
   ix=torch.arange(len(batch),device=device)
   for layer in LAYERS:
    z=hidden[layer][ix,positions].float().reshape(-1,8,args.dim//8)
    aux=aux+ramp*(.2*scale_free_factorization_loss(z)+.15*drega_ebm_loss(model.direct_energies[str(layer)],z,margin=1.)[0])/len(LAYERS)
  elif organizer is not None:
   organizer.requires_grad_(False);org_rows=ufo_rows(features,positions); rec=organizer(org_rows);aux=F.mse_loss(rec,org_rows[:,2:])*max(0.,min(1.,(step-250)/250))
  loss=ce.float()+aux
  if not bool(torch.isfinite(loss)):raise RuntimeError('Non-finite primary loss')
  if method!='vanilla' and step in (1,args.steps):
   target=model.blocks[2].mlp[2].weight;gm=torch.autograd.grad(ce,target,retain_graph=True)[0]
   if aux.requires_grad:ga=torch.autograd.grad(aux,target,retain_graph=True,allow_unused=True)[0]
   else:ga=None
   diagnostics[str(step)]={'aux_grad_norm':float(ga.norm()) if ga is not None else 0.,'lm_grad_norm':float(gm.norm()),'loss':float(loss.detach()),'aux_loss':float(aux.detach())}
  optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();schedule.step()
  if organizer is not None:
   organizer.requires_grad_(True);org_opt.zero_grad(set_to_none=True)
   detached=org_rows.detach();recon=organizer(detached);per=(recon-detached[:,2:]).square().mean(1).reshape(len(LAYERS),-1)
   fraction=1. if method=='ufo_all' else .25-(.15*min((step-1)/2000,1.))
   count=max(1,math.floor(per.shape[1]*fraction+.5));selected=per.sort(dim=1,stable=True).values[:,:count]
   org_loss=selected.mean()
   if not bool(torch.isfinite(org_loss)):raise RuntimeError('Non-finite organizer loss')
   org_loss.backward();org_opt.step();last_loss={'organizer_loss':float(org_loss.detach()),'selected_fraction':count/per.shape[1]}
  if step%400==0 or step==args.steps:print('TRAIN',method,step,'ce',round(float(ce),4),flush=True)
 for h in handles:h.remove()
 if organizer is not None:last_loss['organizer_parameter_delta']=float((next(organizer.parameters())-org_initial).norm().detach())
 torch.cuda.synchronize();elapsed=time.perf_counter()-started
 return elapsed,diagnostics,sampling.hexdigest(),organizer,last_loss

def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=0);p.add_argument('--steps',type=int,default=1600);p.add_argument('--batch-size',type=int,default=128);p.add_argument('--dim',type=int,default=512)
 p.add_argument('--max-edits',type=int,default=48);p.add_argument('--edit-steps',type=int,default=25);p.add_argument('--budgets',default='0.1,0.3,0.5,0.7,1.0');p.add_argument('--smoke',action='store_true');p.add_argument('--output-dir',type=Path,default=Path('/content/results/ufo'));p.add_argument('--checkpoint-dir',type=Path,default=Path('/content/checkpoints/ufo'))
 args=p.parse_args();torch.backends.cudnn.benchmark=True;device=torch.device('cuda');assert torch.cuda.is_available() and 'L4' in torch.cuda.get_device_name()
 corpus=build_factual_lm_corpus();profiles=profiles_from_corpus(corpus);perm=torch.randperm(320,generator=torch.Generator().manual_seed(2026)).tolist();test=perm[160:]
 data=torch.cat((corpus.train_ids,alternate_training_ids(corpus,profiles,perm[:160]))).to(device)
 torch.manual_seed(args.seed);reference=init_model(corpus,args.dim,4,8,False);backbone={k:v.clone() for k,v in reference.state_dict().items()};del reference
 args.output_dir.mkdir(parents=True,exist_ok=True);args.checkpoint_dir.mkdir(parents=True,exist_ok=True)
 meta={'seed':args.seed,'steps':args.steps,'batch_size':args.batch_size,'methods':{},'dropout':0.,'budgets':args.budgets,'max_edits':args.max_edits,'edit_steps':args.edit_steps,'ufo_adaptation':'per-layer MLP GELU output at Answer colon else last valid token; 2-d bottleneck, warmup 250-500, selective 25%-to-10% over 2000 updates','direct_adaptation':'8 residual channel partitions at same per-row readout; no projection','source_sha256':{str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in (Path(__file__).resolve(),ROOT/'experiments/exp_bios_editing.py',ROOT/'src/kr/bios_editing.py',ROOT/'src/kr/lm.py',ROOT/'src/kr/modules.py',ROOT/'src/kr/losses.py')}}
 models={};fingerprint=None
 for method in METHODS:
  model=build_model(corpus,args,method,backbone,device);elapsed,diag,fp,organizer,org=train(model,method,data,corpus,args,device)
  if fingerprint is not None and fp!=fingerprint:raise RuntimeError('Sampling order mismatch')
  fingerprint=fp;model.eval();models[method]=model
  checkpoint={'model':model.state_dict(),'method':method,'seed':args.seed,'organizer':organizer.state_dict() if organizer else None}
  torch.save(checkpoint,args.checkpoint_dir/f'{method}_{args.seed}.pt')
  meta['methods'][method]={'train_seconds':elapsed,'parameters':sum(p.numel() for p in model.parameters()),'organizer_parameters':sum(p.numel() for p in organizer.parameters()) if organizer else 0,'diagnostics':diag,'sampling_sha256_first_last':fp,**org}
  atomic_json(args.output_dir/f'seed{args.seed}_meta.json',meta)
 if args.smoke:
  for name in ('side_drega','direct_drega'):
   assert meta['methods'][name]['diagnostics'][str(args.steps)]['aux_grad_norm']>0
  # UFO warmup is zero in a short smoke; independently exercise a nonzero loss below.
  sm=models['vanilla'];features={};hooks=[]
  for i in LAYERS:
   def hook(m,inputs,out,layer=i):features[layer]=out
   hooks.append(sm.blocks[i].mlp[1].register_forward_hook(hook))
  inp=data[:args.batch_size,:-1];sm(inp,inp!=corpus.pad_id);pos=readout_positions(inp,corpus);u=Organizer(args.dim*4).to(device);rr=ufo_rows(features,pos);loss=F.mse_loss(u(rr),rr[:,2:]);g=torch.autograd.grad(loss,sm.blocks[2].mlp[2].weight)[0]
  assert torch.isfinite(loss) and float(g.norm())>0
  for h in hooks:h.remove()
  for name in ('ufo_selective','ufo_all'):assert meta['methods'][name]['organizer_parameter_delta']>0
  assert meta['methods']['ufo_selective']['selected_fraction']<meta['methods']['ufo_all']['selected_fraction']==1.
  for i,profile in enumerate(profiles):
   pos=int(corpus.val_qa_ans_pos[i]);assert question_prefix(profile,i%5,corpus.vocab)==corpus.val_qa_ids[i,:pos].tolist()
   assert profile.values[i%5]==int(corpus.val_qa_ans_tok[i])
  assert not set(perm[:160])&set(test)
  for name,model in models.items():
   saved=torch.load(args.checkpoint_dir/f'{name}_{args.seed}.pt',map_location=device,weights_only=True)
   assert all(torch.equal(value,saved['model'][key]) for key,value in model.state_dict().items())
   param=dict(model.named_parameters())['blocks.2.mlp.2.weight'];original=param.detach().clone()
   control=question_prefix(profiles[test[3]],1,corpus.vocab)
   with torch.no_grad():baseline_logits=answer_logits(model,[control],corpus.pad_id,device).clone()
   for i in test[:2]:
    with torch.no_grad():param.copy_(original)
    with torch.no_grad():assert torch.equal(answer_logits(model,[control],corpus.pad_id,device),baseline_logits)
    for budget in (.1,.3):
     with torch.no_grad():param.copy_(original)
     assert torch.equal(param,original)
     change=edit_weight(model,'blocks.2.mlp.2.weight',question_prefix(profiles[i],0,corpus.vocab),profiles[test[2]].values[0],corpus.pad_id,device,budget,.2,2)
     assert change['weight_delta_norm']<=budget+1e-5
   with torch.no_grad():param.copy_(original)
  meta['smoke']={'full_size':args.dim==512,'ufo_nonzero_backbone_gradient':float(g.norm()),'matched_sampling':True,'matched_backbone':True,'checkpoint_reload':True,'fact_extraction':True,'entity_disjoint':True,'independent_edit_reset':True,'norm_caps':True};atomic_json(args.output_dir/'smoke.json',meta);print('SMOKE_COMPLETE',flush=True);return
 entries=[(i,a,v) for i in test for a in range(5) for v in (0,1)];labels=[profiles[i].values[a] for i,a,v in entries]
 predictions={name:predict(model,entries,profiles,corpus,device) for name,model in models.items()}
 eligible=[]
 for name,pred in predictions.items():
  meta['methods'][name].update({'known_both_forms':sum(pred[j]==labels[j] and pred[j+1]==labels[j+1] for j in range(0,len(entries),2)),'canonical_accuracy':sum(pred[j]==labels[j] for j in range(0,len(entries),2))/800,'heldout_accuracy':sum(pred[j]==labels[j] for j in range(1,len(entries),2))/800})
 for j in range(0,len(entries),2):
  i,a,_=entries[j]
  if all(predictions[n][j]==labels[j] and predictions[n][j+1]==labels[j+1] for n in METHODS):
   choices=[profiles[k] for k in test if k!=i and k%8==i%8 and profiles[k].values[a]!=profiles[i].values[a]]
   if choices:eligible.append((i,a,choices[0].values[a]))
 meta['eligible_common']=len(eligible);meta['candidate_facts']=800
 if not eligible:raise RuntimeError('No common known facts')
 order=torch.randperm(len(eligible),generator=torch.Generator().manual_seed(args.seed+9191)).tolist();chosen=[eligible[i] for i in order[:args.max_edits]];meta['selected_facts']=len(chosen);atomic_json(args.output_dir/f'seed{args.seed}_meta.json',meta)
 for name,model in models.items():
  out={'seed':args.seed,'method':name,'edits':[]};parameter=dict(model.named_parameters())['blocks.2.mlp.2.weight'];original=parameter.detach().clone()
  for fact_index,(i,a,new) in enumerate(chosen):
   with torch.no_grad():parameter.copy_(original)
   if not torch.equal(parameter,original):raise RuntimeError('Fact control baseline reset failed')
   profile=profiles[i];prefix=question_prefix(profile,a,corpus.vocab);alternate=question_prefix(profile,a,corpus.vocab,1);groups=control_groups(i,a,new,profiles,test)
   before={k:evaluate_controls(model,v,profiles,corpus,device) for k,v in groups.items() if v}
   for budget in map(float,args.budgets.split(',')):
    with torch.no_grad():parameter.copy_(original)
    assert torch.equal(parameter,original)
    torch.cuda.synchronize();start=time.perf_counter();edit=edit_weight(model,'blocks.2.mlp.2.weight',prefix,new,corpus.pad_id,device,budget,.2,args.edit_steps)
    torch.cuda.synchronize();edit['edit_seconds']=time.perf_counter()-start
    assert edit['weight_delta_norm']<=budget+1e-5
    with torch.no_grad():
     alt=answer_logits(model,[alternate],corpus.pad_id,device).softmax(-1)[0];controls={}
     for group,pre in before.items():
      post=evaluate_controls(model,groups[group],profiles,corpus,device);correct=pre['correct'];kl=(pre['log_probs'].exp()*(pre['log_probs']-post['log_probs'])).sum(-1)
      controls[group]={'n':len(correct),'pre_correct':int(correct.sum()),'preserved':int(post['correct'][correct].sum()),'mean_kl':float(kl.mean())}
    out['edits'].append({'fact_index':fact_index,'entity_index':i,'attribute':ATTRIBUTES[a],'old_token':profile.values[a],'new_token':new,'budget':budget,**edit,'alternate_predicts_new':int(alt.argmax())==new,'controls':controls})
   atomic_json(args.output_dir/f'seed{args.seed}_{name}.json',out)
   print('EDIT',args.seed,name,fact_index,flush=True)
  with torch.no_grad():parameter.copy_(original)
  out['complete']=True;atomic_json(args.output_dir/f'seed{args.seed}_{name}.json',out)
 meta['complete']=True;atomic_json(args.output_dir/f'seed{args.seed}_meta.json',meta);print('SEED_COMPLETE',args.seed,flush=True)
if __name__=='__main__':main()

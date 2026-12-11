"""Matched top-k SAEs and exploratory causal residual interventions for BioS.

Uses VM-local BioS pilot checkpoints. SAEs are fitted on entities disjoint from
intervention targets; activations are block-2 residuals at the answer position.
"""
import json,sys,time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from kr.lm import build_factual_lm_corpus
from kr.bios_editing import profiles_from_corpus, question_prefix, batch_prefixes
from exp_bios_editing import init_model, control_groups, atomic_json

torch.set_num_threads(2);device=torch.device('cuda')
corpus=build_factual_lm_corpus(); profiles=profiles_from_corpus(corpus)
perm=torch.randperm(320,generator=torch.Generator().manual_seed(2026)).tolist(); train=perm[:160]; test=perm[160:]
result=json.load(open('/content/results/bios_pilot.json')); assert result['complete']
selected=[x for x in result['edits'] if x['model']=='vanilla' and x['budget']==1.0]

class SAE(nn.Module):
 def __init__(self):
  super().__init__();self.enc=nn.Linear(512,1024);self.dec=nn.Linear(1024,512)
 def forward(self,x):
  z=F.relu(self.enc(x));v,i=z.topk(32,dim=-1); z=torch.zeros_like(z).scatter(-1,i,v)
  return self.dec(z),z

def get_residual(model,entries):
 outputs=[]
 for start in range(0,len(entries),128):
  batch=entries[start:start+128]; prefixes=[question_prefix(profiles[i],a,corpus.vocab,v) for i,a,v in batch]
  ids,last=batch_prefixes(prefixes,corpus.pad_id,device); saved=[]
  def hook(m,args,out):saved.append(out[torch.arange(len(batch),device=device),last].detach())
  h=model.blocks[2].register_forward_hook(hook)
  with torch.no_grad():model(ids,ids!=corpus.pad_id)
  h.remove();outputs.append(saved[0])
 return torch.cat(outputs).float()

def logits_with(model,prefix,replacement=None):
 ids,last=batch_prefixes([prefix],corpus.pad_id,device); handles=[]
 if replacement is not None:
  def hook(m,args,out):
   y=out.clone();y[0,last[0]]=replacement;return y
  handles.append(model.blocks[2].register_forward_hook(hook))
 logits=model(ids,ids!=corpus.pad_id)[0][0,last[0]].float()
 for h in handles:h.remove()
 return logits

out={'protocol':{'layer':2,'token':'answer position','train_entities':160,'test_entities':160,'latent_features':1024,'topk':32,'sae_steps':1000,'batch_size':128,'seed':2026,'intervention':'gradient-selected active feature subtraction; random active feature norm-matched control','checkpoints':'VM only'},'models':{}}
entries=[(i,a,0) for i in train for a in range(5)]; eval_entries=[(i,a,0) for i in test for a in range(5)]
for name in ('vanilla','drega'):
 model=init_model(corpus,512,4,8,name=='drega').to(device).eval()
 state=torch.load('/content/checkpoints/bios_pilot/'+name+'.pt',map_location=device,weights_only=True);model.load_state_dict(state['model'])
 for p in model.parameters():p.requires_grad_(False)
 x=get_residual(model,entries); y=get_residual(model,eval_entries); mean=x.mean(0); scale=(x-mean).square().mean().sqrt().clamp_min(1e-8)
 x=(x-mean)/scale; y=(y-mean)/scale
 torch.manual_seed(2026);sae=SAE().to(device);optim=torch.optim.Adam(sae.parameters(),lr=1e-3);gen=torch.Generator(device=device).manual_seed(7819)
 torch.cuda.synchronize();start=time.perf_counter()
 for step in range(1000):
  ix=torch.randint(len(x),(128,),generator=gen,device=device); recon,z=sae(x[ix]); loss=F.mse_loss(recon,x[ix]);optim.zero_grad();loss.backward();optim.step()
 torch.cuda.synchronize();seconds=time.perf_counter()-start
 with torch.no_grad():
  recon,z=sae(y);error=(recon-y).square().mean();denom=(y-y.mean(0)).square().mean();active=z.gt(0).float().sum(-1).mean();dead=z.gt(0).any(0).logical_not().float().mean()
 recon_correct=original_correct=0;rows=[]
 for item in selected:
  i=item['entity_index']; attr=('profession','city','tool','work','decade').index(item['attribute']);prefix=question_prefix(profiles[i],attr,corpus.vocab);target=profiles[i].values[attr]
  residual=get_residual(model,[(i,attr,0)])[0]; normalized=(residual-mean)/scale
  with torch.no_grad():
   reconstruction,z=sae(normalized.unsqueeze(0)); reconstruction=reconstruction[0]*scale+mean;z=z[0]
   orig=logits_with(model,prefix);reclog=logits_with(model,prefix,reconstruction)
  original_correct+=int(orig.argmax()==target);recon_correct+=int(reclog.argmax()==target)
  variable=residual.detach().clone().requires_grad_();log=logits_with(model,prefix,variable);gradient=torch.autograd.grad(log[target],variable)[0]
  directions=sae.dec.weight.detach().T*scale;score=(directions@gradient)*z
  active_ids=(z>0).nonzero().flatten()
  if len(active_ids)<2:continue
  best=int(active_ids[score[active_ids].argmax()]); random=int(active_ids[(active_ids!=best).nonzero().flatten()[0]])
  vector=directions[best]*z[best]; random_vector=directions[random]*z[random]; random_vector=random_vector*(vector.norm()/random_vector.norm().clamp_min(1e-12))
  with torch.no_grad():
   changed=logits_with(model,prefix,residual-vector);rand=logits_with(model,prefix,residual-random_vector)
  rows.append({'selected_feature':best,'random_feature':random,'ablation_norm':float(vector.norm()),'selected_target_logit_delta':float(changed[target]-orig[target]),'random_target_logit_delta':float(rand[target]-orig[target]),'selected_answer_changed':int(changed.argmax()!=orig.argmax()),'random_answer_changed':int(rand.argmax()!=orig.argmax())})
 out['models'][name]={'train_seconds':seconds,'heldout_normalized_mse':float(error),'heldout_fraction_variance_unexplained':float(error/denom),'mean_active_features':float(active),'dead_feature_fraction':float(dead),'original_correct':original_correct,'reconstruction_correct':recon_correct,'interventions':rows}
 atomic_json(Path('/content/results/bios_sae.json'),out)
out['complete']=True;atomic_json(Path('/content/results/bios_sae.json'),out)
print('SAE_COMPLETE',flush=True)

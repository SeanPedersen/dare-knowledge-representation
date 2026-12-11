"""Controlled factual-edit utilities for the existing synthetic BioS corpus.

Profiles are recovered from the corpus's documented canonical biography layout.
All editors act on a caller-selected existing model parameter; slot/readout
interventions are not mistaken for persistent weight edits.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F
from torch import Tensor
from kr.lm import FactualLMCorpus, SequenceDREGAGPT

ATTRIBUTES=('profession','city','tool','work','decade')
# Canonical layout from build_factual_lm_corpus.canonical_fact.
ATTRIBUTE_POSITIONS=(7,10,14,17,21)


@dataclass(frozen=True)
class Profile:
    index:int
    first:int
    last:int
    values:tuple[int,...]


def profiles_from_corpus(corpus:FactualLMCorpus)->list[Profile]:
    v=corpus.vocab
    markers={0:'<bos>',1:'Bio',2:':',5:'is',6:'a',8:'based',9:'in',
             11:'known',12:'for',13:'using',15:'and',16:'creating',
             18:'born',19:'during',20:'the',22:'.',23:'<eos>'}
    result=[]
    for i,row in enumerate(corpus.fact_true_ids):
        if any(int(row[pos])!=v[token] for pos,token in markers.items()):
            raise ValueError('Canonical biography layout changed; do not infer profiles')
        result.append(Profile(i,int(row[3]),int(row[4]),tuple(int(row[p]) for p in ATTRIBUTE_POSITIONS)))
    if len({(p.first,p.last) for p in result})!=len(result):raise ValueError('Duplicate entity names')
    return result


def question_prefix(profile:Profile,attribute:int,vocab:dict[str,int],variant:int=0)->list[int]:
    if attribute not in range(len(ATTRIBUTES)):raise ValueError('Unknown attribute')
    name=[profile.first,profile.last]
    def ids(words):return [vocab[w] for w in words]
    if variant==0:
        tokens=[ids(['What','profession','does'])+name+ids(['hold','?']),
                ids(['Where','does'])+name+ids(['work','?']),
                ids(['What','tool','does'])+name+ids(['use','?']),
                ids(['What','major','creation','did'])+name+ids(['produce','?']),
                ids(['When','was'])+name+ids(['born','?'])][attribute]
    elif variant==1:
        endings=[['is','a'],['based','in'],['using'],['creating'],['born','during','the']]
        tokens=name+ids(endings[attribute]+['?'])
    else:raise ValueError('Unknown prompt variant')
    return ids(['<bos>','Question',':'])+tokens+ids(['Answer',':'])


def alternate_training_ids(corpus:FactualLMCorpus,profiles:list[Profile],indices:list[int])->Tensor:
    """Teach alternate question form only on disjoint entities."""
    rows=[];v=corpus.vocab
    for i in indices:
        for attr in range(len(ATTRIBUTES)):
            tokens=question_prefix(profiles[i],attr,v,variant=1)+[profiles[i].values[attr],v['.'],v['<eos>']]
            if len(tokens)>corpus.seq_len:raise ValueError('Alternate question exceeds context')
            rows.append(tokens+[corpus.pad_id]*(corpus.seq_len-len(tokens)))
    return torch.tensor(rows,dtype=torch.long)


def batch_prefixes(prefixes:list[list[int]],pad_id:int,device:torch.device)->tuple[Tensor,Tensor]:
    if not prefixes:raise ValueError('No prompts')
    length=max(map(len,prefixes));ids=torch.full((len(prefixes),length),pad_id,dtype=torch.long,device=device)
    last=torch.empty(len(prefixes),dtype=torch.long,device=device)
    for i,prefix in enumerate(prefixes):
        ids[i,:len(prefix)]=torch.tensor(prefix,device=device);last[i]=len(prefix)-1
    return ids,last


def answer_logits(model:SequenceDREGAGPT,prefixes:list[list[int]],pad_id:int,device:torch.device)->Tensor:
    ids,last=batch_prefixes(prefixes,pad_id,device)
    logits,_,_=model(ids,ids!=pad_id)
    return logits[torch.arange(ids.shape[0],device=device),last].float()


def rank_one_component(gradient:Tensor,iterations:int=6)->Tensor:
    """Deterministic power iteration approximation to the leading rank-one gradient."""
    if gradient.ndim!=2:raise ValueError('Rank-one update needs a matrix')
    g=gradient.float();v=torch.ones(g.shape[1],device=g.device,dtype=g.dtype)
    v=F.normalize(v,dim=0,eps=1e-12)
    for _ in range(iterations):
        u=F.normalize(g@v,dim=0,eps=1e-12);v=F.normalize(g.T@u,dim=0,eps=1e-12)
    return torch.outer(g@v,v).to(gradient.dtype)


def edit_weight(model:SequenceDREGAGPT,parameter_name:str,prefix:list[int],new_answer:int,pad_id:int,
                device:torch.device,max_norm:float,step_size:float,max_steps:int,rank_one:bool=False,
                target_probability:float=.8)->dict:
    """Edit one weight matrix using projected gradient descent on one new answer.

    Callers must start each independent edit from the same saved pre-edit weight.
    Caps are Euclidean/Frobenius distance from that weight, not per-step clips.
    No evaluation controls or held-out prompts are used in the objective.
    """
    if max_norm<=0 or step_size<=0 or max_steps<1:raise ValueError('Invalid edit budget')
    param=dict(model.named_parameters())[parameter_name]
    if param.ndim!=2:raise ValueError('Editing target must be a matrix')
    baseline=param.detach().clone();model.eval();target=torch.tensor([new_answer],device=device)
    success=False;steps=0;prob=0.
    for step in range(1,max_steps+1):
        logits=answer_logits(model,[prefix],pad_id,device)
        probabilities=logits.softmax(-1)[0];prob=float(probabilities[new_answer].detach())
        if int(probabilities.argmax())==new_answer and prob>=target_probability:
            success=True;break
        loss=F.cross_entropy(logits,target)
        grad=torch.autograd.grad(loss,param)[0]
        if rank_one:grad=rank_one_component(grad)
        with torch.no_grad():
            param.add_(grad,alpha=-step_size)
            delta=param-baseline
            if rank_one:
                delta=rank_one_component(delta)
                param.copy_(baseline+delta)
            norm=delta.norm()
            if float(norm)>max_norm:param.copy_(baseline+delta*(max_norm/norm))
        steps=step
    with torch.no_grad():
        probs=answer_logits(model,[prefix],pad_id,device).softmax(-1)[0]
        prob=float(probs[new_answer]);success=int(probs.argmax())==new_answer and prob>=target_probability
        norm=float((param-baseline).norm())
    return {'steps':steps,'success':success,'target_probability':prob,'weight_delta_norm':norm,
            'rank_one_update':rank_one,'max_norm':max_norm}

"""Exploratory matched birthplace/date swaps from the fixed training token subset.

This is an intentionally narrow feasibility probe, not a hallucination benchmark.
Examples are extracted with fixed regexes, filtered to multiword subjects, and
paired with a different value from the same relation. Each literal positive is
present in training; each generated negative is rejected if present in training.
No test pairs are used for training or model selection. An NLL paired preference
is only a proxy for whether the LM learned the fact, not proof of knowledge.
"""
from __future__ import annotations
import argparse, hashlib, json, re
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from exp_llm_wikitext import load_wikitext_tokens, LLMSpec
from exp_llm_datalim import make_model
from kr.direct import DirectDREGALLM

ENTITY = r'([A-Z][a-z]+(?:[ -][A-Z][a-z]+){0,3})'
PATTERNS = {
    'birthplace': re.compile(ENTITY + r' was born in ' + ENTITY),
    'birthdate': re.compile(ENTITY + r' was born on (\d{1,2} (?:January|February|March|April|May|June|July|August|September|October|November|December) \d{4})'),
}


def construct_pairs(text):
    examples=[]
    for relation, pattern in PATTERNS.items():
        matches=list(pattern.finditer(text)); records=[]; seen=set()
        for match in matches:
            subject,value=match.group(1),match.group(2)
            if len(subject.split())<2 or subject.startswith(('Artist ', 'The ')): continue
            if subject in seen: continue
            seen.add(subject); records.append((subject,value,match.group(0)))
        for i,(subject,value,positive) in enumerate(records):
            prefix=positive[:-len(value)]
            for offset in range(1,len(records)):
                other=records[(i+offset)%len(records)][1]
                negative=prefix+other
                if other != value and negative not in text:
                    examples.append({'relation':relation,'positive':positive,'negative':negative,'prefix':prefix,'true_value':value,'wrong_value':other})
                    break
    return examples


def average_precision(pos,neg):
    ranked=sorted([(x,1) for x in pos]+[(x,0) for x in neg],reverse=True)
    hits=0; total=0.; seen=0; i=0
    while i < len(ranked):
        j=i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]: j+=1
        group_hits=sum(label for _,label in ranked[i:j]); hits+=group_hits; seen+=j-i
        total+=group_hits * hits / seen
        i=j
    return total/max(1,len(pos))


def metrics(pos, neg):
    n=len(pos)
    return {'n':n, 'auroc':sum((a>b)+.5*(a==b) for a in neg for b in pos)/(n*n),
            'auprc':average_precision(neg,pos), 'paired_accuracy':sum((b>a)+.5*(b==a) for a,b in zip(pos,neg))/n,
            'positive_scores':pos,'negative_scores':neg}


@torch.no_grad()
def score(model, tokenizer, sentence, prefix, device):
    ids=tokenizer.encode(sentence,add_special_tokens=False)
    prefix_ids=tokenizer.encode(prefix.rstrip(),add_special_tokens=False)
    if len(ids)<3: raise ValueError('example too short')
    batch=torch.tensor([ids],device=device)
    residuals={}; hooks=[]
    if isinstance(model,DirectDREGALLM) and model.direct_use_ebm:
        for layer in model.direct_layers:
            def capture(module, inputs, output, index=layer):
                residuals[index]=output[:,-1,:].reshape(1,model.num_slots,model.slot_dim).float()
            hooks.append(model.blocks[layer].register_forward_hook(capture))
    try:
        with torch.amp.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            logits,slots,_,hidden=model(batch)
    finally:
        for hook in hooks: hook.remove()
    tok_nll=F.cross_entropy(logits[:,:-1].float().reshape(-1,logits.shape[-1]),batch[:,1:].reshape(-1),reduction='none')
    # Prefix tokenizer boundaries can merge with the next token, hence include its final token.
    start=max(0,len(prefix_ids)-1)
    suffix_nll=tok_nll[start:].mean().item()
    split=max(1,len(ids)//2)
    sim=F.cosine_similarity(hidden[:,:split].float().mean(1),hidden[:,split:].float().mean(1)).item()
    msp=-F.softmax(logits[:,:-1].float(),dim=-1).amax(dim=-1).mean().item()
    out={'nll':tok_nll.mean().item(),'object_nll':suffix_nll,'negative_segment_cosine':-sim,'negative_msp':msp}
    if slots and model.use_ebm:
        energies=[]
        for layer,z in slots.items():
            value=model.drega_taps[str(layer)].ebm(z.float()).item()
            out[f'energy_layer_{layer}']=value; energies.append(value)
        out['energy_unstandardized_layer_mean']=sum(energies)/len(energies)
    if residuals:
        energies=[]
        for layer,z in residuals.items():
            value=model.direct_energies[str(layer)](z).item()
            out[f'energy_layer_{layer}']=value; energies.append(value)
        out['energy_unstandardized_layer_mean']=sum(energies)/len(energies)
    return out


def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoints',type=Path,default=Path('/content/checkpoints/datalim'))
    p.add_argument('--cache-dir',type=Path,default=Path('/content/data/wt103')); p.add_argument('--methods',default='vanilla,dropout,full,factorization,diversity,relational')
    p.add_argument('--output',type=Path,default=Path('/content/results/exp_llm_relational_results.json'))
    args=p.parse_args(); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train,_,vocab=load_wikitext_tokens(args.cache_dir,2_000_000,full_validation=True)
    tokenizer=AutoTokenizer.from_pretrained('gpt2',local_files_only=True)
    text=tokenizer.decode(train.tolist()); pairs=construct_pairs(text)
    if len(pairs)<6: raise RuntimeError('Insufficient extracted pairs for held-out classifier evaluation')
    # Split by pair before fitting a bag-of-words classifier; original and swap stay together.
    pairs.sort(key=lambda x: hashlib.sha256((x['relation']+'|'+x['positive']).encode()).hexdigest())
    nfit=max(2,len(pairs)//3); fit_pairs,test_pairs=pairs[:nfit],pairs[nfit:]
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    vectorizer=CountVectorizer(ngram_range=(1,1),binary=True)
    fit_text=[s for pair in fit_pairs for s in (pair['positive'],pair['negative'])]
    labels=[i for _ in fit_pairs for i in (0,1)]
    classifier=LogisticRegression(random_state=0).fit(vectorizer.fit_transform(fit_text),labels)
    test_text=[s for pair in test_pairs for s in (pair['positive'],pair['negative'])]
    nonrel=classifier.predict_proba(vectorizer.transform(test_text))[:,1].tolist()
    result={'test_definition':'train-subset literal facts with same-relation value swaps absent from training stream; small and automatically extracted',
            'classifier':'binary unigram logistic regression, pair-disjoint deterministic fit/test split',
            'classifier_fit_pairs':fit_pairs, 'example_count':len(test_pairs),'pairs':test_pairs,
            'nonrel_classifier':metrics(nonrel[::2],nonrel[1::2]),'methods':{}}
    pairs=test_pairs
    for name in args.methods.split(','):
        ckpt=torch.load(args.checkpoints/f'{name}.pt',map_location='cpu',weights_only=True)
        opts=ckpt['args']; spec=LLMSpec(**ckpt['spec'])
        model=make_model(spec,vocab,opts['seq_len'],opts['dim'],opts['layers'],opts['heads'],opts['hidden'])
        model.load_state_dict(ckpt['model']); del ckpt; model.to(device).eval()
        pos=[]; neg=[]
        for pair in pairs:
            pos.append(score(model,tokenizer,pair['positive'],pair['prefix'],device))
            neg.append(score(model,tokenizer,pair['negative'],pair['prefix'],device))
        scores={key:metrics([x[key] for x in pos],[x[key] for x in neg]) for key in pos[0]}
        known=[i for i in range(len(pairs)) if pos[i]['object_nll'] < neg[i]['object_nll']]
        scores['lm_preferred_positive_indices']=known
        for key in pos[0]:
            if known:
                scores[key]['paired_accuracy_on_lm_preferred_subset']=sum(neg[i][key]>pos[i][key] for i in known)/len(known)
        result['methods'][name]=scores
        args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(result,indent=2,allow_nan=False))
        print(name,'pairs',len(pairs),'lm preferred',len(known),flush=True)
        del model
        if device.type=='cuda': torch.cuda.empty_cache()

if __name__=='__main__': main()

"""Controlled data-limited WikiText experiment; run inside a GPU runtime.

This runner reuses the established model and losses. Results are saved at every
checkpoint; model checkpoints stay on the remote machine due to bandwidth limits.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, subprocess, time
from dataclasses import asdict
from pathlib import Path
import torch
import torch.nn.functional as F
from exp_llm_wikitext import LLMSpec, load_wikitext_tokens, pack_blocks
from kr.llm import ModernDREGALLM, attention_diversity_loss
from kr.direct import DirectDREGALLM
from kr.losses import scale_free_factorization_loss, projection_orthogonality_loss, drega_ebm_loss
from kr.metrics import representation_diagnostics

LAYERS = tuple(range(6))
SPECS = {
    'vanilla': LLMSpec(name='vanilla'),
    'dropout': LLMSpec(name='dropout', dropout=.1),
    'diversity': LLMSpec(name='diversity', drega_layers=LAYERS, num_slots=16, lambda_fac=0, lambda_ortho=0),
    'factorization': LLMSpec(name='factorization', drega_layers=LAYERS, num_slots=16),
    'relational': LLMSpec(name='relational', drega_layers=LAYERS, num_slots=16, use_ebm=True, lambda_fac=0, lambda_ortho=0),
    'full': LLMSpec(name='full', drega_layers=LAYERS, num_slots=16, use_ebm=True),
    'direct_fac': LLMSpec(name='direct_fac', drega_layers=LAYERS, num_slots=12, lambda_fac=.01, lambda_div=0, lambda_ortho=0),
    'direct_full': LLMSpec(name='direct_full', drega_layers=LAYERS, num_slots=12, use_ebm=True, lambda_fac=.01, lambda_rel=.01, lambda_div=0, lambda_ortho=0),
    'direct_fac_dropout': LLMSpec(name='direct_fac_dropout', drega_layers=LAYERS, num_slots=12, lambda_fac=.01, lambda_div=0, lambda_ortho=0, dropout=.1),
    'direct_full_dropout': LLMSpec(name='direct_full_dropout', drega_layers=LAYERS, num_slots=12, use_ebm=True, lambda_fac=.01, lambda_rel=.01, lambda_div=0, lambda_ortho=0, dropout=.1),
    'full_dropout': LLMSpec(name='full_dropout', drega_layers=LAYERS, num_slots=16, use_ebm=True, dropout=.1),
    'factorization_dropout': LLMSpec(name='factorization_dropout', drega_layers=LAYERS, num_slots=16, dropout=.1),
    'diversity_dropout': LLMSpec(name='diversity_dropout', drega_layers=LAYERS, num_slots=16, lambda_fac=0, lambda_ortho=0, dropout=.1),
    'relational_dropout': LLMSpec(name='relational_dropout', drega_layers=LAYERS, num_slots=16, use_ebm=True, lambda_fac=0, lambda_ortho=0, dropout=.1),
}

@torch.no_grad()
def evaluate(model, blocks, batch_size, device):
    model.eval()
    loss, count = 0., 0
    for batch in blocks.split(batch_size):
        batch = batch.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits, _, _, _ = model(batch[:, :-1])
            value = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1), reduction='sum')
        loss += value.item(); count += batch.shape[0] * (batch.shape[1] - 1)
    return loss / count

def atomic_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
    os.replace(tmp, path)

def sync(device):
    if device.type == 'cuda': torch.cuda.synchronize()

def valid_training_starts(token_count, seq_len, spans):
    """Eligible window starts whose seq_len+1 tokens avoid half-open spans."""
    possible = token_count - seq_len
    if possible <= 0: raise ValueError('Training stream shorter than one window')
    keep = torch.ones(possible, dtype=torch.bool)
    for start, end in spans:
        if start < 0 or end > token_count or start >= end:
            raise ValueError('Invalid overlap span')
        keep[max(0, start-seq_len):min(possible, end)] = False
    return torch.arange(possible)[keep]


def make_model(spec, vocab, seq, dim, layers, heads, hidden):
    selected = tuple(i for i in spec.drega_layers if i < layers)
    common = dict(vocab_size=vocab, max_seq_len=seq, d_model=dim, n_layer=layers, n_head=heads, mlp_hidden=hidden, dropout=spec.dropout)
    if spec.name.startswith('direct_'):
        return DirectDREGALLM(**common, num_slots=spec.num_slots, slot_dim=dim // spec.num_slots, direct_layers=selected, use_ebm=spec.use_ebm)
    return ModernDREGALLM(**common, num_slots=spec.num_slots, slot_dim=spec.slot_dim, drega_layers=selected, use_ebm=spec.use_ebm)

def run(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True
    train, val, vocab = load_wikitext_tokens(args.cache_dir, max_train_tokens=args.train_tokens, full_validation=True)
    if len(train) != args.train_tokens: raise ValueError('Training subset shorter than requested')
    val_blocks = pack_blocks(val, args.seq_len)
    probe = pack_blocks(train[:min(len(train), 512 * args.seq_len)], args.seq_len)
    print(f'device={device} train={len(train)} val={len(val)} val_blocks={len(val_blocks)}', flush=True)
    result = {'config': vars(args).copy(), 'device': str(device), 'train_sha256': hashlib.sha256(train.numpy().tobytes()).hexdigest(),
              'val_sha256': hashlib.sha256(val.numpy().tobytes()).hexdigest(), 'val_tokens': len(val), 'runs': {}}
    result['config'] = {k: str(v) if isinstance(v, Path) else v for k,v in result['config'].items()}
    for key in ('train_sha256', 'val_sha256'):
        expected = getattr(args, 'expect_' + key)
        if expected and result[key] != expected:
            raise ValueError(f'{key} does not match the previous experiment')
    result['revision'] = subprocess.getoutput('git rev-parse HEAD')
    # The source tree is often uploaded without .git and may be untracked locally.
    project = Path(__file__).resolve().parents[1]
    result['source_sha256'] = {str(path.relative_to(project)): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in (Path(__file__).resolve(), project/'src/kr/llm.py', project/'src/kr/direct.py', project/'src/kr/losses.py')}
    allowed_starts = None
    if args.exclude_audited_overlap:
        audit = json.loads(args.exclude_audited_overlap.read_text())
        if audit['train_sha256'] != result['train_sha256'] or audit['val_sha256'] != result['val_sha256']:
            raise ValueError('Split audit does not match the current train/validation tokens')
        possible = len(train) - args.seq_len
        allowed_starts = valid_training_starts(len(train),args.seq_len,audit['matching_training_spans_half_open'])
        if len(allowed_starts)==0: raise ValueError('No valid training windows remain')
        result['excluded_training_start_count'] = possible-len(allowed_starts)
        result['audited_overlap_window_tokens'] = audit['window_tokens']
    # Restore a single initialized backbone into all architectures, since constructing
    # auxiliary heads otherwise changes RNG consumption during global initialization.
    torch.manual_seed(args.seed)
    reference = make_model(SPECS['vanilla'], vocab, args.seq_len, args.dim, args.layers, args.heads, args.hidden)
    backbone = {k: v.clone() for k,v in reference.state_dict().items()}
    del reference
    for name in args.methods.split(','):
        spec = SPECS[name]
        torch.manual_seed(args.seed)
        model = make_model(spec, vocab, args.seq_len, args.dim, args.layers, args.heads, args.hidden)
        missing, unexpected = model.load_state_dict(backbone, strict=False)
        assert not unexpected and all(k.startswith(('drega_taps.', 'direct_energies.')) for k in missing)
        model = model.to(device)
        params = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
        decay = [p for n,p in params if p.ndim >= 2 and 'tok_emb' not in n and 'lm_head' not in n and 'drega_taps' not in n and 'direct_energies' not in n]
        no_decay = [p for n,p in params if not (p.ndim >= 2 and 'tok_emb' not in n and 'lm_head' not in n and 'drega_taps' not in n and 'direct_energies' not in n)]
        opt = torch.optim.AdamW([{'params':decay, 'weight_decay':.1}, {'params':no_decay, 'weight_decay':.01}], lr=6e-4, betas=(.9,.95), fused=device.type=='cuda')
        def lr(step):
            if step < 100: return (step+1)/100
            return .1+.9*.5*(1+math.cos(math.pi*(step-100)/max(1,args.steps-100)))
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr)
        sampling = torch.Generator().manual_seed(args.seed + 8731)
        offsets = torch.arange(args.seq_len+1)
        run = {'spec':asdict(spec), 'curve':[], 'params':sum(p.numel() for p in model.parameters())}
        result['runs'][name] = run
        if device.type == 'cuda': torch.cuda.reset_peak_memory_stats()
        training_time = 0.; eval_time = 0.
        for step in range(1,args.steps+1):
            sync(device); started = time.perf_counter()
            model.train()
            starts = torch.randint(0,len(allowed_starts) if allowed_starts is not None else len(train)-args.seq_len,(args.batch_size,),generator=sampling)
            if allowed_starts is not None: starts = allowed_starts[starts]
            batch = train[starts[:,None]+offsets].long().to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type=='cuda'):
                logits, slots, attns, _ = model(batch[:,:-1])
                ce = F.cross_entropy(logits.reshape(-1,vocab),batch[:,1:].reshape(-1))
            terms = {'fac':ce.new_zeros(()), 'ortho':ce.new_zeros(()), 'div':ce.new_zeros(()), 'rel':ce.new_zeros(())}
            if isinstance(model, DirectDREGALLM):
                terms['fac'], terms['rel'] = model.direct_losses(slots)
            for i in model.drega_layers:
                tap = model.drega_taps[str(i)]; live=slots[i].float(); eff=tap.slots_with_queue(live)
                if spec.lambda_fac: terms['fac'] = terms['fac'] + scale_free_factorization_loss(eff)
                if spec.lambda_ortho: terms['ortho'] = terms['ortho'] + projection_orthogonality_loss(tap.proj_w.float())
                if spec.lambda_div: terms['div'] = terms['div'] + attention_diversity_loss(attns[i])
                if spec.use_ebm: terms['rel'] = terms['rel'] + drega_ebm_loss(tap.ebm,eff,margin=1.)[0]
                tap.enqueue(live)
            if not isinstance(model, DirectDREGALLM):
                terms = {k:v/max(1,len(model.drega_layers)) for k,v in terms.items()}
            ramp = min(1.,step/spec.warmup_steps) if spec.warmup_steps else 1.
            aux = ramp*(spec.lambda_fac*terms['fac']+spec.lambda_ortho*terms['ortho']+spec.lambda_div*terms['div']+spec.lambda_rel*terms['rel'])
            diag = {}
            if slots and step in (1, args.steps):
                target = model.blocks[-1].mlp.down.weight
                gm = torch.autograd.grad(ce, target, retain_graph=True, allow_unused=True)[0]
                ga = torch.autograd.grad(aux, target, retain_graph=True, allow_unused=True)[0]
                if gm is not None and ga is not None:
                    diag = {'aux_to_lm_grad_norm':(ga.norm()/gm.norm().clamp_min(1e-12)).item(), 'gradient_cosine':F.cosine_similarity(gm.flatten(),ga.flatten(),dim=0).item()}
            opt.zero_grad(set_to_none=True)
            (ce+aux).backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); scheduler.step()
            sync(device); training_time += time.perf_counter()-started
            if step % args.eval_every == 0 or step == args.steps:
                t = time.perf_counter(); v=evaluate(model,val_blocks,args.eval_batch_size,device); tr=evaluate(model,probe,args.eval_batch_size,device); sync(device); eval_time += time.perf_counter()-t
                record = {'step':step,'tokens':step*args.batch_size*args.seq_len,'effective_epochs':step*args.batch_size*args.seq_len/len(train),
                          'train_seconds':training_time,'evaluation_seconds':eval_time,'tokens_per_second':step*args.batch_size*args.seq_len/training_time,
                          'peak_gpu_bytes':torch.cuda.max_memory_allocated() if device.type=='cuda' else 0,
                          'val_ce':v,'val_ppl':math.exp(v),'probe_ce':tr,'probe_ppl':math.exp(tr),'generalization_gap':v-tr,
                          'lm_loss':ce.item(),'aux_weighted':aux.item(),'losses':{k:x.item() for k,x in terms.items()}, **diag}
                if slots:
                    last=slots[max(slots)].detach().float()
                    if last.ndim == 4: last = last.reshape(-1, last.shape[-2], last.shape[-1])
                    record['slot_diagnostics']=representation_diagnostics(last)
                    record['slot_norms']=last.norm(dim=-1).mean(dim=0).tolist()
                    record['slot_variances']=last.var(dim=0,unbiased=False).mean(dim=-1).tolist()
                if not all(math.isfinite(x) for x in (v,tr,ce.item(),aux.item())): raise RuntimeError('Non-finite loss')
                run['curve'].append(record); atomic_json(args.output,result)
                print(json.dumps({'method':name,**record}),flush=True)
        if args.save_checkpoints:
            args.checkpoint_dir.mkdir(parents=True,exist_ok=True)
            torch.save({'model':model.state_dict(),'spec':asdict(spec),'args':result['config']},args.checkpoint_dir/f'{name}.pt')
        run['complete']=True; atomic_json(args.output,result)
        del model,opt,scheduler
        if device.type=='cuda': torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--methods', default='vanilla,dropout,full,factorization,diversity,relational')
    p.add_argument('--steps',type=int,default=1200); p.add_argument('--batch-size',type=int,default=64); p.add_argument('--seq-len',type=int,default=256)
    p.add_argument('--eval-every',type=int,default=150); p.add_argument('--eval-batch-size',type=int,default=16); p.add_argument('--train-tokens',type=int,default=2_000_000)
    p.add_argument('--expect-train-sha256',default='',help='Require exactly the previous train token stream')
    p.add_argument('--expect-val-sha256',default='',help='Require exactly the previous validation token stream')
    p.add_argument('--exclude-audited-overlap',type=Path,help='Exclude training windows intersecting 64-token audited duplicate spans')
    p.add_argument('--seed',type=int,default=0); p.add_argument('--dim',type=int,default=768); p.add_argument('--layers',type=int,default=6); p.add_argument('--heads',type=int,default=12); p.add_argument('--hidden',type=int,default=2048)
    p.add_argument('--cache-dir',type=Path,default=Path('/content/data/wt103')); p.add_argument('--output',type=Path,default=Path('/content/results/exp_llm_datalim_results.json'))
    p.add_argument('--checkpoint-dir',type=Path,default=Path('/content/checkpoints/datalim')); p.add_argument('--save-checkpoints',action='store_true')
    run(p.parse_args())
if __name__=='__main__': main()

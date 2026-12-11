"""Summarize completed paired BioS runs without treating control rows as independent."""
import gzip,json,statistics
from pathlib import Path
D=Path(__file__).resolve().parents[1]/'results'/'bios_ufo'
M=('vanilla','side_drega','direct_drega','ufo_selective','ufo_all')
G=('same_entity_other_attributes','other_entities_old_value','other_entities_new_value','unrelated_facts')
def load(name):
 with gzip.open(D/name,'rt') as f:return json.load(f)
def mean(a):return statistics.mean(a) if a else None
summary={'seeds':{}}
for seed in range(3):
 try:meta=load(f'seed{seed}_meta.json.gz')
 except FileNotFoundError:continue
 if not meta.get('complete'):continue
 data={m:load(f'seed{seed}_{m}.json.gz') for m in M}
 if not all(data[m].get('complete') for m in M):continue
 baseline_facts=None
 for method in M:
  rows=data[method]['edits'];facts={};seen=set();controls={}
  for row in rows:
   key=(row['fact_index'],row['budget']);assert key not in seen;seen.add(key)
   fact=(row['entity_index'],row['attribute'],row['old_token'],row['new_token'])
   if row['fact_index'] in facts:assert facts[row['fact_index']]==fact
   facts[row['fact_index']]=fact
   assert row['weight_delta_norm']<=row['budget']+1e-5
   pre={name:(v['n'],v['pre_correct']) for name,v in row['controls'].items()}
   if row['fact_index'] in controls:assert controls[row['fact_index']]==pre
   controls[row['fact_index']]=pre
  assert len(facts)==meta['selected_facts']
  if baseline_facts is None:baseline_facts=facts
  else:assert facts==baseline_facts
 s={'candidate_facts':meta['candidate_facts'],'eligible_common':meta['eligible_common'],'selected_facts':meta['selected_facts'],'methods':{}}
 for method in M:
  rows=data[method]['edits'];mm=meta['methods'][method]; t={'train_seconds':mm['train_seconds'],'known_both_forms':mm['known_both_forms'],'canonical_accuracy':mm['canonical_accuracy'],'heldout_accuracy':mm['heldout_accuracy'],'by_budget':{}}
  for budget in sorted({x['budget'] for x in rows}):
   x=[r for r in rows if r['budget']==budget];b={'n':len(x),'success':sum(r['success'] for r in x),'heldout_argmax_new':sum(r['alternate_predicts_new'] for r in x),'success_and_heldout':sum(r['success'] and r['alternate_predicts_new'] for r in x),'mean_steps':mean([r['steps'] for r in x]),'mean_edit_seconds':mean([r['edit_seconds'] for r in x]),'mean_update_norm':mean([r['weight_delta_norm'] for r in x]),'controls':{}}
   for group in G:
    c=[r['controls'][group] for r in x if group in r['controls']];b['controls'][group]={'n':sum(q['n'] for q in c),'pre_correct':sum(q['pre_correct'] for q in c),'preserved':sum(q['preserved'] for q in c),'mean_kl':mean([q['mean_kl'] for q in c])}
    c_success=[r['controls'][group] for r in x if r['success'] and group in r['controls']]
    b['controls'][group]['among_successful_edits']={'n':sum(q['n'] for q in c_success),'pre_correct':sum(q['pre_correct'] for q in c_success),'preserved':sum(q['preserved'] for q in c_success),'mean_kl':mean([q['mean_kl'] for q in c_success])}
   t['by_budget'][str(budget)]=b
  s['methods'][method]=t
 summary['seeds'][str(seed)]=s
out=D/'summary.json';out.write_text(json.dumps(summary,indent=2,allow_nan=False));print('Summarized seeds',', '.join(summary['seeds']))

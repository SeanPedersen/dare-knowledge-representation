"""Summarize measured checkpoints without inventing sub-checkpoint crossings."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path

TARGETS=(5.5, 5.0, 4.75, 4.5)


def interpolate(curve, seconds):
    """Linear interpolation within observed training-time interval only."""
    for left,right in zip(curve,curve[1:]):
        if left['train_seconds'] <= seconds <= right['train_seconds']:
            alpha=(seconds-left['train_seconds'])/(right['train_seconds']-left['train_seconds'])
            return left['val_ce']+alpha*(right['val_ce']-left['val_ce'])
    return None


def summarize(data):
    runs={name:run for name,run in data['runs'].items() if run['curve']}
    common_start=max(run['curve'][0]['train_seconds'] for run in runs.values())
    common_end=min(run['curve'][-1]['train_seconds'] for run in runs.values())
    equal_time = common_end if common_end >= common_start else None
    summary={'thresholds_ce':TARGETS, 'threshold_definition':'first observed checkpoint at or below target; interval censored',
             'common_training_seconds':equal_time, 'methods':{}}
    for name,run in runs.items():
        curve=run['curve']; first,last=curve[0],curve[-1]
        auc=sum((a['val_ce']+b['val_ce'])*.5*(b['tokens']-a['tokens']) for a,b in zip(curve,curve[1:]))
        crossings={}
        for target in TARGETS:
            hit=next((x for x in curve if x['val_ce'] <= target),None)
            crossings[str(target)]={'step':hit['step'],'tokens':hit['tokens'],'seconds':hit['train_seconds']} if hit else None
        best=min(curve,key=lambda x:x['val_ce'])
        summary['methods'][name]={'complete':run.get('complete',False), 'final_step':last['step'], 'final_val_ce':last['val_ce'],
            'best_val_ce':best['val_ce'],'best_step':best['step'], 'final_gap':last['generalization_gap'],
            'training_seconds':last['train_seconds'], 'eval_seconds':last['evaluation_seconds'],
            'tokens_per_second':last['tokens_per_second'],'peak_gpu_bytes':max(x['peak_gpu_bytes'] for x in curve),
            'val_ce_at_common_seconds':interpolate(curve,equal_time) if equal_time is not None else None,
            'best_observed_val_ce_by_common_seconds':min((x['val_ce'] for x in curve if equal_time is not None and x['train_seconds'] <= equal_time),default=None),
            'mean_val_ce_over_observed_tokens':auc/(last['tokens']-first['tokens']) if len(curve)>1 else None,
            'auc_start_tokens':first['tokens'], 'auc_end_tokens':last['tokens'], 'thresholds':crossings}
    return summary


def main():
    p=argparse.ArgumentParser(); p.add_argument('input',type=Path); p.add_argument('--output',type=Path)
    args=p.parse_args(); data=json.loads(args.input.read_text()); output=json.dumps(summarize(data),indent=2,allow_nan=False)
    if args.output: args.output.write_text(output+'\n')
    else: print(output)
if __name__=='__main__': main()

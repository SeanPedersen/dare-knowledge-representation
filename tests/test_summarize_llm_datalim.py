"""Verify comparisons use measured time ranges and sampled checkpoint thresholds."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('datalim_summary', Path(__file__).parents[1] / 'experiments' / 'summarize_llm_datalim.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def checkpoint(step, seconds, ce):
    return dict(step=step, tokens=step*100, val_ce=ce, train_seconds=seconds,
                generalization_gap=1., evaluation_seconds=0., tokens_per_second=100., peak_gpu_bytes=1)


def test_equal_time_and_best_checkpoint_account_for_overfitting():
    data={'runs': {'fast': {'complete': True, 'curve':[checkpoint(1,1,6),checkpoint(2,2,5),checkpoint(3,3,7)]},
                   'slow': {'complete': True, 'curve':[checkpoint(1,2,6),checkpoint(2,4,4)]}}}
    result=module.summarize(data)
    assert result['common_training_seconds']==3
    assert result['methods']['fast']['val_ce_at_common_seconds']==7
    assert result['methods']['fast']['best_observed_val_ce_by_common_seconds']==5
    assert result['methods']['slow']['val_ce_at_common_seconds']==5
    assert result['methods']['slow']['best_observed_val_ce_by_common_seconds']==6
    assert result['methods']['fast']['thresholds']['5.5']['step']==2
    assert module.interpolate(data['runs']['slow']['curve'],1) is None

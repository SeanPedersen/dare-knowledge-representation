"""Do not silently compare incompatible data or overwrite methods."""
import importlib.util, json
from pathlib import Path

spec=importlib.util.spec_from_file_location('merge_llm_datalim',Path(__file__).parents[1]/'experiments'/'merge_llm_datalim.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_merge_checks_data_and_names(tmp_path):
    cfg={'train_tokens':20,'seq_len':4,'batch_size':2,'steps':3,'seed':0,'dim':8,'layers':1,'heads':2,'hidden':16}
    base={'train_sha256':'a','val_sha256':'b','config':cfg,'runs':{'one':{'curve':[]}}}
    left=tmp_path/'left.json'; right=tmp_path/'right.json';left.write_text(json.dumps(base))
    other={**base,'runs':{'two':{'curve':[]}}};right.write_text(json.dumps(other))
    assert set(module.merge([left,right])['runs'])=={'one','two'}
    other['val_sha256']='different';right.write_text(json.dumps(other))
    try: module.merge([left,right])
    except ValueError as exc: assert 'val_sha256' in str(exc)
    else: raise AssertionError('mismatched validation accepted')
    right.write_text(json.dumps(base))
    try: module.merge([left,right])
    except ValueError as exc: assert 'duplicate method' in str(exc)
    else: raise AssertionError('duplicate method silently overwritten')

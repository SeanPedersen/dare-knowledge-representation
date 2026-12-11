"""Protect automatic shutdown from incomplete or corrupt artifact exports."""
import gzip, hashlib, importlib.util, json
from pathlib import Path

spec=importlib.util.spec_from_file_location('collect_llm_results',Path(__file__).parents[1]/'experiments'/'collect_llm_results.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_collector_checks_manifest_and_digests(tmp_path):
    module.RESULTS=tmp_path/'results'; module.METHODS=('dropout',); remote=tmp_path/'remote';remote.mkdir()
    names=[f'analysis_{task}_dropout.json' for task in module.TASKS]
    names += ['exp_llm_datalim_results.json','exp_llm_direct_results.json','exp_llm_dropout_drega_results.json','exp_llm_datalim_split_audit.json']
    combos=('direct_full_dropout','direct_fac_dropout','full_dropout','factorization_dropout','diversity_dropout','relational_dropout')
    contents={'exp_llm_direct_results.json':{'runs':{'direct_fac':{'complete':True}}},
              'exp_llm_dropout_drega_results.json':{'runs':{k:{'complete':True} for k in combos}}}
    files=[]
    for name in names:
        blob=gzip.compress(json.dumps(contents.get(name,{})).encode())
        path=remote/(name+'.gz');path.write_bytes(blob)
        files.append({'name':name,'remote':str(path),'kind':'result','bytes':len(blob),'sha256':hashlib.sha256(blob).hexdigest()})
    def fake_download(src,dst): dst.write_bytes(Path(src).read_bytes());return True
    module.download=fake_download
    module.collect({'postanalysis_failures':[],'files':files})
    assert (module.RESULTS/'kr_export_manifest.json').exists()
    files[0]['sha256']='bad'
    try:module.collect({'postanalysis_failures':[],'files':files})
    except RuntimeError as exc:assert 'Digest mismatch' in str(exc)
    else:raise AssertionError('Corrupt artifact accepted')
    try:module.collect({'postanalysis_failures':['FAILED test'],'files':files})
    except RuntimeError as exc:assert 'Post-analysis failures' in str(exc)
    else:raise AssertionError('Failure accepted')

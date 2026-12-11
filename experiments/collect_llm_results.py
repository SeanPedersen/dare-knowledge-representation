"""Retrieve verified compact Colab outputs and stop an idle completed VM.

The remote export watcher emits gzip files under 50 KB and a manifest after
all queued training and analyses finish. This collector checks every digest,
JSON document and expected method before stopping the session. It deliberately
refuses to stop if any analysis failed or any required artifact is missing.
"""
from __future__ import annotations
import gzip, hashlib, json, os, subprocess, sys, tempfile, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results'
SESSION='kr-l4-dl'
METHODS=('dropout','full','factorization','direct_fac','direct_full_dropout','direct_fac_dropout',
         'full_dropout','factorization_dropout','diversity_dropout','relational_dropout')
TASKS=('validation','residual','splice','relational')


def download(remote,local):
    try:
        p=subprocess.run(['colab','download','-s',SESSION,remote,str(local)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=50)
        return p.returncode==0 and local.exists()
    except (subprocess.TimeoutExpired,OSError):
        return False


def collect(manifest):
    if manifest.get('postanalysis_failures'):
        raise RuntimeError(f"Post-analysis failures require attention: {manifest['postanalysis_failures']}")
    files=manifest['files']
    expected={f'analysis_{task}_{method}.json' for task in TASKS for method in METHODS}
    expected.update(('exp_llm_datalim_results.json','exp_llm_direct_results.json',
                     'exp_llm_dropout_drega_results.json','exp_llm_datalim_split_audit.json'))
    names={x['name'] for x in files if x['kind']=='result'}
    missing=expected-names
    if missing: raise RuntimeError(f'Missing expected results: {sorted(missing)}')
    RESULTS.mkdir(exist_ok=True); (RESULTS/'logs').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='kr-results-') as tmpdir:
        parsed={}
        for item in files:
            if item['bytes']>=50000 or Path(item['name']).name!=item['name']:
                raise RuntimeError(f'Unsafe or oversized artifact: {item}')
            target=Path(tmpdir)/'artifact.gz'
            if target.exists(): target.unlink()
            for attempt in range(3):
                if download(item['remote'],target): break
                time.sleep(5)
            else: raise RuntimeError(f"Failed to download {item['remote']}")
            blob=target.read_bytes()
            if hashlib.sha256(blob).hexdigest()!=item['sha256']: raise RuntimeError(f"Digest mismatch: {item['name']}")
            raw=gzip.decompress(blob)
            if item['kind']=='result': parsed[item['name']]=json.loads(raw)
            destination=RESULTS/('logs' if item['kind']=='log' else '')/item['name']
            staging=destination.with_suffix(destination.suffix+'.tmp');staging.write_bytes(raw);os.replace(staging,destination)
        combo=parsed['exp_llm_dropout_drega_results.json']['runs']
        required=('direct_full_dropout','direct_fac_dropout','full_dropout','factorization_dropout','diversity_dropout','relational_dropout')
        if any(not combo.get(name,{}).get('complete') for name in required): raise RuntimeError('A dropout run is incomplete')
        if not parsed['exp_llm_direct_results.json']['runs']['direct_fac'].get('complete'): raise RuntimeError('Direct factorization incomplete')
        (RESULTS/'kr_export_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('All required artifacts retrieved and verified',flush=True)


def main():
    print('Waiting for Colab post-analysis export; polling no more than once a minute',flush=True)
    while True:
        with tempfile.TemporaryDirectory(prefix='kr-manifest-') as tmpdir:
            path=Path(tmpdir)/'manifest.json'
            if download('/content/kr_exports/manifest.json',path):
                try: manifest=json.loads(path.read_text())
                except (ValueError,OSError): manifest=None
                if manifest is not None: break
        time.sleep(60)
    collect(manifest)
    stop=subprocess.run(['colab','stop','-s',SESSION],capture_output=True,text=True,timeout=60)
    print(stop.stdout+stop.stderr,flush=True)
    if stop.returncode: raise RuntimeError('Colab stop failed')
    sessions=subprocess.run(['colab','sessions'],capture_output=True,text=True,timeout=30)
    print(sessions.stdout+sessions.stderr,flush=True)
    if sessions.returncode or f'[{SESSION}]' in sessions.stdout: raise RuntimeError('Could not confirm session shutdown')
    print('Collector finished; model checkpoints were not archived as requested',flush=True)
if __name__=='__main__':main()

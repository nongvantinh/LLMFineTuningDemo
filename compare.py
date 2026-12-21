"""Audit one or more completed held-out runs; no GPU dependencies."""
import argparse
import hashlib
import json
from pathlib import Path
from dataset import load_split
from metrics import grade, summarize

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT / 'configs/models.json').read_text())

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def audit(run, rows, dataset_manifest):
    run = Path(run)
    m = json.loads((run / 'manifest.json').read_text())
    key = m['args']['model']
    cfg = MODELS[key]
    if m['status'] != 'complete' or m['adapter_reload_verified'] is not True:
        raise ValueError(f'{run}: incomplete or reload not verified')
    if m['model'] != cfg['model'] or m['revision'] != cfg['revision']:
        raise ValueError(f'{run}: model/revision mismatch')
    if m['args']['eval_split'] != 'test' or m['args']['max_steps'] != 100 or m['args']['eval_count'] != 100 or m['dataset'] != dataset_manifest:
        raise ValueError(f'{run}: incompatible evaluation/training configuration')
    for name, digest in m['source_hashes'].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f'{run}: source mismatch: {name}')
    results = {}
    correct = {}
    for phase in ('base','tuned'):
        predictions = json.loads((run / f'{phase}_predictions.json').read_text())
        if [p['id'] for p in predictions] != [r['id'] for r in rows]:
            raise ValueError(f'{run}: {phase} IDs differ from test set')
        if any(p['target'] != r['target'] for p,r in zip(predictions,rows)):
            raise ValueError(f'{run}: {phase} target mismatch')
        grades = [grade(p['prediction'],r['target']) for p,r in zip(predictions,rows)]
        results[phase] = summarize(grades)
        for k,v in results[phase].items():
            if m[phase][k] != v:
                raise ValueError(f'{run}: {phase} metric mismatch {k}')
        results[phase]['mean_latency_s'] = sum(p['latency_s'] for p in predictions)/len(rows)
        correct[phase] = [g['correct'] for g in grades]
    history = json.loads((run/'training_log.json').read_text())
    loss = [{'step':r['step'],'loss':r['loss']} for r in history if 'loss' in r]
    adapter = run/'adapter'/'adapter_model.safetensors'
    return key, {'status':'complete','model':m['model'],'revision':m['revision'],
        'base':results['base'],'tuned':results['tuned'],
        'paired':{'fixed':sum(not a and b for a,b in zip(correct['base'],correct['tuned'])),
                  'regressed':sum(a and not b for a,b in zip(correct['base'],correct['tuned'])),
                  'both_correct':sum(a and b for a,b in zip(correct['base'],correct['tuned'])),
                  'both_wrong':sum(not a and not b for a,b in zip(correct['base'],correct['tuned']))},
        'gpu':m['gpu'],'dtype':m['dtype'],'trainable_parameters':m['trainable_parameters'],
        'training_seconds':m['training_seconds'],'peak_gpu_bytes':m['training_peak_gpu_bytes'],
        'mean_training_loss':m['train_metrics']['train_loss'],'loss_history':loss,
        'adapter_bytes':adapter.stat().st_size,'adapter_sha256':sha(adapter),
        'manifest_sha256':sha(run/'manifest.json'),'adapter_reload_verified':True}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', nargs='+',type=Path)
    p.add_argument('--data',type=Path,default=ROOT/'data')
    p.add_argument('--output',type=Path,default=ROOT/'results/comparison.json')
    a=p.parse_args()
    rows=load_split(a.data,'test')
    if len(rows)!=100: raise ValueError('Expected 100 test examples')
    dataset=json.loads((a.data/'manifest.json').read_text())
    results={k:{'status':'pending','model':v['model'],'revision':v['revision']} for k,v in MODELS.items()}
    for run in a.runs:
        k, value=audit(run,rows,dataset)
        if results[k]['status']!='pending': raise ValueError(f'Duplicate model: {k}')
        results[k]=value
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps({'dataset':dataset,'models':results},indent=2)+'\n')
    print(json.dumps({k:{'status':v['status'],'base':v.get('base'),'tuned':v.get('tuned')} for k,v in results.items()},indent=2))

if __name__=='__main__':
    main()

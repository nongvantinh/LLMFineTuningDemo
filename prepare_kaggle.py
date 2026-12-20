"""Build a private GPU notebook for Kaggle CLI push; never launch it."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from make_notebook import build, MODELS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--username',required=True)
    p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--mode',choices=['smoke','validation','full'],default='smoke')
    p.add_argument('--output',type=Path,default=Path('generated'))
    a=p.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',a.username):
        p.error('Invalid Kaggle username')
    slug=f'llm-{a.model}-{a.mode}'
    out=a.output/slug
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}; use a new output root')
    out.mkdir(parents=True)
    name=slug+'.ipynb'
    steps,count=(5,10) if a.mode=='smoke' else (100,100)
    split='test' if a.mode=='full' else 'validation'
    nb=build(a.model,steps,count,eval_split=split,run_suffix='-'+a.mode)
    path=out/name
    path.write_text(json.dumps(nb,indent=1)+'\n')
    meta={'id':f'{a.username}/{slug}','title':f'LLM {a.model} {a.mode}',
          'code_file':name,'language':'python','kernel_type':'notebook',
          'is_private':True,'enable_gpu':True,'enable_tpu':False,
          'enable_internet':True,'machine_shape':'NvidiaTeslaT4',
          'dataset_sources':[],'competition_sources':[],'kernel_sources':[],'model_sources':[]}
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    record={'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'notebook_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'model':a.model,'model_revision':MODELS[a.model]['revision'],'steps':steps,'eval_count':count,'eval_split':split,'mode':a.mode,
            'kernel_id':meta['id'],'machine_shape':meta['machine_shape']}
    (out/'experiment.json').write_text(json.dumps(record,indent=2)+'\n')
    print(out)
    print(json.dumps(record,indent=2))

if __name__=='__main__':
    main()

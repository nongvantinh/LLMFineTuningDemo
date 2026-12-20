"""Generate self-contained student notebooks from one source of truth."""
import argparse
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
FILES=('dataset.py','metrics.py','train.py','requirements.txt','configs/models.json')
MODELS=json.loads((ROOT/'configs/models.json').read_text())

def build(model='qwen', steps=5, eval_count=10, eval_split=None, run_suffix=None):
    if model not in MODELS or steps<1 or eval_count<1:
        raise ValueError('Invalid run configuration')
    cells=[]
    def cell(kind, s):
        d={'cell_type':kind,'id':f'cell-{len(cells)}','metadata':{},'source':s.splitlines(keepends=True)}
        if kind=='code':
            compile(s,'<notebook>','exec')
            d.update(execution_count=None,outputs=[])
        cells.append(d)
    cell('markdown','# Four-model QLoRA demo\nSelect GPU and enable Internet for public model downloads. Use your own Kaggle account. Smoke test uses validation, full run uses held-out test. No competition submission.\n')
    split = eval_split or ('validation' if steps < 100 else 'test')
    suffix = run_suffix or ('-smoke' if steps < 100 else '-full')
    if split not in ('validation', 'test'):
        raise ValueError('Invalid eval split')
    cell('code',f"MODEL = {model!r} # qwen | phi | smollm | granite\nMAX_STEPS = {steps}\nEVAL_COUNT = {eval_count}\nEVAL_SPLIT = {split!r}\nRUN_DIR = '/kaggle/working/runs/' + MODEL + {suffix!r}\n")
    cell('code','from pathlib import Path\nimport subprocess, sys, os\nroot = Path("/kaggle/working/llm-demo")\nroot.mkdir(parents=True, exist_ok=True)\nfiles = '+repr({f:(ROOT/f).read_text() for f in FILES})+'\nfor name, body in files.items():\n    p = root / name\n    p.parent.mkdir(parents=True, exist_ok=True)\n    p.write_text(body)\nsubprocess.run([sys.executable, "-m", "pip", "install", "-r", str(root / "requirements.txt")], check=True)\n')
    cell('code','env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")\nsubprocess.run([sys.executable, str(root / "train.py"), "--model", MODEL, "--data", str(root / "data"), "--run-dir", RUN_DIR, "--max-steps", str(MAX_STEPS), "--eval-count", str(EVAL_COUNT), "--eval-split", EVAL_SPLIT], env=env, check=True)\n')
    cell('code','import json\nprint(json.dumps(json.loads((Path(RUN_DIR) / "manifest.json").read_text()), indent=2))\n')
    return {'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=MODELS,default='qwen')
    p.add_argument('--max-steps',type=int,default=5)
    p.add_argument('--eval-count',type=int,default=10)
    p.add_argument('--output',type=Path,default=ROOT/'fine_tuning_demo.ipynb')
    a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(build(a.model,a.max_steps,a.eval_count),indent=1)+'\n')

if __name__=='__main__':
    main()

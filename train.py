"""Shared one-GPU QLoRA pipeline with reproducible before/after evaluation."""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import time
from pathlib import Path

from dataset import generate, load_split
from metrics import grade, summarize

ROOT = Path(__file__).resolve().parent
CONFIGS = json.loads((ROOT / 'configs/models.json').read_text())

def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + '\n')
    tmp.replace(path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, choices=CONFIGS)
    p.add_argument('--data', default='data')
    p.add_argument('--run-dir', required=True)
    p.add_argument('--revision', default=None, help='Override pinned model revision explicitly')
    p.add_argument('--max-steps', type=int, default=100)
    p.add_argument('--eval-count', type=int, default=100)
    p.add_argument('--eval-split', choices=['validation','test'], default='test')
    p.add_argument('--resume', default=None)
    args = p.parse_args()
    if args.max_steps < 1 or args.eval_count < 1:
        p.error('Step and evaluation counts must be positive')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from huggingface_hub import HfApi
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one CUDA GPU required; set CUDA_VISIBLE_DEVICES=0 before launch')
    set_seed(42)
    out = Path(args.run_dir)
    if out.exists() and not args.resume:
        raise FileExistsError(f'Choose a fresh run directory: {out}')
    prior = json.loads((out/'manifest.json').read_text()) if args.resume else None
    out.mkdir(parents=True, exist_ok=True)
    model_id = CONFIGS[args.model]['model']
    data = Path(args.data)
    if not (data/'manifest.json').exists():
        generate(data)
    train_rows = load_split(data, 'train')
    val_rows = load_split(data, 'validation')
    eval_rows = load_split(data, args.eval_split)[:args.eval_count]
    revision = HfApi().model_info(model_id, revision=args.revision or CONFIGS[args.model]['revision']).sha
    if not revision:
        raise RuntimeError('Cannot resolve immutable model revision')
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported() else torch.float16
    manifest = {'model': model_id, 'revision': revision, 'config': CONFIGS[args.model],
                'args': vars(args), 'dataset': json.loads((data/'manifest.json').read_text()),
                'gpu': torch.cuda.get_device_name(0), 'gpu_bytes': torch.cuda.get_device_properties(0).total_memory,
                'dtype': str(dtype), 'versions': {k: importlib.metadata.version(k) for k in ('torch','transformers','peft','accelerate','bitsandbytes','huggingface-hub')},
                'source_hashes': {f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ('train.py','dataset.py','metrics.py','configs/models.json','requirements.txt')},
                'status': 'started'}
    if prior:
        for key in ('model','revision','dataset','source_hashes','versions'):
            if prior[key] != manifest[key]:
                raise ValueError('Resume provenance mismatch: '+key)
        for key in ('max_steps','eval_count','eval_split'):
            if prior['args'][key] != getattr(args,key):
                raise ValueError('Resume configuration mismatch: '+key)
        if not Path(args.resume).resolve().is_relative_to((out/'checkpoints').resolve()):
            raise ValueError('Resume must use a checkpoint from this run')
    write_json(out/'manifest.json', manifest)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    if tokenizer.eos_token_id is None:
        raise RuntimeError('Tokenizer EOS required')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    def load_base():
        return AutoModelForCausalLM.from_pretrained(model_id, revision=revision, trust_remote_code=False,
            quantization_config=quant, torch_dtype=dtype, device_map={'':0}, attn_implementation='eager')
    model = load_base()
    def prompt_ids(row):
        return tokenizer.apply_chat_template([{'role':'user','content':row['prompt']}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False, return_dict=False)
    def evaluate(tag, current, rows):
        current.eval()
        predictions = []
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with torch.inference_mode():
            for row in rows:
                ids = torch.tensor([prompt_ids(row)], device='cuda')
                mask = torch.ones_like(ids)
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = current.generate(input_ids=ids, attention_mask=mask, max_new_tokens=96,
                    do_sample=False, pad_token_id=tokenizer.pad_token_id, use_cache=True)
                torch.cuda.synchronize()
                text = tokenizer.decode(result[0,ids.shape[1]:], skip_special_tokens=True)
                predictions.append({'id':row['id'],'target':row['target'],'prediction':text,
                    'latency_s':time.perf_counter()-start, **grade(text,row['target'])})
        write_json(out/f'{tag}_predictions.json', predictions)
        return {**summarize(predictions),'wall_s':time.perf_counter()-started,
                'peak_gpu_bytes':torch.cuda.max_memory_allocated()}
    baseline = evaluate('base', model, eval_rows)
    write_json(out/'base_metrics.json', baseline)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=8,lora_alpha=16,lora_dropout=0.05,
                           target_modules='all-linear',bias='none',task_type='CAUSAL_LM'))
    model.config.use_cache = False
    model.print_trainable_parameters()
    manifest['trainable_parameters'] = sum(x.numel() for x in model.parameters() if x.requires_grad)
    class Rows(torch.utils.data.Dataset):
        def __init__(self, rows): self.rows = rows
        def __len__(self): return len(self.rows)
        def __getitem__(self, i):
            row = self.rows[i]
            prefix = prompt_ids(row)
            completion = tokenizer.encode(json.dumps(row['target'],separators=(',',':')),add_special_tokens=False)+[tokenizer.eos_token_id]
            ids = prefix + completion
            if len(ids)>1024:
                raise ValueError('Example exceeds 1024 tokens')
            return {'input_ids':ids,'labels':[-100]*len(prefix)+completion}
    def collate(batch):
        n=max(len(x['input_ids']) for x in batch)
        return {k:torch.tensor(v,dtype=torch.long) for k,v in {
            'input_ids':[x['input_ids']+[tokenizer.pad_token_id]*(n-len(x['input_ids'])) for x in batch],
            'attention_mask':[[1]*len(x['input_ids'])+[0]*(n-len(x['input_ids'])) for x in batch],
            'labels':[x['labels']+[-100]*(n-len(x['labels'])) for x in batch]}.items()}
    training=TrainingArguments(output_dir=str(out/'checkpoints'),max_steps=args.max_steps,
        per_device_train_batch_size=1,per_device_eval_batch_size=1,gradient_accumulation_steps=8,
        learning_rate=2e-4,logging_steps=5,eval_strategy='steps',eval_steps=25,save_steps=25,
        save_total_limit=2,gradient_checkpointing=True,fp16=dtype==torch.float16,bf16=dtype==torch.bfloat16,
        optim='paged_adamw_8bit',report_to='none',seed=42,remove_unused_columns=False,dataloader_num_workers=0)
    trainer=Trainer(model=model,args=training,train_dataset=Rows(train_rows),eval_dataset=Rows(val_rows),data_collator=collate)
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    result=trainer.train(resume_from_checkpoint=args.resume)
    train_seconds=time.perf_counter()-start
    train_peak=torch.cuda.max_memory_allocated()
    if not math.isfinite(result.training_loss):
        raise RuntimeError('Non-finite training loss')
    model.save_pretrained(out/'adapter',safe_serialization=True)
    tokenizer.save_pretrained(out/'adapter')
    write_json(out/'training_log.json',trainer.state.log_history)
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    restored=PeftModel.from_pretrained(load_base(),out/'adapter',is_trainable=False)
    tuned=evaluate('tuned',restored,eval_rows)
    write_json(out/'tuned_metrics.json',tuned)
    manifest.update(status='complete',adapter_reload_verified=True,training_seconds=train_seconds,
        training_peak_gpu_bytes=train_peak,train_metrics=result.metrics,base=baseline,tuned=tuned,
        accuracy_delta=tuned['correct']-baseline['correct'])
    write_json(out/'manifest.json',manifest)
    print(json.dumps(manifest,indent=2,default=str))

if __name__=='__main__':
    main()

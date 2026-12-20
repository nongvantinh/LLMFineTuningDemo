# Measured results: Qwen and Phi QLoRA fine-tuning

Execution date: 2026-12-20 (UTC). All runs on Kaggle Tesla T4 (15,360 MiB class, one visible GPU), private notebooks, source commit 560f4a3 (validation mode) on top of f56635d. Smoke notebooks were prepared at f56635d; validation and full notebooks at 560f4a3. No configuration was tuned against held-out test results: configuration qualification used the validation split, and the full runs used the identical configuration with the held-out test split.

## Methodology

- Shared pipeline for all four models (Qwen, Phi, SmolLM, Granite): one dataset, one training script, one evaluation protocol. This document covers only the two assigned models, Qwen3-4B-Instruct-2507 and Phi-4-mini-instruct; SmolLM and Granite are trained independently by the classmate.
- Task: constrained autonomous-agent task selection, synthetic rule-based dataset, seed 42. Splits: train 600, validation 100, held-out test 100.
- Dataset SHA-256: train 9d3e1ce5c852ea7fac8ac424ec6853970ac138e20c4f1728be12b23f6482c88a; validation add99d373a71f19837cd20f57b3c4d38ed2ae1bd6ab0dd950ff66214c1d749d7; test 00217eb19cfceed4b06a11058b480d20a5d0cd89e860d91aa1050dab1a1ae170.
- QLoRA: 4-bit NF4 double quantization, frozen base, LoRA rank 8, alpha 16, dropout 0.05, all-linear target modules, completion-only masked loss, 1024-token limit, batch size 1, gradient accumulation 8, learning rate 2e-4, FP16 on T4.
- Evaluation: greedy decoding, identical examples before and after, strict JSON validity, schema validity, exact decision accuracy, wall time and peak allocated GPU memory. Saved adapter is reloaded on a fresh quantized base and verified before tuned evaluation in every run (adapter_reload_verified).
- Model revisions (pinned): Qwen/Qwen3-4B-Instruct-2507 cdbee75f17c01a7cc42f958dc650907174af0554 (Apache-2.0); microsoft/Phi-4-mini-instruct cfbefacb99257ffa30c83adab238a50856ac3083 (MIT).
- Library versions in every manifest: torch 2.11.0+cu130, transformers 4.57.1, peft 0.17.1, accelerate 1.10.1, bitsandbytes 0.48.1, huggingface-hub 0.36.2.
- Source hashes in every manifest: train.py 985cede8d099a7a8673dac5689a26db1e2f982549546c775e2b00ad509e6fa5d; dataset.py 1f03f59df4f4d4362130796e34ada73092b1cba3e25205a0fd4e72269b29fcca; metrics.py 706ca2d31f0ffc8ce895871052fe582176b479170b8d64bd3a03f21eaf2b36a3; configs/models.json 569f96e08a6cf5fa768a8227f7a1d8df075a4947936d335f0496cbb726f6ca34.

## Results summary

| Model | Run | Notebook | Steps | Eval split/n | Base acc | Tuned acc | Base JSON/schema | Tuned JSON/schema |
|---|---|---|---:|---|---:|---:|---|---|
| Qwen/Qwen3-4B-Instruct-2507 | smoke | vntnhnng/llm-qwen-smoke/1 | 5 | validation/10 | 50% | 40% | 100%/100% | 100%/100% |
| microsoft/Phi-4-mini-instruct | smoke | vntnhnng/llm-phi-smoke/1 | 5 | validation/10 | 0% | 30% | 0%/0% | 100%/100% |
| Qwen/Qwen3-4B-Instruct-2507 | validation | vntnhnng/llm-qwen-validation/1 | 100 | validation/100 | 38% | 93% | 100%/100% | 100%/100% |
| microsoft/Phi-4-mini-instruct | validation | vntnhnng/llm-phi-validation/1 | 100 | validation/100 | 0% | 91% | 0%/0% | 100%/100% |
| Qwen/Qwen3-4B-Instruct-2507 | full | vntnhnng/llm-qwen-full/1 | 100 | test/100 | 47% | 98% | 100%/100% | 100%/100% |
| microsoft/Phi-4-mini-instruct | full | vntnhnng/llm-phi-full/1 | 100 | test/100 | 0% | 97% | 0%/0% | 100%/100% |

Smoke runs (5 steps, 10 validation examples) are infrastructure qualification only and are not meaningful performance comparisons. Validation runs (100 steps, 100 validation examples) qualified the configuration. Full runs (100 steps, 100 held-out test examples) are the final before/after measurement.

## Per-run measurements

### qwen smoke: vntnhnng/llm-qwen-smoke/1

- Status complete; adapter reload verified: True; GPU Tesla T4; dtype torch.float16; trainable parameters 16,515,072.
- Training: 33.8 s, peak allocated training GPU memory 4.62 GiB, final train loss 0.3303, epoch 0.0667.
- Base eval: n=10, accuracy 50%, JSON 100%, schema 100%, wall 21.9 s (2.19 s/example), peak 2.59 GiB.
- Tuned eval: n=10, accuracy 40%, JSON 100%, schema 100%, wall 26.3 s (2.63 s/example), peak 4.11 GiB.
- Accuracy delta -0.10.
- Loss history (step, loss): [(5, 0.3303)].
- Adapter: 66,126,768 bytes, SHA-256 8f68b75cc634d4894dc2f88f7f71789a5b3c01128655b81847786657f2bf3672. Manifest SHA-256 c713ed841340b804987a898b8103cf4fcc44409cbcaf8ab97e484ddbf50b9905.
- Checkpoints preserved: checkpoint-5. Artifacts: artifacts/llm-qwen-smoke-v1/runs/qwen-smoke/ (manifest, training_log, base/tuned metrics and predictions, adapter with tokenizer files, checkpoints).

### phi smoke: vntnhnng/llm-phi-smoke/1

- Status complete; adapter reload verified: True; GPU Tesla T4; dtype torch.float16; trainable parameters 11,534,336.
- Training: 23.4 s, peak allocated training GPU memory 5.69 GiB, final train loss 0.5207, epoch 0.0667.
- Base eval: n=10, accuracy 0%, JSON 0%, schema 0%, wall 13.0 s (1.30 s/example), peak 2.84 GiB.
- Tuned eval: n=10, accuracy 30%, JSON 100%, schema 100%, wall 13.1 s (1.31 s/example), peak 5.18 GiB.
- Accuracy delta +0.30.
- Loss history (step, loss): [(5, 0.5207)].
- Adapter: 46,171,456 bytes, SHA-256 d939d9968842f0e6921f0848421dd3687287bdabdc0c87960fd375e1b802cf77. Manifest SHA-256 cc36bf1008b88543b8638c26829cf303e30294c53c807eadde7939ed8eccd9f2.
- Checkpoints preserved: checkpoint-5. Artifacts: artifacts/llm-phi-smoke-v1/runs/phi-smoke/ (manifest, training_log, base/tuned metrics and predictions, adapter with tokenizer files, checkpoints).

### qwen validation: vntnhnng/llm-qwen-validation/1

- Status complete; adapter reload verified: True; GPU Tesla T4; dtype torch.float16; trainable parameters 16,515,072.
- Training: 754.2 s, peak allocated training GPU memory 4.64 GiB, final train loss 0.0396, epoch 1.3333.
- Base eval: n=100, accuracy 38%, JSON 100%, schema 100%, wall 200.2 s (2.00 s/example), peak 2.59 GiB.
- Tuned eval: n=100, accuracy 93%, JSON 100%, schema 100%, wall 287.2 s (2.87 s/example), peak 4.11 GiB.
- Accuracy delta +0.55.
- Loss history (step, loss): [(5, 0.3348), (10, 0.0899), (15, 0.0361), (20, 0.0413), (25, 0.0381), (30, 0.0318), (35, 0.0414), (40, 0.0209), (45, 0.028), (50, 0.0119), (55, 0.0262), (60, 0.017), (65, 0.0162), (70, 0.0188), (75, 0.008), (80, 0.0063), (85, 0.0086), (90, 0.0076), (95, 0.0048), (100, 0.004)].
- Adapter: 66,126,768 bytes, SHA-256 52770c9d486e555b5f57a03ddbc14ed1db5112fbd86351fba094ae09f50ebf89. Manifest SHA-256 22363ed9771bd8d36187968ed0f364b12935b76b967c8254487ea16c757708ed.
- Checkpoints preserved: checkpoint-100, checkpoint-75. Artifacts: artifacts/llm-qwen-validation-v1/runs/qwen-validation/ (manifest, training_log, base/tuned metrics and predictions, adapter with tokenizer files, checkpoints).

### phi validation: vntnhnng/llm-phi-validation/1

- Status complete; adapter reload verified: True; GPU Tesla T4; dtype torch.float16; trainable parameters 11,534,336.
- Training: 573.1 s, peak allocated training GPU memory 5.72 GiB, final train loss 0.0582, epoch 1.3333.
- Base eval: n=100, accuracy 0%, JSON 0%, schema 0%, wall 234.6 s (2.35 s/example), peak 2.84 GiB.
- Tuned eval: n=100, accuracy 91%, JSON 100%, schema 100%, wall 145.0 s (1.45 s/example), peak 5.18 GiB.
- Accuracy delta +0.91.
- Loss history (step, loss): [(5, 0.5107), (10, 0.1089), (15, 0.0621), (20, 0.0488), (25, 0.0515), (30, 0.0394), (35, 0.0556), (40, 0.04), (45, 0.05), (50, 0.025), (55, 0.0257), (60, 0.0298), (65, 0.0301), (70, 0.0223), (75, 0.0129), (80, 0.0086), (85, 0.0127), (90, 0.0094), (95, 0.0071), (100, 0.0134)].
- Adapter: 46,171,456 bytes, SHA-256 f86f14832cfc5bcdcdcdbdb25b412bb83dd82ee4bb9f9c5ee0d079e74634b966. Manifest SHA-256 92d8e896e7cc1d428eb6ecadd6e66062ef90130541b9e3a0cd1823325ac41d79.
- Checkpoints preserved: checkpoint-100, checkpoint-75. Artifacts: artifacts/llm-phi-validation-v1/runs/phi-validation/ (manifest, training_log, base/tuned metrics and predictions, adapter with tokenizer files, checkpoints).

### qwen full: vntnhnng/llm-qwen-full/1

- Status complete; adapter reload verified: True; GPU Tesla T4; dtype torch.float16; trainable parameters 16,515,072.
- Training: 828.7 s, peak allocated training GPU memory 4.64 GiB, final train loss 0.0396, epoch 1.3333.
- Base eval: n=100, accuracy 47%, JSON 100%, schema 100%, wall 211.4 s (2.11 s/example), peak 2.59 GiB.
- Tuned eval: n=100, accuracy 98%, JSON 100%, schema 100%, wall 297.8 s (2.98 s/example), peak 4.11 GiB.
- Accuracy delta +0.51.
- Loss history (step, loss): [(5, 0.3348), (10, 0.0899), (15, 0.0361), (20, 0.0413), (25, 0.0381), (30, 0.0318), (35, 0.0414), (40, 0.0209), (45, 0.028), (50, 0.0119), (55, 0.0262), (60, 0.017), (65, 0.0162), (70, 0.0188), (75, 0.008), (80, 0.0063), (85, 0.0086), (90, 0.0076), (95, 0.0048), (100, 0.004)].
- Adapter: 66,126,768 bytes, SHA-256 52770c9d486e555b5f57a03ddbc14ed1db5112fbd86351fba094ae09f50ebf89. Manifest SHA-256 66241368f80997d5f341e39af0f72da53376a589a89a7a4518cda73657cdfa37.
- Checkpoints preserved: checkpoint-100, checkpoint-75. Artifacts: artifacts/llm-qwen-full-v1/runs/qwen-full/ (manifest, training_log, base/tuned metrics and predictions, adapter with tokenizer files, checkpoints).

### phi full: vntnhnng/llm-phi-full/1

- Status complete; adapter reload verified: True; GPU Tesla T4; dtype torch.float16; trainable parameters 11,534,336.
- Training: 579.5 s, peak allocated training GPU memory 5.72 GiB, final train loss 0.0582, epoch 1.3333.
- Base eval: n=100, accuracy 0%, JSON 0%, schema 0%, wall 246.8 s (2.47 s/example), peak 2.84 GiB.
- Tuned eval: n=100, accuracy 97%, JSON 100%, schema 100%, wall 148.8 s (1.49 s/example), peak 5.18 GiB.
- Accuracy delta +0.97.
- Loss history (step, loss): [(5, 0.5107), (10, 0.1089), (15, 0.0621), (20, 0.0488), (25, 0.0515), (30, 0.0394), (35, 0.0556), (40, 0.04), (45, 0.05), (50, 0.025), (55, 0.0257), (60, 0.0298), (65, 0.0301), (70, 0.0223), (75, 0.0129), (80, 0.0086), (85, 0.0127), (90, 0.0094), (95, 0.0071), (100, 0.0134)].
- Adapter: 46,171,456 bytes, SHA-256 f86f14832cfc5bcdcdcdbdb25b412bb83dd82ee4bb9f9c5ee0d079e74634b966. Manifest SHA-256 076dbb8503fb2848644e9f752c1676aaaaaa635f580b49e05c1ff5ee2133e8b1.
- Checkpoints preserved: checkpoint-100, checkpoint-75. Artifacts: artifacts/llm-phi-full-v1/runs/phi-full/ (manifest, training_log, base/tuned metrics and predictions, adapter with tokenizer files, checkpoints).

## Interpretation and limitations

- Validation qualification: Qwen improved 38% to 93% and Phi 0% to 91% on 100 validation examples, with 100% JSON/schema validity after tuning in both cases. The configuration was therefore accepted unchanged for the full runs; no alternative configuration was needed and no test-set tuning occurred.
- Held-out test: Qwen and Phi full-run results are in the table above. Phi base model produced 0% valid JSON under the shared prompt/protocol, so its improvement combines format acquisition and decision accuracy; Qwen base already produced valid JSON, so its improvement is decision accuracy.
- The dataset is synthetic and rule-based with a transparent deterministic oracle. High tuned accuracy shows the adapters learned this task distribution and output contract; it is not evidence of general intelligence, gaming performance, or transfer to other tasks without independent validation.
- Identical training losses between validation and full runs for the same model are expected: training data, seed and configuration are identical; only the evaluation split differs, so the exported adapters are byte-identical between validation and full runs (same adapter SHA-256).
- Peak memory figures are peak allocated GPU memory reported by the training/evaluation code, not total device utilization. Wall times include generation for the stated number of examples on a shared Kaggle T4 and are not isolated latency benchmarks.
- Failures and recoveries: the first Phi smoke push was rejected by Kaggle's maximum of 2 concurrent batch GPU sessions while two competition notebooks were queued; it was pushed unchanged once a slot freed, with no duplicate. No training run failed; all six notebooks completed with status complete and adapter reload verified.
- GPU quota: 0.53h used / 29.47h remaining before academic execution; 2.26h used / 27.74h remaining after the full runs (shared with the competition project), refresh 2026-12-26T00:00:00+00:00.
- Large artifacts (adapters, checkpoints, predictions) are preserved under artifacts/ on the Ubuntu 24.04 host and are gitignored; this document records their hashes and locations for verification.


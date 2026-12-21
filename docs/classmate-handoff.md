# Classmate handoff: SmolLM3 and Granite

Qwen3-4B and Phi-4-mini are complete. The measured comparison is in [comparison.md](comparison.md); SmolLM and Granite are pending, not estimated.

## Run in Kaggle (separate account, free T4 GPU)

For each model use the exact three notebooks from the shared repository, in this order:

| Phase | SmolLM3-3B | Granite-3.3-2B-Instruct | Steps / evaluation |
| --- | --- | --- | --- |
| Smoke | [Notebook](../notebooks/smollm.ipynb) | [Notebook](../notebooks/granite.ipynb) | 5 / validation 10 |
| Qualification | [Notebook](../notebooks/smollm-validation.ipynb) | [Notebook](../notebooks/granite-validation.ipynb) | 100 / validation 100 |
| Final | [Notebook](../notebooks/smollm-full.ipynb) | [Notebook](../notebooks/granite-full.ipynb) | 100 / test 100 |

Download each notebook, import into a private Kaggle notebook, select GPU T4 and enable Internet. Run all cells and save a version. Each run uses a single visible GPU. Use a fresh execution for each phase.

Smoke qualifies execution and adapter reload, not quality. Validation qualifies the shared configuration; report unexpected results or failures before changing it. Do not tune against held-out test results. Do not change the shared source, dataset, pinned model revision, decoding or metric rules independently.

## Return evidence for each model

Download the complete runs directory for every phase, preserving manifest.json, base_metrics.json, tuned_metrics.json, base_predictions.json, tuned_predictions.json, training_log.json, adapter/ (including adapter_config.json, adapter_model.safetensors, tokenizer), checkpoints/ and Kaggle logs. Include the notebook owner/slug/version, source commit, GPU type and any failures. Send the archives privately; do not commit weights or credentials to the public repository. Report all runs, including unfavorable results.

We will independently check dataset/source hashes, model revision, exact test IDs, raw predictions, metrics and adapter SHA-256 with compare.py before adding results to the report and slides.

Expected shared configuration: rank 8, alpha 16, dropout 0.05, NF4 double quantization, all-linear modules, 1024 tokens, batch 1, accumulation 8, 2e-4 learning rate, seed 42. All held-out runs use the same 100 examples. A lower accuracy is a valid research result.

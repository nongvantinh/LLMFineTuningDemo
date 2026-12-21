# Comparative LLM fine-tuning using QLoRA

Coursework: four distinct instruction models, one dataset, one training pipeline, one evaluation protocol, two students. The task is constrained agent task selection. This is a narrow synthetic diagnostic, not evidence of general intelligence or gaming performance.

## Start here (your own Kaggle account)

| Owner | Model | Notebook |
|---|---|---|
| Student 1 | Qwen3-4B-Instruct-2507 | [Qwen](notebooks/qwen.ipynb) |
| Student 1 | Phi-4-mini-instruct | [Phi](notebooks/phi.ipynb) |
| Student 2 | SmolLM3-3B | [SmolLM](notebooks/smollm.ipynb) |
| Student 2 | Granite-3.3-2B-Instruct | [Granite](notebooks/granite.ipynb) |

**Start with the [classmate handoff](docs/classmate-handoff.md)** for the three exact notebook phases and evidence checklist.

Current results: Qwen 47% to 98%; Phi 0% to 97% on 100 held-out examples. See the [interim comparative report](docs/comparison.md), [machine-readable results](results/comparison.json), and [full measured run records](docs/measured-results.md). SmolLM and Granite are pending.

Run smoke (5 steps, validation/10), then qualification (100 steps, validation/100), then final (100 steps, test/100) in fresh private Kaggle executions with T4 and Internet. Never tune on the test split. Share the complete run artifacts privately, not in Git.

Notebooks are generated from train.py, dataset.py, metrics.py and configs/models.json, not independently maintained. Regenerate after changes: python make_notebook.py, then for each model run python make_notebook.py --model MODEL --output notebooks/MODEL.ipynb.

## Local development

Ubuntu 24.04 is a lightweight development and authenticated Kaggle CLI host. Do not install GPU training dependencies or train there.

    uv sync --locked
    uv run --locked python -m unittest discover -s tests -v
    uv run --locked python dataset.py --output data
    uv run --locked kaggle quota

On a dedicated CUDA host with CUDA-enabled PyTorch >=2.6:

    python -m pip install -r requirements.txt
    CUDA_VISIBLE_DEVICES=0 python train.py --model smollm --run-dir runs/smollm-smoke --max-steps 5 --eval-count 10 --eval-split validation
    CUDA_VISIBLE_DEVICES=0 python train.py --model smollm --run-dir runs/smollm-full --max-steps 100 --eval-count 100 --eval-split test

Resume only from the original run's checkpoint and configuration. Pass --revision with the immutable model commit from the manifest.

## Methodology

- 600 train, 100 validation, 100 held-out test examples; seed 42; SHA-256 integrity checks; transparent deterministic oracle.
- QLoRA: 4-bit NF4 double quantization, frozen base, rank 8, alpha 16, dropout 0.05, all-linear modules, completion-only masked loss, 1024-token limit, batch size 1, gradient accumulation 8, learning rate 2e-4; FP16 on T4, BF16 when supported.
- Resolve model to an immutable Hugging Face revision. Record GPU, data/source hashes and package versions.
- Greedy before/after evaluation on identical examples; strict JSON, schema, exact decision accuracy, latency and peak allocated GPU memory. Reload saved adapter on a fresh quantized base before final evaluation.
- Preserve real training loss, checkpoints and predictions. Allocated GPU memory is not total utilization. No fabricated results.

See configs/models.json and the model cards for applicable licenses. Review before distributing adapters. No personal, employer, or competition data is included. The GitHub repository is public; never commit credentials or private data.

## Presentation

**Interim coursework deliverables:** [PowerPoint (44 slides)](docs/deliverables/LLM_Fine_Tuning_Comparison_Interim.pptx) and [Word report](docs/deliverables/LLM_Fine_Tuning_Comparison_Report_Interim.docx). Qwen and Phi results are measured; SmolLM and Granite remain pending.

The editable generation sources and pinned npm dependencies are in [tools/presentation](tools/presentation). Rebuild from the repository root with:

    npm ci --prefix tools/presentation
    node tools/presentation/build.js
    uv run --no-project --with python-docx==1.2.0 python tools/presentation/report.py

See [44-slide plan](docs/slide-plan.md). Final slides use actual runs from all four models. Local tests and notebook validation do not prove GPU compatibility: each assigned model must first complete its smoke test.

## Optional Kaggle CLI workflow

The default model revisions in configs/models.json are pinned to verified public Hugging Face commits. Use the same source revision for all four experiments.

For the authenticated remote-execution host, prepare a notebook without launching it:

    uv run --locked python prepare_kaggle.py --username YOUR_KAGGLE_USERNAME --model qwen --mode smoke
    uv run --locked kaggle quota
    uv run --locked kaggle kernels push -p generated/llm-qwen-smoke

Pushing consumes your free GPU quota. Do not repeat a push when the outcome is uncertain; reconcile remote notebook status first. Record the returned version and use owner/slug/version for status, logs and output retrieval. No competition is attached or submitted.

# Comparative LLM fine-tuning: interim results

**Status (21 December 2026):** two of four models completed and independently audited. SmolLM3 and Granite remain pending. This is not yet the final four-model ranking.

## Research question and design

Can a small QLoRA adapter improve exact, machine-readable task selection under resource constraints? Four instruction-tuned model families share a deterministic synthetic dataset, supervised completion-only objective, training configuration and greedy evaluation. The oracle selects the highest-priority unblocked affordable task, breaking ties by lower energy cost then lexical ID; WAIT when none is feasible.

Dataset: seed 42, 600 training, 100 validation and 100 held-out test examples. The final test SHA-256 is 00217eb19cfceed4b06a11058b480d20a5d0cd89e860d91aa1050dab1a1ae170. Configuration qualification uses validation only. The 100-step final runs are independent fresh trainings under the unchanged configuration. See [measured results](measured-results.md) for full provenance, six run records and loss histories.

## Held-out test: 100 examples per model

| Model | Baseline | Tuned | Gain | JSON base/tuned | Status |
| --- | ---: | ---: | ---: | --- | --- |
| Qwen3-4B-Instruct-2507 | 47% | 98% | +51 pp | 100% / 100% | Complete |
| Phi-4-mini-instruct | 0% | 97% | +97 pp | 0% / 100% | Complete |
| SmolLM3-3B | Pending | Pending | Pending | Pending | Classmate |
| Granite-3.3-2B-Instruct | Pending | Pending | Pending | Pending | Classmate |

| Model | Fixed / regressed | Training seconds | Peak allocated GiB | Mean loss / final logged loss | Mean inference seconds base/tuned |
| --- | --- | ---: | ---: | ---: | --- |
| Qwen | 53 / 2 | 828.7 | 4.64 | 0.0396 / 0.0040 | 2.11 / 2.98 |
| Phi | 97 / 0 | 579.5 | 5.72 | 0.0582 / 0.0134 | 2.47 / 1.49 |

Qwen improved despite already emitting valid JSON. Phi baseline produced no valid JSON: its gain reflects format acquisition as well as correct decisions. Qwen's five-step smoke accuracy fell from 50% to 40% (10 validation examples); the 100-step validation run improved 38% to 93%. Phi smoke improved 0% to 30%; its validation run improved 0% to 91%. Both final tuned models emitted valid schema on 100/100 examples. Their exported adapters were reloaded on fresh quantized bases before tuned evaluation.

## Independent audit

compare.py recomputes all 400 strict test prediction grades against the shared dataset, checks ordered IDs and exact targets, source hashes and model revisions, and recomputes the binary adapter and manifest SHA-256. Machine-readable results (including pending models) are in [comparison.json](../results/comparison.json). The audit ran successfully on Ubuntu 24.04. The code does not infer improvements from training loss alone.

## Interpretation

This experiment measures a narrow synthetic decision task, not general reasoning or gaming performance. Only one seed/configuration is reported; training duration and latency depend on GPU runtime, token lengths and software versions. Peak allocated GPU memory is not whole-device utilization. Do not claim the best model overall from a one-point difference or before all four are evaluated.

## Collaboration and final deliverables

Use [the classmate handoff](classmate-handoff.md) for identical smoke, validation and held-out phases. After receiving both remaining models' artifacts, rerun compare.py with all four final run directories and update the comparative report and presentation. Pending values remain explicitly marked until then.

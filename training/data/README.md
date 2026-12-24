# StepGuard Training Data

This repository intentionally contains no training-data payloads.

The final corpus is available on Hugging Face as [StepGuard-Data](https://huggingface.co/datasets/ninty-seven/stepguard_data):

| Split | Rows | Format | Use |
|---|---:|---|---|
| SFT-3K | 3,000 | ShareGPT JSONL | supervised fine-tuning |
| RL-4K | 4,000 | JSONL | GRPO post-training |

Only [SFT manifest](manifests/sft3k_manifest.json) and
[RL manifest](manifests/rl4k_manifest.json) are retained here. They record the
final data composition; the released examples are hosted on Hugging Face,
while internal provenance is not included here.

For the training recipe and the framework-independent Balance-GRPO reference
implementation, see [training/release/README.md](../release/README.md).

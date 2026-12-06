# Vendored train-jev numerical primitives

Upstream: https://github.com/shibing624/train-jev/tree/88bcc9d21eb4f3ec07da8183bb3f5898abe36bc5
License: Apache-2.0 (see LICENSE). Copyright and original file headers retained.

data.py, modeling.py, losses.py and the step_batches prefetch loop from train.py are reused.
The only prefetch adaptation is an optional prepare callback so CPU streaming can keep the original
non-truncating tokenizer and exact row order. GPU DDP, sampling and augmentation are not imported. Imports in modeling.py and losses.py
changed from absolute trainjev imports to relative package imports. No upstream model
weights, teacher labels, corpora, hosted Jev API or CUDA-only training loop are included.
AI Core's decision_distillation module bypasses the truncating upstream encoder and
remote model loader. The vendored numerical code is only used for CPU qualification
until the existing training owner, KB authority, checkpoint and independent evaluation
are connected. This is not production adoption.

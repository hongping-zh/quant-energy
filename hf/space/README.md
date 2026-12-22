---
title: "EcoCompute — Quantization Energy"
emoji: ⚡
colorFrom: green
colorTo: yellow
sdk: static
pinned: false
license: cc-by-4.0
short_description: "When does quantizing an LLM actually save GPU energy?"
datasets:
  - hongpingzhang/ecocompute-energy-efficiency
---

# EcoCompute — when does quantizing an LLM save GPU energy?

Static, dependency-free chart over the 29-row summary table (`measured.csv`) of
[hongpingzhang/ecocompute-energy-efficiency](https://huggingface.co/datasets/hongpingzhang/ecocompute-energy-efficiency):
NVML GPU-package energy per 1,000 generated tokens (batch 1, legacy generation
window) for NF4 and INT8 vs FP16 across 5 GPUs and 4 NVIDIA architecture classes.
28 rows are measured, 1 is an estimated row (flagged `est.`).

- Full interactive estimator: https://quantenergy.tech/?utm_source=huggingface&utm_medium=space
- Replication gallery & submission: https://quantenergy.tech/replications/?utm_source=huggingface&utm_medium=space
- Measurement container: https://github.com/hongping-zh/ecocompute-mlcube
- Canonical archive: https://doi.org/10.5281/zenodo.24709376

Data: CC BY 4.0. Page: no cookies, no trackers.

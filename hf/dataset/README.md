---
pretty_name: "EcoCompute: Energy Efficiency Benchmark for Quantized Language Models (v1.2.0)"
tags:
- energy-efficiency
- llm
- quantization
- gpu
- nvml
- benchmark
license: cc-by-4.0
configs:
- config_name: measured
  data_files:
  - split: train
    path: measured.csv
  default: true
- config_name: replications
  data_files:
  - split: train
    path: replications.csv
---

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24709376.svg)](https://doi.org/10.5281/zenodo.24709376)

Direct NVML GPU-package power measurements of quantized LLM inference across 0.5B–14B parameters on four NVIDIA architecture classes: Tesla T4 (Turing), A800 80GB (Ampere), RTX 4090D / RTX 4090 (Ada) and RTX 5090 (Blackwell).

Author on Hugging Face: [hongpingzhang](https://huggingface.co/hongpingzhang).

**v1.2.0 (current)** — DOI [10.5281/zenodo.24709376](https://doi.org/10.5281/zenodo.24709376) — is the per-run release on Zenodo: 360+ measured configurations covering FP16, NF4, INT8 and FP8 (mostly n = 2 repeated trials), a four-state measurement-basis label (`measured` / `interpolated` / `extrapolated` / `estimated`) on every per-run record, power traces, and the scripts that regenerate every table and figure of the paper. It supersedes v1.1.0 ([10.5281/zenodo.19647290](https://doi.org/10.5281/zenodo.19647290)) and v1 (113 configurations, 10.5281/zenodo.18900289). The concept DOI [10.5281/zenodo.19647289](https://doi.org/10.5281/zenodo.19647289) always resolves to the latest version.

> **Scope of this Hub mirror.** The Dataset Viewer tables here are a summary, not the 360+ row release: `measured.csv` has 29 data rows (NF4 and INT8 vs FP16 only; 5 GPUs, 8 models; `basis`: 28 measured, 1 estimated) and `replications.csv` has 6 gallery entries from three external contributors and co-author Bo Chen (10 runs; two entries are decode-only). This repo also mirrors the fitted `curves.json` and the session metadata under `metadata/`. The full v1.2.0 archive — FP16 / NF4 / INT8 / FP8 per-run records, the four-state `basis` label on every record, raw 100 Hz power traces and the table/figure scripts — is on Zenodo: [10.5281/zenodo.24709376](https://doi.org/10.5281/zenodo.24709376). This repo is mirrored from [hongping-zh/quant-energy](https://github.com/hongping-zh/quant-energy) on every push to `main` (`.github/workflows/hf-sync.yml`) — edit the source there, not here.

> **Measurement window — read this before comparing numbers.** The dataset rows are **legacy generation-window** runs at batch size 1 (per-iteration prompt prefill, nominal short prompt). The current container release (schema-1.4-r14, Protocol v1.2) measures a **decode-only** window (2048-token context prefilled once per arm, 256 tokens decoded per iteration) and writes `measurement.window_class: decode-only` into every report. Decode-only results are a separate comparability class and are not directly comparable with the rows in this dataset until reference curves are refreshed — see [quantenergy.tech/replications](https://quantenergy.tech/replications/?utm_source=huggingface&utm_medium=dataset_card) and [the methodology page](https://quantenergy.tech/method/?utm_source=huggingface&utm_medium=dataset_card).

**Start here:** estimate a configuration at [quantenergy.tech](https://quantenergy.tech/?utm_source=huggingface&utm_medium=dataset_card) · measure your own GPU with [ecocompute-mlcube](https://github.com/hongping-zh/ecocompute-mlcube) · submit a replication at [quantenergy.tech/replications](https://quantenergy.tech/replications/?utm_source=huggingface&utm_medium=dataset_card).

![One RTX 5090, the same four models, two software stacks: the NF4 crossover moved from about 5.0B to 1.8B — the card did not](assets/rtx5090-crossover-moved.png)

*One physical RTX 5090, the same four models, two software stacks: the NF4 zero crossing moves from ≈5.0 B (bitsandbytes 0.45, main dataset v1.1.0) to ≈1.8 B (bitsandbytes 0.50.2, same card, 2026-09-20, n = 2) while the card did not — the crossover is card-plus-stack dependent. Zero crossings are linear interpolation between adjacent measured points, not a fit. [Open the interactive chart](https://huggingface.co/spaces/hongpingzhang/ecocompute-energy-demo).*

## Key findings

- **Small-model quantization paradox:** below the break-even size, quantization costs energy — NF4 at 0.5B is about +36% on an RTX 4090 (measured), +0.8% at 3B, and −28% at 7B.
- **The NF4 crossover is card-plus-stack dependent — not an architecture constant.** Fitted break-even points on the v1.1.0 stack (bitsandbytes 0.45): Turing ≈2.1B; Blackwell ≈4.8B — the Blackwell anchors are superseded as current-stack evidence by a September 2026 re-test of the same physical RTX 5090 (bitsandbytes 0.50.2 / torch 2.14 / CUDA 13.0), which moved the raw crossing to ≈1.8B (not fitted into the curve). Ada is the only class that pools two different cards, and they disagree at the same model size: fitted per card the RTX 4090 crosses at ≈2.7B while the RTX 4090D does not cross within its measured 0.5–3B range at all — the pooled Ada ≈3.7B is a class average. On Ampere the crossing is unresolved (three 7–14B anchors for three fitted parameters). v1.2.0 therefore reports sign changes only as brackets between measured points on both sides, and drops the fixed "architecture-independent" thresholds quoted in v1.1.0.
- **INT8 is not automatically cheaper:** default `load_in_8bit=True` costs +50–242% energy on RTX 4090 (deep dive, n = 1) and +55% to +256% on consumer GPUs, with negligible perplexity damage — the problem is speed, not accuracy. Root cause: mixed-precision decomposition (INT8↔FP16 conversion overhead), not INT8 compute itself. Fix: set `llm_int8_threshold=0.0` to recover +79% throughput and −36% energy on average.
- **FP8 is two different failures:** weight-only degrades with size (+187% to +816%), dynamic-activation degrades the other way (+323% to +83%) — quoting "FP8 energy" without naming the code path is meaningless (torchao maintainers confirmed the anomaly in #4094).
- **The reusable result is the measurement protocol; the crossover behaviour is the case that motivates it.**

## Call for replications — the dataset's biggest weakness

Almost every point here was measured by one person on rented GPUs. Independent replication is the single most valuable contribution you can make. Three external contributors and co-author Bo Chen have already added 10 runs — RTX 3050 Ti Laptop (TinyLlama NF4, −16.2%), Tesla V100S ×3 (the first Volta-architecture data: −1.7% / −7.9% / −3.6%), an A800-SXM4-80GB decode-only session (the first decode-only-layer replication: ×3 trials, −12.6% / −14.2% / −12.0%, mean −12.9%, SD 1.15 pp; [10.5281/zenodo.25403148](https://doi.org/10.5281/zenodo.25403148)), and an H200 decode-only session (the first Hopper-architecture record and first SmolLM3 datapoint: ×3 trials, +24.0% / +19.1% / +16.2%, mean +19.8%, SD 3.95 pp). If you have any CUDA GPU, one hour is enough:

**Option A — 30-second CPU check first (no GPU):**

```bash
pipx run ecocompute-mlcube demo     # or: uvx ecocompute-mlcube demo
```

Runs the Protocol v1.2 validator over one intact and one tampered example report — the same re-computation the container performs on your own `energy.json`.

**Option B — container quickstart (3 commands, any NVIDIA GPU):**

```bash
curl -fsSLO https://github.com/hongping-zh/ecocompute-mlcube/releases/download/schema-1.4-r14/quickstart.sh
curl -fsSLO https://github.com/hongping-zh/ecocompute-mlcube/releases/download/schema-1.4-r14/SHA256SUMS
sha256sum -c SHA256SUMS && bash quickstart.sh
```

The script auto-detects Docker vs native, runs a checksum-verified, digest-pinned container, and leaves `ecocompute-out/energy.json`. Before a real measurement, `pipx run ecocompute-mlcube doctor` prints a plain-language prerequisite check.

**Option C — zero install (Google Colab, free T4):** [open the measurement notebook](https://colab.research.google.com/github/hongping-zh/quant-energy/blob/site-2026-12-19b/notebooks/ecocompute-measure.ipynb). Free-T4 runs are directional only: once the CUDA context is active the T4 idles at ~27 W, the cooldown gate cannot converge, and the report records `cooldown_converged: false`.

Then drop the resulting `energy.json` at **[quantenergy.tech/replications](https://quantenergy.tech/replications/?utm_source=huggingface&utm_medium=dataset_card#submit)**: it is validated in your browser against the protocol checks — verdict ladder `schema-valid` → `protocol-conformant` → `dataset-eligible` — plotted against the published curves (decode-only entries are never scored against the legacy generation-window fitted curve), and you are credited by your handle. Your file never leaves your browser; only the GitHub issue you choose to send is public.

**Most valuable hardware right now:** H100 (Hopper — an H200 decode-only replication is in; H100 itself and legacy-window Hopper anchors are still missing) · A100 / RTX 3090 (Ampere) · L40S and other Ada cards · consumer Blackwell (RTX 5080 / 5070) · independent RTX 4090 / 4090D / 5090 replications of the crossover.

Contributed measurements are folded into the dataset archive (CC BY 4.0) with attribution; the container repository's authorship policy defines the credit tiers (acknowledgment / dataset contributor / author).

## What's in this repository

| File | What it is | Viewer config |
|---|---|---|
| `measured.csv` | Main summary table: 29 data rows (NF4 / INT8 vs FP16 per GPU × model × precision), batch 1, generation-window energy per 1000 generated tokens, n, spread, and a per-row `basis` label (28 measured, 1 estimated) | `measured` (default) |
| `replications.csv` | Replication gallery: 6 entries from three external contributors and co-author Bo Chen (10 runs: RTX 3050 Ti, Tesla V100S ×3, A800 decode-only ×3, H200 decode-only ×3), one row per configuration with `n` = independent trials and a `window_class` column (4 legacy generation-window rows + 2 decode-only entries); live gallery at [quantenergy.tech/replications](https://quantenergy.tech/replications/?utm_source=huggingface&utm_medium=dataset_card) | `replications` |
| `curves.json` | Fitted crossover curves behind the quantenergy.tech estimator (mirror; live file: [quantenergy.tech/curves.json](https://quantenergy.tech/curves.json?utm_source=huggingface&utm_medium=dataset_card)) | — |
| `assets/rtx5090-crossover-moved.png` | Card figure: one RTX 5090, two software stacks, the NF4 crossover moves (same asset as `assets/` in quant-energy) | — |
| `2026-08-23-gkgoing-rtx3050ti-tinyllama-nf4.energy.json` | First external replication, an unmodified `energy.json` report. Historical record: it predates schema 1.2 (declares `ecocompute-energy/1.1`, which the current schema does not accept, so under the r13/r14 validator it is schema-invalid and carries no `window_class`) | — |
| `metadata/` | Session metadata (A800, RTX 4090D, RTX 5090, pure INT8), dataset memo, and the historical A800 batch-size experiment | — |

The full v1.2.0 archive — per-run records, paired energy + perplexity session, INT8 repeatability (n = 3), llama.cpp GGUF Q4_0 vs F16, the RTX 5090 bitsandbytes 0.50.2 re-test, the torchao FP8 track, external replications (RTX 3050 Ti; V100S ×3 — the later A800 decode-only replication layer is archived separately at [10.5281/zenodo.25403148](https://doi.org/10.5281/zenodo.25403148)), 45 raw 100 Hz power traces, and `scripts/make_tables.py` / `scripts/make_figures.py` — is on Zenodo: [10.5281/zenodo.24709376](https://doi.org/10.5281/zenodo.24709376).

## Use it in code

```python
from datasets import load_dataset

measured = load_dataset("hongpingzhang/ecocompute-energy-efficiency", "measured", split="train")
replications = load_dataset("hongpingzhang/ecocompute-energy-efficiency", "replications", split="train")
```

Without the `datasets` library, read the CSV files directly:
`https://huggingface.co/datasets/hongpingzhang/ecocompute-energy-efficiency/resolve/main/measured.csv` and
`https://huggingface.co/datasets/hongpingzhang/ecocompute-energy-efficiency/resolve/main/replications.csv`.

## Try it interactively

- [Hugging Face Space: ecocompute-energy-demo](https://huggingface.co/spaces/hongpingzhang/ecocompute-energy-demo) — the 29-row summary as a GPU-tabbed chart (static page, no cookies, no trackers).
- [quantenergy.tech](https://quantenergy.tech/?utm_source=huggingface&utm_medium=dataset_card) — estimator, fitted curves, replayable power-trace diagrams and the replication gallery; every number computed in the browser, no install, no API.
- [Ask Watt](https://quantenergy.tech/watt/?utm_source=huggingface&utm_medium=dataset_card) — a decision assistant built on the same measured dataset.
- [EcoLobster](https://clawhub.ai/hongping-zh/ecocompute) — query these benchmarks conversationally on ClawHub.

## Dataset details

- **Main dataset v1.2.0 (Zenodo archive, [10.5281/zenodo.24709376](https://doi.org/10.5281/zenodo.24709376)):** 360+ per-run configurations, 0.5B–14B, 5 GPU models across 4 architecture classes, FP16 / NF4 / INT8 / FP8; mostly n = 2 repeated trials (replicated points CV < 2%); a four-state measurement-basis label on every record; supersedes v1.1.0 ([10.5281/zenodo.19647290](https://doi.org/10.5281/zenodo.19647290)). Every per-run record declares `certified_benchmark_result: false` — open, reproducible measurements, not certified benchmark scores and not MLPerf results.
- **Mirrored summary tables (this Hub repo):** `measured.csv` has 29 data rows (20 NF4, 9 INT8; 5 GPUs, 8 models) and a `basis` column with two of the four states — 28 `measured` and 1 `estimated` (a back-derived FP16 baseline on RTX 4090, flagged in `note`); 17 rows are n = 2 repeated trials and 12 are single-trial (n = 1). `replications.csv` has the 6 gallery entries (three external contributors and co-author Bo Chen, 10 runs; 4 legacy generation-window rows + 2 decode-only entries with n = 3 each). `certified_benchmark_result` is a per-run record field on Zenodo, not a CSV column.
- **Models:** Qwen2 (0.5B / 1.5B / 7B), Qwen2.5 (3B / 14B), TinyLlama-1.1B, Mistral-7B, Yi-1.5-9B.
- **Measurement:** direct NVML GPU-package power sampling, trapezoidal energy integration, fixed cooldown gate — specified by the EcoCompute Protocol v1.2 and implemented by the `ecocompute-mlcube` container (release `v1.0.0` ↔ tag `schema-1.4-r14`, Apache-2.0).

## Links & references

| Resource | URL |
|---|---|
| Author (Hugging Face profile) | https://huggingface.co/hongpingzhang |
| Website, estimator & replications | https://quantenergy.tech/?utm_source=huggingface&utm_medium=dataset_card |
| Interactive demo (Hugging Face Space, static) | https://huggingface.co/spaces/hongpingzhang/ecocompute-energy-demo |
| Replication gallery & submission | https://quantenergy.tech/replications/?utm_source=huggingface&utm_medium=dataset_card |
| Methodology | https://quantenergy.tech/method/?utm_source=huggingface&utm_medium=dataset_card |
| Measurement container (MLCube, GitHub) | https://github.com/hongping-zh/ecocompute-mlcube |
| Site / dataset repo (GitHub) | https://github.com/hongping-zh/quant-energy |
| PyPI CLI (`pipx run ecocompute-mlcube demo`) | https://pypi.org/project/ecocompute-mlcube/ |
| Main dataset v1.2.0 (version DOI, current) | https://doi.org/10.5281/zenodo.24709376 |
| Main dataset (concept DOI, always latest) | https://doi.org/10.5281/zenodo.19647289 |
| Main dataset v1.1.0 (previous version) | https://doi.org/10.5281/zenodo.19647290 |
| Protocol v1.2 (concept 10.5281/zenodo.25410364) | https://doi.org/10.5281/zenodo.25410365 |
| Container software record v1.0.0 (concept 10.5281/zenodo.23974825) | https://doi.org/10.5281/zenodo.25402564 |
| Container version record, schema-1.4-r14 | https://doi.org/10.5281/zenodo.25322789 |
| L0 verifiability records deposit | https://doi.org/10.5281/zenodo.24709161 |
| Decode-only layer v1.0.0 (first decode-only-layer replication, A800) | https://doi.org/10.5281/zenodo.25403148 |
| RTX 4090 deep dive (3 sessions) | https://doi.org/10.5281/zenodo.22037483 |
| RTX 5090 four-precision session | https://doi.org/10.5281/zenodo.22855133 |
| ClawHub skill (interactive) | https://clawhub.ai/hongping-zh/ecocompute |
| HF Optimum docs (findings integrated, based on dataset v1.1.0) | https://huggingface.co/docs/optimum/concept_guides/quantization |
| torchao FP8 issue #4094 | https://github.com/pytorch/ao/issues/4094 |

## Community adoption

- Findings integrated into the Hugging Face Optimum quantization documentation (PR #2410, merged Mar 2026; based on dataset v1.1.0).
- FP8 energy anomaly confirmed by torchao maintainers (issue #4094).
- Discussed with the MLCommons Power Working Group on energy metrics for MLPerf Inference (inference #2558).
- Listed in the Green Software Foundation's awesome-green-software catalog (AI — Energy).
- Related open PRs: bitsandbytes #1882, Transformers #44407.

## Citation

```bibtex
@dataset{zhang2026ecocompute,
  author    = {Hongping Zhang},
  title     = {EcoCompute: Energy Efficiency Benchmark for Quantized Language Models (v1.2.0)},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24709376},
  url       = {https://doi.org/10.5281/zenodo.24709376}
}
```

The DOI above is the frozen v1.2.0 version; the concept DOI 10.5281/zenodo.19647289 always resolves to the newest version.

## License

CC BY 4.0

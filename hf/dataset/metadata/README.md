# EcoCompute Metadata & Raw Data

Reproducibility artifacts for the measured energy-efficiency dataset.

**Canonical dataset**: Zenodo [10.5281/zenodo.24709376](https://doi.org/10.5281/zenodo.24709376) (v1.2.0, current). The concept DOI [10.5281/zenodo.19647289](https://doi.org/10.5281/zenodo.19647289) always resolves to the newest version. This HF repo mirrors the summary tables, the fitted curves, the per-GPU environment records, and the replication gallery — the full 360+ per-run archive lives on Zenodo.

**Project site**: [quantenergy.tech](https://quantenergy.tech) — estimator, methodology, protocol spec, and the replications gallery.

## Directory Structure

```
/
├── README.md                          ← Dataset card (overview, scope of this mirror, key findings, call for replications)
├── measured.csv                       ← Summary table behind the published curves (29 rows; basis: 28 measured, 1 estimated)
├── curves.json                        ← Fitted crossover curves used by the site estimator
├── replications.csv                   ← Replication gallery (one row per configuration; n = independent trials)
├── 2026-08-23-gkgoing-rtx3050ti-tinyllama-nf4.energy.json  ← First external replication (unmodified energy.json; historical: schema_version ecocompute-energy/1.1, schema-invalid under the current r13/r14 validator, no window_class)
├── LICENSE                            ← CC BY 4.0
└── metadata/
    ├── README.md                      ← You are here
    ├── COMPLETE_DATASET_MEMO.md       ← Historical memo of the 2026-02 measurement campaign (kept for provenance)
    ├── rtx5090_metadata.json          ← RTX 5090 (Blackwell) environment & results
    ├── rtx4090d_metadata.json         ← RTX 4090D (Ada) environment & results
    ├── pure_int8_metadata.json        ← Pure INT8 ablation (Yi-6B + Mistral-7B on RTX 4090D)
    ├── a800_metadata.json             ← A800 (Ampere) environment & results
    └── batch_size_experiment/         ← A800 batch size sweep (BS 1–64; historical, 2026-02)
```

## Data Coverage

The current release (v1.2.0) covers **360+ configurations** across:

| GPU | Architecture | Role |
|-----|-------------|------|
| RTX 4090 / 4090D | Ada Lovelace | Primary anchor card; crossover curves, INT8 ablation, paired energy–perplexity sessions |
| RTX 5090 | Blackwell | NF4 crossover; large-model regime |
| Tesla T4 | Turing | NF4 anchors at 1.1–7B |
| A800 | Ampere | Batch size sweep, datacenter representative; decode-only layer (community replication) |
| Community cards | RTX 3050 Ti Laptop (Ampere), Tesla V100S (Volta), A800-SXM4-80GB (decode-only) | Independent replications — see `replications.csv` |

Full per-session CSVs (anchors, repeats, llama.cpp GGUF runs, window comparisons, uncertainty report, coverage matrix) live in the [canonical Zenodo record](https://doi.org/10.5281/zenodo.24709376); the RTX 4090 deep-dive (perplexity paired with energy) is archived separately at [10.5281/zenodo.22037483](https://doi.org/10.5281/zenodo.22037483), the RTX 5090 session at [10.5281/zenodo.22855133](https://doi.org/10.5281/zenodo.22855133), and the decode-only replication layer at [10.5281/zenodo.25403148](https://doi.org/10.5281/zenodo.25403148).

## Measurement Methodology

```
Tool:       NVIDIA Management Library (NVML) via pynvml (10 Hz board power)
Protocol:   EcoCompute Protocol v1.2 (DOI 10.5281/zenodo.25410365); warmup runs outside the
            integration window; n runs per config; thermal stabilization before measurement
Metric:     energy per 1k tokens (J), derived from integrated board power
Quality:    per-config CV reported alongside every anchor
Window:     the mirrored measured.csv rows are legacy generation-window runs (batch 1); the
            schema-1.4-r14 container measures a decode-only window — a separate comparability class
Container:  ecocompute-mlcube (release v1.0.0, tag schema-1.4-r14) — quickstart reproduces a report
```

See the [protocol spec](https://quantenergy.tech/spec/) for the normative details.

## What Each Metadata File Contains

- **Hardware**: GPU model, architecture, VRAM, TDP
- **Software**: Python, PyTorch, CUDA, transformers, bitsandbytes (exact versions)
- **Models**: HuggingFace paths and commit hashes
- **Quantization configs**: Complete code snippets for each precision
- **Quality metrics**: CV, sample size, duration
- **Known issues**: Documented problems and resolutions

## Contributing a Replication

One hour, any CUDA GPU:

```bash
curl -fsSLO https://github.com/hongping-zh/ecocompute-mlcube/releases/download/schema-1.4-r14/quickstart.sh
curl -fsSLO https://github.com/hongping-zh/ecocompute-mlcube/releases/download/schema-1.4-r14/SHA256SUMS
sha256sum -c SHA256SUMS && bash quickstart.sh
```

No GPU handy? `pipx run ecocompute-mlcube demo` is a 30-second CPU check of the validator. On a free Colab T4 the [notebook](https://colab.research.google.com/github/hongping-zh/quant-energy/blob/main/notebooks/ecocompute-measure.ipynb) runs end to end, but the cooldown gate cannot converge once the CUDA context is active (~27 W idle) — those reports record `cooldown_converged: false` and are directional only. Submit the resulting `energy.json` at [quantenergy.tech/replications](https://quantenergy.tech/replications/): it is graded in the browser on the verdict ladder `schema-valid` → `protocol-conformant` → `dataset-eligible`, plotted against the published curves (decode-only entries are never scored against the legacy generation-window curve), and credited publicly.

## License

CC BY 4.0 — see [LICENSE](../LICENSE). This matches the canonical Zenodo record.

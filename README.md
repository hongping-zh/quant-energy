# quant-energy — EcoCompute official site

Source for **[quantenergy.tech](https://quantenergy.tech)**: the should-I-quantize
[estimator](https://quantenergy.tech/#modetabs), measured GPU energy curves, citation pages, blog,
and the MCP endpoint
(`/mcp` — [EcoCompute estimator](https://registry.modelcontextprotocol.io/v0.1/servers?search=ecocompute-estimator)).

Every number on the site states its basis: measured (NVML, GPU-package power) or
interpolated — never dressed up. Data: [Zenodo 10.5281/zenodo.24709376](https://doi.org/10.5281/zenodo.24709376) (main dataset v1.2.0, CC BY 4.0; the no-GPU reference values are v1.1.0 seed rows, 10.5281/zenodo.19647290). Also on Hugging Face as a dataset card and viewer:
[hongpingzhang/ecocompute-energy-efficiency](https://huggingface.co/datasets/hongpingzhang/ecocompute-energy-efficiency)
(the card is at v1.2.0; the canonical per-run archive is on Zenodo).

Try it without installing anything: the [browser estimator](https://quantenergy.tech/#modetabs) (no install,
no API call), or the CPU-only CLI from the measurement repository — `pipx run ecocompute-mlcube demo`
([PyPI](https://pypi.org/project/ecocompute-mlcube/), about 30 seconds: validator, demo and doctor;
no GPU, no Docker, no model download).

- Site architecture & decisions: [`ARCHITECTURE.md`](ARCHITECTURE.md)
- Deployment & local dev: [`USAGE_GUIDE.md`](USAGE_GUIDE.md)

## Public traffic stats

[`funnel-stats.json`](funnel-stats.json) (served at <https://quantenergy.tech/funnel-stats.json>) carries
7-day and 30-day counts for the four key funnel events (`open_estimator`, `click_colab`, `click_github`,
`copy_run_cmd`) from the first-party `/v1/track` beacon. Aggregates only — no IP addresses, no user
agents, no per-visitor rows. Refreshed daily by `.github/workflows/funnel-stats.yml`
(`build/funnel_stats.py`), which reads the repository secrets `CF_ACCOUNT_ID` and
`CF_ANALYTICS_TOKEN` and skips without failing while they are unset.

## License

- Code (site build scripts, API worker, estimator, MCP server): Apache License 2.0 — see
  [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
- Data, figures and page/blog text: CC BY 4.0 — cite the main dataset v1.2.0,
  [10.5281/zenodo.24709376](https://doi.org/10.5281/zenodo.24709376).

---

## Part of the EcoCompute ecosystem

- **[ecocompute-mlcube](https://github.com/hongping-zh/ecocompute-mlcube)** — Measure energy on YOUR GPU; CPU-only CLI on [PyPI](https://pypi.org/project/ecocompute-mlcube/): `pipx run ecocompute-mlcube demo`
- **[Main dataset on Hugging Face](https://huggingface.co/datasets/hongpingzhang/ecocompute-energy-efficiency)** — dataset card and viewer (v1.2.0 summary mirror; canonical per-run archive on Zenodo)
- **[Interactive demo on Hugging Face Spaces](https://huggingface.co/spaces/hongpingzhang/ecocompute-energy-demo)** — the 29-row measured summary as a static chart (no cookies, no trackers)
- **[quant-energy](https://github.com/hongping-zh/quant-energy)** — Interactive curves + API (deploys [quantenergy.tech](https://quantenergy.tech)) *(this repo)*
- **[ecocompute-ai](https://github.com/hongping-zh/ecocompute-ai)** — RTX 5090 benchmark suite
- **[ecocompute-action](https://github.com/hongping-zh/hongping-zh-ecocompute-action)** — CI audit for LLM energy waste

→ **[quantenergy.tech](https://quantenergy.tech)** for the full dataset

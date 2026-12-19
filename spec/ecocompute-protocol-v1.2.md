# EcoCompute Protocol v1.2

**A Micro-Benchmark Specification for Quantization Energy in LLM Inference — decode-only default and machine-readable measurement-window class**

| | |
|---|---|
| **Status** | Normative specification — **site edition** (issued 2026-12-17; archived on Zenodo 2026-12-19); the §4 core, §5 levels and the machine-readable window class are stable; the `environment` block, the container's thermal-block emission and the level-C criteria remain draft as in v1.1 |
| **Version** | 1.2 — issued 2026-12-17 |
| **Supersedes** | Protocol v1.1 (issued 2026-09-25; archived at DOI [10.5281/zenodo.22958675](https://doi.org/10.5281/zenodo.22958675)) for measurement-window semantics; v1.1 remains the historical reference for legacy generation-window reports |
| **Author** | Hongping Zhang · ORCID [0009-0000-2529-4613](https://orcid.org/0009-0000-2529-4613) |
| **License** | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| **Validation** | `ecocompute-energy/1.2` or later (live: `1.4`) |
| **Archive** | Archived on Zenodo at DOI [10.5281/zenodo.25410365](https://doi.org/10.5281/zenodo.25410365) (concept [10.5281/zenodo.25410364](https://doi.org/10.5281/zenodo.25410364); published 2026-12-19); the same text is rendered at [`quantenergy.tech/spec/ecocompute-protocol-v1.2.html`](https://quantenergy.tech/spec/ecocompute-protocol-v1.2.html). The archived snapshot is the 2026-12-17 site edition as deposited (single zip), so its internal note that the Zenodo deposit was pending predates the DOI. The archived v1.1 record stays at DOI [10.5281/zenodo.22958675](https://doi.org/10.5281/zenodo.22958675) |
| **Machine contract** | [`ecocompute-mlcube/schema/energy.schema.json`](https://github.com/hongping-zh/ecocompute-mlcube/blob/main/schema/energy.schema.json) and [`tools/validate.py`](https://github.com/hongping-zh/ecocompute-mlcube/blob/main/tools/validate.py) in the `schema-1.4-r14` release and on current `main` — SHA-256 `026f2ca8…18c57408` and `db0763af…3fc9c07f` over the LF blobs (full pins and the released r13 historical hashes in §5.1) |

---

## Abstract

This document specifies the EcoCompute Protocol: how to measure the effect of weight-only
quantization (e.g. NF4, INT8) on the energy cost of large-language-model inference on a GPU, so
that two measurements taken by different people on different cards can be compared. The protocol
fixes the workload (single-stream decode, batch 1, 256 generated tokens), the baseline (an FP16
run in the same session on the same card), the measurement source (NVML GPU-package power sampled
at ≥ 10 Hz), the measurement window (generation only, **decode-only by default**: the prompt is
prefilled once per arm outside the sampler and each measured iteration decodes from the cached KV
prefix), and the report contents (validated against a machine-checkable JSON schema). Version 1.2
adds a **machine-readable measurement-window class**: every measured report MUST declare
`measurement.window_class` as `decode-only` or `legacy-generation-window` and, for decode-only runs,
a top-level `protocol_version` of `ecocompute-protocol/1.2` or later; the two window classes are
separate comparability classes that MUST NOT be pooled or compared directly. Requirements are
stated in the RFC 2119/8174 style. This document **is** the protocol, not a description of one: a
measurement that satisfies its MUST requirements and passes its validation entry point is an
EcoCompute measurement.

## Status of This Document

This is the normative text of EcoCompute Protocol v1.2 (site edition, 2026-12-17). The website
`quantenergy.tech` keeps a human-readable guide with worked examples at `/method/`, the measured
evidence at `/measured/`, data changes at `/changelog/`, and exploratory write-ups at `/blog/` —
but the normative text is **this document**; the web pages are reader's guides. Where a page and
this document disagree, this document governs.

Protocol v1.1 was issued on 2026-09-25 and archived at
[DOI 10.5281/zenodo.22958675](https://doi.org/10.5281/zenodo.22958675). Its §4.4 defines the
generation window with per-iteration prompt prefill (now named the **legacy generation-window**
class). The live v1.1 page was later amended in place to describe the decode-only cut, but the
archived v1.1 record predates that cut; this v1.2 edition is the standalone successor that makes
decode-only the default and makes the window class machine-readable. This edition is archived on
Zenodo at [DOI 10.5281/zenodo.25410365](https://doi.org/10.5281/zenodo.25410365) (concept
[10.5281/zenodo.25410364](https://doi.org/10.5281/zenodo.25410364), published 2026-12-19); for legacy
generation-window reports the archived v1.1 DOI remains the historical citation. Dataset DOIs and
protocol citations are separate and correspond
through the version table (§8).

The latest archived **software** record on Zenodo is the archival release `v1.0.0`
([10.5281/zenodo.25402564](https://doi.org/10.5281/zenodo.25402564), published 2026-12-19), whose
runtime is identical to `schema-1.4-r14`; the `schema-1.4-r14` version record is
[10.5281/zenodo.25322789](https://doi.org/10.5281/zenodo.25322789), and the concept DOI
[10.5281/zenodo.23974825](https://doi.org/10.5281/zenodo.23974825) always resolves to the latest
archived version. This v1.2 protocol edition is archived on Zenodo at [DOI 10.5281/zenodo.25410365](https://doi.org/10.5281/zenodo.25410365) (concept [10.5281/zenodo.25410364](https://doi.org/10.5281/zenodo.25410364)).

## 1. Introduction

### 1.1 Scope

Every quantization tool documents *how* to quantize; none measures *whether* it saves energy on a
given card. The protocol exists to fill that gap with a measurement that is small enough to run on
a rented or free-tier GPU (a free Colab T4 suffices) and strict enough that its results can be
pooled, compared and falsified.

The measured quantity is the **energy cost of generating tokens**, as a delta between a quantized
configuration and an FP16 baseline measured under identical conditions (§3).

### 1.2 What this protocol is not

- It is **not a certified benchmark** and is not affiliated with MLCommons, any energy-consulting
  body, or any vendor. `scenario` labels such as `SingleStream` are nominal descriptions of the
  workload, not LoadGen-enforced claims.
- It does **not** measure whole-system draw: CPU, DRAM, PSU losses, cooling, PUE and CO₂e are out
  of scope.
- It does **not** measure serving throughput: single-stream decode only (batched serving with
  continuous batching has a different energy profile and is a separate measurement, see §4.8).
- It does **not** make different measurement windows interchangeable: decode-only and legacy
  generation-window numbers answer different questions and are never pooled (§4.4, §6.2).

## 2. Conventions and Terminology

The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHALL**, **SHALL NOT**, **SHOULD**,
**SHOULD NOT**, **RECOMMENDED**, **MAY**, and **OPTIONAL** are to be interpreted as described in
RFC 2119 and RFC 8174 when, and only when, they appear in all capitals.

Terms used by this specification:

- **Configuration** — a (model, precision, GPU) triple, e.g. (Qwen2.5-3B, NF4, RTX 4090).
- **Arm** — one measured run of one configuration within a session.
- **Session** — one sitting on one card: arms share the host, driver and library stack.
- **Baseline** — the FP16 arm of the same model in the same session (§4.2).
- **Generation window** — the measured interval: from the first generated token after warm-up to
  the last. Model load, quantization and warm-up are excluded.
- **Decode-only window** — the v1.2 default generation window: the prompt is tiled or truncated to
  `context_length` (default 2048, clamped to the model's maximum positions) and prefilled **once
  per arm outside the sampler window**; each measured iteration decodes from the cached KV prefix.
  The `schema-1.4-r14` container and quickstart assets measure decode-only like current `main`
  and the pinned Colab notebook (the r13 assets also measured decode-only but predate the
  machine-readable fields). Its machine-readable class is `decode-only`.
- **Legacy generation-window** — the pre-v1.2 window in which the prompt is re-prefilled inside
  every measured iteration and that prefill energy is included in the reported figure. The v1.1.0
  anchors and r12-and-earlier container/quickstart assets are legacy generation-window runs; their
  machine-readable class is `legacy-generation-window`.
- **`measurement.window_class`** — the machine-readable field (schema 1.4, validator-required for
  measured reports) whose value is exactly `decode-only` or `legacy-generation-window`. Prose in
  `measurement.window_note` never classifies a report.
- **`protocol_version`** — the optional top-level string (schema 1.4, pattern
  `^ecocompute-protocol/[0-9]+\.[0-9]+$`) naming the protocol revision a report claims to follow. A
  measured decode-only report MUST declare `ecocompute-protocol/1.2` or later; the semantic validator
  fails closed when it is missing or older, while legacy v1.1 reports may omit it. The r14 release
  and current `main` write `ecocompute-protocol/1.2` on every report.
- **Unclassified report** — a measured report without `measurement.window_class`. It fails closed
  for protocol conformance and MUST NOT be pooled with decode-only runs; reports from the released
  `schema-1.4-r13` image predate the field and are unclassified until rerun with a build that
  writes it (`schema-1.4-r14` or current `main`).
- **Thermal mode** — `cold` (cool to idle, fixed warm-up, measure) or `steady` (keep warming until
  three consecutive readings fall within 2 °C, then measure a hot card). Two different
  measurements, not two spellings of one.
- **Anchor** — a distinct (GPU × model × precision) point behind the fitted curves on the site.
  The published anchors are legacy generation-window runs, so estimator outputs carry
  `window_class: "legacy-generation-window"`.

## 3. The Measured Quantity

Energy per configuration is obtained by sampling GPU-package power while the model generates
tokens, and integrating power over wall-clock time of the generation window. The default and
normative v1.2 window is **decode-only**: the 2048-token prompt is prefilled once per arm outside
the sampler, and the integral covers 10 iterations of 256 greedy decode tokens from the cached KV
prefix. Legacy-generation-window reports (per-iteration prompt prefill included, as in the v1.1.0
anchors and r12-and-earlier assets) remain valid when declared as `legacy-generation-window`, and
are a separate comparability class. The reported quantities are:

- `energy_per_token_mj` — millijoules per generated token, per arm;
- `avg_power_watts` — mean GPU-package power over the window;
- `throughput_tokens_per_s`;
- `vs_fp16_energy_pct` — the quantized arm's energy per token relative to the same-session FP16
  baseline (§4.2), in percent.

Nothing is derived from thermal design power. Values that are **not** measured — sizes between or
beyond the measured anchors, and latency/throughput estimates — are modelled and labelled
`interpolated`, `extrapolated` or `estimated`; measurements and estimates are never mixed
silently, and an estimator output MUST NOT be archived as a measurement. Estimator responses
(state-machine values, hosted API and MCP surfaces) MUST declare
`window_class: "legacy-generation-window"` because the published curves are fitted to legacy
generation-window anchors; such numbers are not comparable with decode-only reports.

## 4. Requirements

### 4.1 Power measurement — MUST {#s4-1-power-measurement}

1. The power source MUST be NVML on-device GPU-package power sampling.
2. The sampling rate MUST be at least 10 Hz. The report MUST record the **achieved** (not
   requested) sample rate. The semantic validator enforces the achieved-rate floor strictly from
   the sidecar timestamps: a run that achieved 9.98 Hz behind a declared 10 Hz is nonconformant.
   That is the intended verdict, not a rounding tolerance to relax: the protocol requires 10 Hz,
   and scheduling jitter that lowers the achieved rate MUST surface honestly in
   `sample_rate_hz` rather than be rounded or excused. A run below the floor is schema-valid but
   not protocol-conformant.
3. Energy MUST be the integral of power over wall-clock time of the generation window.
4. Values derived from TDP or vendor typical power MUST NOT be reported as measurements
   (`basis: "measured"` requires `measurement_source: "direct-nvml"`, and conversely
   `measurement_source: "direct-nvml"` requires `basis: "measured"`; protocol conformance
   requires a measured report).
5. **Integration method.** The integral MUST be the trapezoidal rule over consecutive power
   samples: E = Σ (P_i + P_{i+1})/2 · (t_{i+1} − t_i). Sample times MUST come from the
   sampling thread's clock (monotonic or wall-clock, per-sampler origin at construction), not from
   the inference loop.
6. **Window boundaries.** The reported energy spans the interval from the first to the last
   sample inside the measurement window; it MUST NOT be extrapolated to the window edges
   (the uncovered lead-in is at most one sampling period). A run whose reported energy would
   depend on edge extrapolation MUST disclose it.
7. **Dropped samples.** Failed NVML reads MUST be counted and reported (`dropped_samples`),
   never silently skipped. A run with fewer than two usable samples, or with telemetry that
   fails outright, MUST be discarded — not reported as a measurement.
8. **Iteration aggregation.** The decode iterations are executed back-to-back in one
   measurement window; energy per token is the **pooled** ratio
   E/token = (Σ_j E_j) / (Σ_j tokens_j) over iterations j — not the mean of per-iteration
   ratios. The reported `throughput_tokens_per_s` uses the wall time of the synchronized
   iteration loop.

### 4.2 Baseline — MUST {#s4-2-baseline}

1. A `vs_fp16_energy_pct` value MUST be computed against an FP16 run measured **in the same
   session on the same card**.
2. A quantized run without a same-session FP16 baseline MUST NOT yield a vs-FP16 claim.
3. Absolute J/token SHOULD NOT be compared across sessions or days as a proxy for the quantization
   effect: between two consecutive days on the same host, absolute energy per token can drift
   double-digit percent while the FP16-normalised delta moves only a few points.
4. Both arms of a run MUST use the same measurement window and the same `measurement.window_class`.

### 4.3 Workload — MUST {#s4-3-workload}

1. Single-stream decode, **batch 1**.
2. **256 generated tokens** per run; 10 decode iterations after a warm-up; greedy decoding.
3. The context length MUST be recorded. On the decode-only protocol (the v1.2 default; the
   `schema-1.4-r14` container and quickstart assets, current `main` and the pinned Colab notebook) the
   prompt is tiled or truncated to `context_length` (default 2048, clamped to the model's maximum
   positions) and prefilled once per arm outside the measurement window; each measured iteration
   decodes from the cached KV prefix. The prompt length and prefill energy are then not part of
   the reported per-token energy.
4. Warm-up MUST precede measurement (§4.4 excludes it from the window).
5. A legacy generation-window report (per-iteration prefill inside the window, as in the v1.1.0
   anchors and r12-and-earlier container/quickstart assets) MUST declare
   `measurement.window_class: "legacy-generation-window"`; it forms a separate comparability class
   from decode-only reports and MUST NOT be pooled with them.

### 4.4 Measurement window — MUST {#s4-4-measurement-window}

1. The measurement window MUST be the **generation window**: model load, quantization and warm-up
   excluded. On the decode-only protocol (the v1.2 default) the prompt prefill is also outside the
   window: it runs once per arm before the sampler starts, and each measured iteration decodes
   from the cached KV prefix. A legacy generation-window report whose window includes
   per-iteration prompt prefill MUST say so in `measurement.window_note`.
2. **Machine-readable class.** Every measured report MUST declare
   `measurement.window_class`, with value `decode-only` or `legacy-generation-window`. The field
   MUST NOT be omitted for a measured report and MUST NOT be inferred from `measurement.window_note`
   prose. A measured report with no `window_class` is schema-valid at best but **not**
   protocol-conformant (the semantic validator fails closed); a value outside the two-member enum
   is schema-invalid. Reports without the field are **unclassified** and MUST NOT be pooled with
   decode-only runs.
3. The window definition and the output length MUST be stated with every energy claim —
   re-integrating one session over different windows moves its 64-token figure by up to
   12.5 percentage points.
4. A submission MAY attach whole-run power-trace sidecars (schema `1.3` or later) with phase markers
   (load → quantization → warm-up → measure → quality) so the window can be re-cut post hoc
   without re-running; this is RECOMMENDED. Under `dataset-eligible` the sidecar MUST carry the
   verifiable full-L0 fields (`sha256`, `bytes`, `sample_window`, `integral`) and match the bytes on disk.
5. **Protocol version.** A measured decode-only report MUST declare the top-level string
   `protocol_version` matching `^ecocompute-protocol/[0-9]+\.[0-9]+$` with version
   `ecocompute-protocol/1.2` or later, and its window class MUST match the protocol it claims to
   follow. The schema accepts any well-formed value (a malformed value is schema-invalid); the
   semantic validator fails closed when a decode-only report omits the field or claims a version
   older than `1.2` (a §4.4 protocol violation, not protocol-conformant). The legacy class is only
   for runs that actually re-prefilled inside every measured iteration, and legacy v1.1 reports
   may omit `protocol_version`; the `schema-1.4-r14` release and current `main` write
   `ecocompute-protocol/1.2` on every report they emit.

### 4.5 Report contents and validation — MUST {#s4-5-report-validation}

1. The report MUST contain the schema-required fields: GPU and architecture, driver,
   runtime/engine and version, model and `params_b`, precision, batch size, context length,
   J/token, tok/s, mean package watts, and the `software` block recording the full version set
   actually used.
2. A measured report MUST carry `measurement.window_class` (`decode-only` or
   `legacy-generation-window`; §4.4.2), and a decode-only report MUST also carry
   `protocol_version` `ecocompute-protocol/1.2` or later (§4.4.5).
3. The report MUST pass validation against `ecocompute-energy/1.2` or any later version (the live
   schema at time of issue is `1.4`; `1.4` validators accept `1.2`/`1.3` reports and `1.3` reports remain
   valid). See §5.
4. A run on a different stack from the published pins is real but MUST be flagged as not directly
   comparable (the `software` block diffs it; §6.2 governs pooling).

### 4.6 Thermal state — MUST {#s4-6-thermal-state}

1. The report MUST record a `thermal` block: the warm-up count and temperature at start, steady
   state, end and peak. The peak MUST be at least every recorded reading (start, steady, end).
2. Arms MUST be separated by an enforced cooldown; the arm order MUST be randomised or
   counterbalanced (this project's own data shows order and thermal state move results).
   A fixed order is a **deviation** that MUST be disclosed in the report's notes — it is
   real data, but reviewers will weight it accordingly.
3. Comparisons MUST be within one thermal mode, never across `cold` and `steady` (a hot card
   clocks lower and reports more energy per token).
4. A run that never settles MUST report `steady_state_reached: false` rather than pretending it
   did; a card without a temperature sensor MUST report `basis: "unavailable"` rather than
   inventing a value.
5. Sessions recorded before the `thermal` block existed (the 42 seed measurements, v1.1.0 dataset)
   have **unknown** thermal state — not cold. This is why the container default remains
   `--thermal_mode cold` and why their provenance says so.

### 4.7 Replication — SHOULD {#s4-7-replication}

1. Each configuration SHOULD be measured at least n = 2 in a reporting dataset (the main dataset's
   repeated trials carry CV < 2%).
2. The replication count MUST travel with the data: `n_trials` in `build/measured.csv`, `n` on
   every anchor in `curves.json`, and n rendered next to every displayed number. A single trial
   MUST be visually marked so no one mistakes one observation for a distribution.
3. Reports SHOULD state `n_session` and, where more than one physical card is involved,
   `n_card` separately (see §6.3).

### 4.8 Additional measurements — MAY {#s4-8-additional-measurements}

A submitter MAY measure under additional thermal modes (both `cold` and `steady`), batch sizes,
context lengths, token counts, runtimes (vLLM, TensorRT-LLM, SGLang) and quantization formats
(GPTQ, AWQ, FP8, `Q4_K_M`). Such measurements:

1. MUST be labelled separately (the workload fields say what they are), and
2. MUST NOT be pooled with the batch-1 single-stream anchors of the main dataset.

A submitter MAY additionally record the draft `environment` block (not yet in the live schema: power
limit, clocks, idle temperature, GPU UUID). This is OPTIONAL at v1.2 and RECOMMENDED for
Standard-candidate submissions (§5, level C): the 2026-09 two-card re-test found that power limit,
clock state and physical card identity were the three context fields whose absence cost the most
when reconstructing a session.

## 5. Validation and Compliance

**A conforming submission MUST pass schema validation AND the semantic checks of the `v1.1-core`
profile — the two are not the same thing.** The profile name is retained from v1.1; on current
`main` it includes the v1.2 §4.4.2 window-class requirement. The machine-readable contract is
[`schema/energy.schema.json`](https://github.com/hongping-zh/ecocompute-mlcube/blob/main/schema/energy.schema.json)
(JSON Schema draft-07) in the container repository, and the semantic checker is
[`tools/validate.py`](https://github.com/hongping-zh/ecocompute-mlcube/blob/main/tools/validate.py)
(`ecocompute validate --profile v1.1-core`). The schema sees structure (including the
`measurement.window_class` enum and the optional top-level `protocol_version` pattern); the
validator sees the cross-field MUSTs the schema cannot express (same-session FP16 baseline, the
window class declared for every measured report, the §4.4.5 protocol-version floor on a decode-only
report, thermal block present and honest, pin-mismatch flagging,
power/throughput consistency, thermal-peak sanity, model_format vs the precision label,
quality-block arithmetic, and — for `dataset-eligible` — verifiable full-L0 sidecars checked against
the files on disk). The reference implementation is the
[EcoCompute energy MLCube](https://github.com/hongping-zh/ecocompute-mlcube), which validates
every report it writes before emitting it, and whose test suite includes deliberately malformed
reports (missing `results`, `basis: "measured"` with a fallback source, mismatched scenario
labels, a measured report without `window_class`) that must fail. A schema change that lets any of
them pass is itself a bug.

**Regression tooling.** `tools/check_regression.py` grades a local measurement against the
published curves only when the report declares `measurement.window_class: "legacy-generation-window"`
and `measurement.window: "generation"`. A `decode-only` report or an unclassified report is
skipped with exit code 2 rather than compared against anchors fitted under another window; mixing
windows would grade the wrong quantity and produce false failures or false passes.

**Estimator surfaces.** The Python/JS estimator, the hosted REST API and both MCP surfaces label
every answer with `window_class: "legacy-generation-window"` and state in text and tool
descriptions that the curves are fitted to legacy generation-window anchors and are not comparable
to decode-only runs. The pinned Colab notebook writes `measurement.window_class: "decode-only"`
and `protocol_version: "ecocompute-protocol/1.2"` and validates against the pinned `schema-1.4-r14`
schema and validator, which require both fields. The released r13 schema and validator predate
both fields but accept additive properties, so those notebook reports still validate against the
pinned r13 artifacts as well.

"Valid" is not one binary. A report is graded at the highest level it satisfies, and each level
is checked by a different mechanism:

| Level | Name | Criteria | Checked by | May be used for |
|---|---|---|---|---|
| A | Schema-valid | Passes `ecocompute-energy/1.4` validation (1.3 remains valid); required keys present and consistent (version-conditional: at 1.3/1.4, `tokens_per_run`/`iterations`/`warmup`/`context_length`/`software` required; `sample_rate_hz` is the achieved rate, may be fractional, and must be ≥ 10 for conformance; `measurement.window_class`, when present, must be `decode-only` or `legacy-generation-window`; `protocol_version`, when present, must match `^ecocompute-protocol/[0-9]+\.[0-9]+$`) | the JSON schema | Chart overlay; browser-side comparison; archived as-is |
| B | Protocol-conformant (submittable) | A **plus** every §4 MUST: same-session FP16 baseline, `basis: measured`, `measurement_source: direct-nvml`, batch 1 / 256 tokens / warm-up recorded, full `software` version set, the measured report declares `measurement.window_class` (`decode-only` or `legacy-generation-window`; missing fails closed) and a decode-only report declares `protocol_version` `ecocompute-protocol/1.2` or later (missing or older fails closed), thermal state not violated (or violation disclosed), power/throughput consistent with the headline, thermal peak at least every recorded reading, `engine.model_format` consistent with the precision label, quality block arithmetic/provenance | the semantic validator (`--profile v1.1-core`) | Publication in `/replications/`, credited; enters the next dataset release after review |
| C | Dataset-eligible (Standard-candidate, draft) | B **plus** a verifiable full-L0 measure-window power-trace sidecar for every required arm (`sha256`/`bytes`/`sample_window`/`integral`, recomputed against the files on disk), achieved sample rate, complete `environment` block, and n ≥ 3 independent sessions or ≥ 2 physical cards for the configuration — cross-session/cross-card spread reported | validator (`--profile dataset-eligible`) **plus dataset-level review**; replication counts live in the build CSV, not in one report | Counted toward the v1.0 micro-standard bar |

Level-C criteria beyond level B are draft and tracked in the container issue tracker; the draft
`environment` block is not yet in the live schema or emitted by the container. The `thermal` block
has been emitted since r9/r10. Reports from before those blocks existed (including the maintainer's
own 2026-09-25 re-test) grade as schema-valid but not protocol-conformant, which the validator
states rather than hides. A report produced by the released `schema-1.4-r13` container states the
decode-only window only in `measurement.window_note` and has no `window_class` or `protocol_version`;
under v1.2 it is schema-valid but unclassified and not protocol-conformant. A report produced by
the `schema-1.4-r14` release or current `main` declares both fields and can reach protocol-conformant.

### 5.1 Pinned artifacts {#s5-1-pinned-artifacts}

The pins below are the `schema-1.4-r14` release artifacts (release commit `eb59786`; tag `schema-1.4-r14`
on the digest-pinning follow-up commit `6a3dcf4`) and, for reference, the released `schema-1.4-r13`
artifacts that the r13 image was built from. `schema-1.4-r14` is the first tagged release that writes and
enforces the v1.2 window class and protocol version. The pinned image digest
`ghcr.io/hongping-zh/ecocompute-mlcube@sha256:04667168955463e3e0d6cb078c741e1e6956c8f0c258326fc9581b3b45d6529e`
was CI-built from `eb59786` (run 50018242479, whose smoke test pulled and validated the built image) and is
pinned in `6a3dcf4`; a tag-triggered build from `6a3dcf4` is a distinct manifest (`:0.1.0`, `:sha-6a3dcf4`)
with identical runtime code, schema and validator. The r13 schema has no `additionalProperties` restriction
and the r13 validator ignores unknown keys, so a report that declares both additive fields still validates
against the pinned r13 artifacts even though those artifacts predate both fields.

| Artifact | Pin (2026-12-17, `schema-1.4-r14` release) |
|---|---|
| Report schema (`schema-1.4-r14`) | release [`schema-1.4-r14`](https://github.com/hongping-zh/ecocompute-mlcube/releases/tag/schema-1.4-r14) · commit `eb59786` · `schema/energy.schema.json` — SHA-256 `026f2ca8e4d1c837c43be13f028298531583a8bd2a0f85eefeae94e618c57408` over the LF blob (schema 1.4; additive `measurement.window_class` enum and optional top-level `protocol_version` string with pattern `^ecocompute-protocol/[0-9]+\.[0-9]+$`; also on current `main`) |
| Report schema (released r13) | release [`schema-1.4-r13`](https://github.com/hongping-zh/ecocompute-mlcube/releases/tag/schema-1.4-r13) · commit `98c0ae0` · SHA-256 `094bec1555f559ada7979bc0a47b0752388f74a237876d4156d0f07f632c7d0f` (predates `window_class` and `protocol_version`; accepts additive fields; 1.3 reports remain valid) |
| Semantic validator (`schema-1.4-r14`) | `tools/validate.py` — SHA-256 `db0763afe1998f5ba9ae9cde423c62c347845ffffc44039aa8b112863fc9c07f` over the LF blob (built-in stdlib schema checker; basis-relabel guard; strict §4.1.2 achieved-rate floor at 10.0 Hz with no tolerance; requires `measurement.window_class` for every measured report and `protocol_version` `ecocompute-protocol/1.2`+ on a decode-only report — missing, older or malformed fails closed; also on current `main`) |
| Semantic validator (released r13) | `tools/validate.py` at release [`schema-1.4-r13`](https://github.com/hongping-zh/ecocompute-mlcube/releases/tag/schema-1.4-r13) · commit `98c0ae0` · SHA-256 `e45dc4fb27cac67dfc268571835d6893c25547f326f46818c193befc78955eac` (predates the `window_class` and `protocol_version` checks; r12 checks retained: full-L0 per-arm targets, verifiable dataset sidecars with on-disk digest/byte checks, power/throughput consistency, thermal-peak sanity, `engine.model_format` vs precision and quality-block checks) |
| Reference container image | `ghcr.io/hongping-zh/ecocompute-mlcube@sha256:04667168955463e3e0d6cb078c741e1e6956c8f0c258326fc9581b3b45d6529e` (CI-built from `eb59786`, the `schema-1.4-r14` release commit, pinned in the tagged follow-up `6a3dcf4`; non-root default user; ships `tools/validate.py` and `schema/energy.schema.json`; measures the decode-only window, writes `measurement.window_class: "decode-only"` and `protocol_version: "ecocompute-protocol/1.2"`; a tag-triggered build from `6a3dcf4` is a distinct manifest with identical runtime code, schema and validator) |
| Historical container image (r13) | `ghcr.io/hongping-zh/ecocompute-mlcube@sha256:7a121484b95a912f5e03bcb298ebeda776dc4b531b7cbe87f448b48dcf49fb7d` (CI-built from `98c0ae0`, the `schema-1.4-r13` tag commit; measures the decode-only window and states it in `window_note` only; its reports predate `window_class` and `protocol_version` and are unclassified until rerun with `schema-1.4-r14` or current `main`) |
| Quickstart (`schema-1.4-r14`) | release asset `quickstart.sh` · SHA-256 `2d114e94412e9778932b0e2f181db07c7f078e32dc54427a9cc680144ca6bff4` (from commit `6a3dcf4`) · run with `ECOCOMPUTE_REF=schema-1.4-r14` · accepts `ECOCOMPUTE_IMAGE=<image@digest>` and `ECOCOMPUTE_BATCH_SIZE` (the site's `run.sh` wrapper exports the digest above by default) |
| Quickstart (historical r13) | release asset `quickstart.sh` · SHA-256 `13d276ac47cf6d17f3c438509e9af9f2d583090521277071416488491fb970d6` · run with `ECOCOMPUTE_REF=schema-1.4-r13` |
| SBOM | `sbom.cdx.json` (CycloneDX 1.6, from the pinned `requirements.lock.txt`) — published with the r14 release assets, identical bytes to the r13 SBOM (SHA-256 `4026d092e894ee4721632916413f2099495566d25e175a3d1207469531812300`) |

A claim of "protocol-conformant" against this document is a claim against the pinned `schema-1.4-r14`
artifacts above (release commit `eb59786`; the `schema-1.4-r14` tag tree at `6a3dcf4` differs only in the
image digest, release-pin notes and tests) or against a later tagged release that supersedes them with its
own pins. The `schema-1.4-r13` release artifacts remain valid historical artifacts but predate the v1.2
window-class and protocol_version requirements.

## 6. Versioning, Pooling and Comparability

### 6.1 Reports are never rewritten {#s6-1-reports-never-rewritten}

A `1.2` report stays `1.2`. If its numbers are re-derived (window re-cut, baseline recomputed),
the re-derivation is a **new artifact** with its own provenance entry, and the site changelog
records what moved and why. A measured report produced before `window_class` and `protocol_version`
existed is not relabelled in place; rerun it with a producer that writes the fields, or keep it
marked unclassified.

### 6.2 What invalidates a comparison {#s6-2-invalidates-comparison}

<a id="comparability"></a>

Two reports may both be valid yet not comparable. A pair is not comparable if it differs in:
software stack (quantization kernels move NF4/INT8 results between library versions), measurement
window, thermal mode, locked vs unlocked clocks/power, or any workload field (batch, tokens,
context). Supplementary sessions measured on a different stack MUST be archived separately and
MUST NOT be silently pooled into seed counts or fitted curves; versioning is by session archive
and the changelog says which counts, if any, a session entered.

Comparability classes for the measurement window:

- **Core class — decode-only, 2048-token prompt, `transformers` engine.** The `schema-1.4-r14`
  container and quickstart assets measure decode-only like current `main` and the pinned Colab
  notebook; the released r13 assets also measured decode-only but predate the machine-readable
  fields. A conforming decode-only report declares `measurement.window_class: "decode-only"`.
- **Legacy generation-window class.** The v1.1.0 anchors and the r12-and-earlier
  container/quickstart assets re-prefilled the prompt inside every measured iteration and
  included that prefill energy; a conforming legacy report declares
  `measurement.window_class: "legacy-generation-window"`.
- **Separate / exploratory classes.** Reports at `context_length != 2048`, with a
  non-`transformers` engine, or with any other workload difference are separate classes and MUST
  NOT be pooled with the core class.
- **Unclassified reports.** A measured report with no `measurement.window_class` (including
  reports emitted by the released `schema-1.4-r13` container or the r13 quickstart assets, which
  predate the field) MUST NOT be pooled with decode-only runs or treated as protocol-conformant.

A 2048-token decode-only run is **not directly comparable** with the v1.1.0 anchors or
r12-and-earlier legacy assets: both prompt length and measurement window differ, so it forms a
new comparability class until reference curves are refreshed under decode-only. Reference curves
fitted to the legacy anchors remain legacy until refreshed; the estimator, REST API and MCP
surfaces therefore return `window_class: "legacy-generation-window"` on every estimate. Decode-only
and legacy-generation-window measurements MUST NOT be pooled or plotted as directly comparable.

### 6.3 Card vs session identity {#s6-3-card-session}

The physical card (GPU UUID) and the session are different units of replication. A dataset that
says n = 3 for one configuration may contain three sessions on two physical cards — for questions
about the card population the effective sample is `n_card` = 2, not 3. Reports SHOULD state both
counts, and SHOULD NOT present a card-vs-session variance decomposition unless each card has at
least two sessions.

## 7. Limitations {#s7-limitations}

1. NVML reports GPU-package power only: CPU, DRAM, PSU losses and cooling are excluded.
2. Single-stream generation only (§1.2).
3. Curves fitted per architecture class pool cards of that class (the Ada class pools RTX 4090
   and RTX 4090D, which differ by roughly 20 percentage points at the same size).
4. Results are backend-specific: NF4 and INT8 here mean bitsandbytes NF4 and `LLM.int8()` at the
   versions recorded in each report. A statement like "INT8 cost energy at every size we tested"
   is a claim about that backend on those cards, not about INT8 as a format.
5. The published curves and anchors are legacy generation-window runs; decode-only reference
   curves have not been refitted yet. The `schema-1.4-r14` release and current `main` write
   `measurement.window_class` and `protocol_version`; reports from the released r13 container
   predate both fields and remain unclassified.
6. This is a research protocol, not a certified benchmark.

What would falsify the central claims this protocol produces: a measured run, from this container
or an equivalent NVML-based protocol, showing quantization saving energy below the published
crossover for that architecture, or costing energy above it. Such runs are published on the
replications page whether they agree or not.

## 8. Version Correspondence {#s8-version-correspondence}

For a reader who just needs to know what to run and cite *today*, the current snapshot is:

| Layer | Current version | DOI / release | Role |
|---|---|---|---|
| Protocol | v1.2 (site edition, 2026-12-17) | archived 2026-12-19 at [10.5281/zenodo.25410365](https://doi.org/10.5281/zenodo.25410365) (concept [10.5281/zenodo.25410364](https://doi.org/10.5281/zenodo.25410364)); archived v1.1 at [10.5281/zenodo.22958675](https://doi.org/10.5281/zenodo.22958675) | Normative requirements (decode-only default; machine-readable `window_class`; top-level `protocol_version`) |
| Report schema | `ecocompute-energy/1.4` | [schema-1.4-r14](https://github.com/hongping-zh/ecocompute-mlcube/releases/tag/schema-1.4-r14) SHA-256 `026f2ca8…18c57408` (also current `main`); historical [schema-1.4-r13](https://github.com/hongping-zh/ecocompute-mlcube/releases/tag/schema-1.4-r13) | Machine validation (r14 enforces `window_class` and the `protocol_version` floor; r13 predates `window_class` and `protocol_version`) |
| Container | schema-1.4-r14 | [GitHub release schema-1.4-r14](https://github.com/hongping-zh/ecocompute-mlcube/releases/tag/schema-1.4-r14) · software v1.0.0 [10.5281/zenodo.25402564](https://doi.org/10.5281/zenodo.25402564) · `ghcr.io/hongping-zh/ecocompute-mlcube@sha256:04667168955463e3e0d6cb078c741e1e6956c8f0c258326fc9581b3b45d6529e` | Executable measurement (decode-only; writes `measurement.window_class: "decode-only"` and `protocol_version: "ecocompute-protocol/1.2"`; the r13 container predates both fields) |
| Main dataset | v1.2.0 | [10.5281/zenodo.24709376](https://doi.org/10.5281/zenodo.24709376) | Published measurements (360+ configurations; legacy layer) |
| Decode-only layer | v1.0.0 | [10.5281/zenodo.25403148](https://doi.org/10.5281/zenodo.25403148) (concept [10.5281/zenodo.25403147](https://doi.org/10.5281/zenodo.25403147)) | First archived decode-only-layer session (2026-12-18 A800 r14 replication by [@bochencs](https://github.com/bochencs); separate comparability class, never pooled with legacy rows) |
| Supplement | RTX 4090 deep dive v3 | [10.5281/zenodo.22037483](https://doi.org/10.5281/zenodo.22037483) | Deep re-test (Ada): repeatability, paired perplexity |

> **Comparability note (2026-12-17):** the measurement window and prompt length both differ across
> classes. The v1.1.0 anchors and the r12-and-earlier container/quickstart assets are
> **legacy generation-window** runs: a nominal ~20-token prompt (before PR #22) was re-prefilled in
> every one of the 10 iterations and included in the reported energy. The `schema-1.4-r14` container
> and quickstart assets measure **decode-only** like current `main` and the pinned Colab notebook:
> the prompt is tiled or truncated to `context_length` (2048 by default) and prefilled once per arm
> outside the sampler, then 10 iterations decode 256 greedy tokens from the cached KV prefix. The
> `schema-1.4-r14` release writes `measurement.window_class: "decode-only"` and
> `protocol_version: "ecocompute-protocol/1.2"` on every measured report. A
> 2048-token decode-only run is **not directly comparable** with the v1.1.0 anchors or r12-and-earlier
> legacy assets — both prompt length and measurement window differ — so it forms a new comparability
> class until reference curves are refreshed under decode-only. Runs at `context_length ≠ 2048`,
> non-`transformers` engines, or legacy generation-window reports are exploratory / separate classes.
> The schema-1.4-r13 container and quickstart assets also measured decode-only but predate the
> machine-readable `measurement.window_class` field and top-level `protocol_version`; reports from
> them are unclassified until rerun with `schema-1.4-r14` or current `main`.

The layers above version independently; the detailed correspondence across protocol revisions follows. Each dataset release states, in its metadata, the protocol version its sessions were measured under.

| Protocol | Report schema | Thermal block | Environment block | Companion datasets (concept DOI) |
|---|---|---|---|---|
| v1.0 (implicit, 2026-07 seed sessions) | `ecocompute-energy/1.2` | absent (thermal state unknown) | absent | seed dataset v1.1.0 (archived) [10.5281/zenodo.19647290](https://doi.org/10.5281/zenodo.19647290) |
| v1.1 (archived 2026-09-25; [DOI 22958675](https://doi.org/10.5281/zenodo.22958675)) | `1.2`/`1.3` accepted, `1.4` live | **required** (§4.6) | draft, optional (§4.8) | main dataset v1.2.0 [24709376](https://doi.org/10.5281/zenodo.24709376) · RTX 4090 deep dive [22037483](https://doi.org/10.5281/zenodo.22037483) (concept [22019741](https://doi.org/10.5281/zenodo.22019741)) · RTX 5090 re-test [22855133](https://doi.org/10.5281/zenodo.22855133) |
| **v1.2 (this document, site edition; archived 2026-12-19, DOI 10.5281/zenodo.25410365)** | `1.4` with `measurement.window_class` and top-level `protocol_version` in the `schema-1.4-r14` release and on current `main`; released r13 `1.4` predates the fields | **required** (§4.6) | draft, optional (§4.8) | legacy-layer archives above · plus the decode-only layer v1.0.0 [10.5281/zenodo.25403148](https://doi.org/10.5281/zenodo.25403148) (concept [10.5281/zenodo.25403147](https://doi.org/10.5281/zenodo.25403147)) — the first archived decode-only files (2026-12-18 A800 r14 replication), a separate comparability class never pooled with the legacy layer |

Dataset DOIs and the protocol citation are separate. Each dataset release states, in its metadata,
the protocol version its sessions were measured under; the table above is the normative
correspondence.

## 9. Acknowledgments {#s9-acknowledgments}

The protocol is only useful if people other than its maintainer can run it. Each independent
replication — an `energy.json` produced by someone else's hardware, electricity and time — is
acknowledged here, in arrival order:

- **@gkgo** — first independent replication (2026-08): TinyLlama-1.1B in NF4 on an
  RTX 3050 Ti Laptop GPU (Ampere), Windows, NVML package power, with a paired perplexity that
  matches the maintainer's own RTX 4090 run to four decimals.
  [Submission](https://github.com/hongping-zh/ecocompute-mlcube/issues/15) ·
  [gallery entry](https://quantenergy.tech/replications/).

*Reserved:* the first replication on a GPU architecture absent from the maintainer's own set
(dataset v1.2.0 covers Turing, Ada Lovelace, Ampere, Blackwell — e.g. Hopper, or any
architecture not listed there) will be named here in a separate line. That slot is still open;
the first replication above is an Ampere laptop card, and Ampere is in the maintainer's set.

This section is non-normative and grows as replications arrive. The Zenodo snapshot of v1.1
carries the version frozen at its publication date; the live count of independent replications
and the current contributor list are maintained at `quantenergy.tech/replications/`.

## 10. References {#s10-references}

- Bradner, S., "Key words for use in RFCs to Indicate Requirement Levels", BCP 14, RFC 2119.
- Leiba, B., "Ambiguity of Uppercase vs Lowercase in RFC 2119 Key Words", BCP 14, RFC 8174.
- NVIDIA Management Library (NVML), as exposed by `nvidia-ml-py`.
- EcoCompute energy MLCube (reference implementation):
  `github.com/hongping-zh/ecocompute-mlcube` (Apache-2.0).
- Report schema: `ecocompute-mlcube/schema/energy.schema.json` (JSON Schema draft-07).
- Website and evidence: `quantenergy.tech`.
- Preprint: "Weight-Only Quantization Does Not Always Save Energy: An Empirical Study of LLM
  Inference Across NVIDIA GPU Platforms", SSRN #6854700
  ([archived: 10.5281/zenodo.21066652](https://doi.org/10.5281/zenodo.21066652)).

## Appendix A. Relationship to the Website {#appendix-a-website}

The site `quantenergy.tech` is organised in four layers, of which this document is the normative
core:

| Layer | URL | Role |
|---|---|---|
| Spec (this document) | `/spec/` | The protocol itself |
| Spec guide | `/method/` | Human-readable guide: requirements walkthrough, number glossary, contribution flow |
| Machine contract | `/schema/` | The JSON schema, compliance levels, migration rules |
| Evidence | `/measured/` | Every measured number, its n, its stack and its DOI |
| Updates | `/changelog/` | What changed, in what order, and why |
| Findings | `/blog/` | Exploratory write-ups; not counted in the coverage matrix |

*Issued 2026-12-17 · EcoCompute is an independent research project by Hongping Zhang
([ORCID 0009-0000-2529-4613](https://orcid.org/0009-0000-2529-4613)). This document is licensed
CC BY 4.0.*

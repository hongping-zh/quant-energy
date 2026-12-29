#!/usr/bin/env python3
"""Build data/index.json: a machine-readable index of every open data file.

The site publishes its measurement sessions as CSVs under data/ with the prose
context in data/README.md. This script adds the machine-readable layer: one
entry per file with its title, GPU, session date, measurement window, archive
DOI, and live file stats (rows, bytes, sha256) — so a script (or a reviewer)
can discover and compare datasets without parsing the README.

The measurement window is recorded per file because it is load-bearing: the
2026-09 window-unification re-analysis showed the choice of window alone moves
a short-output energy delta by ~13 points. Two rules from that analysis are
encoded here:

  * every entry states its window, and entries with different windows are not
    comparable to each other;
  * the bitsandbytes container rows are the legacy container *generation*
    window — NVML sampling starts after the model is loaded, quantized and
    warmed up (ecocompute-mlcube entrypoint.py, measure_once), and each of the
    10 iterations re-runs the prompt prefill inside the window. That is the
    legacy protocol still shipped in schema-1.4-r12 and earlier; the
    schema-1.4-r13/r14 container/quickstart assets, current main and the pinned
    Colab notebook measure decode-only (prompt prefilled once per arm outside
    the sampler) and form a separate comparability class. Earlier prose on this
    site called these rows "whole-process"; the container source shows that
    label was wrong.

Schema 1.1 (2026-12-17) makes the layer split machine-readable:

  * `layer` is `legacy` (everything published before the decode-only cut:
    v1.1.0 anchors, r12-and-earlier container/quickstart sessions and the
    standalone/llama.cpp studies) or `decode-only` (schema-1.4-r13/r14
    container, current main, pinned Colab notebook; first archived session:
    the 2026-12-18 A800 r14 replication);
  * `comparability_class` names the exact window/workload rule inside a
    layer, so a legacy table can never masquerade as decode-only (the
    llama.cpp "decode-only by differencing" study is its own historical class);
  * `version_correspondence` maps each layer to its protocol text, report
    schema, container assets and dataset DOIs.

Fail loudly if a file appears under data/ without curated metadata or without a
comparability class, so the index can never silently drift out of date.

    python3 build/make_data_index.py
"""
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = "https://quantenergy.tech"
LICENSE = "CC BY 4.0"

# ---------------------------------------------------------------------------
# Data layers and comparability classes (schema 1.1, 2026-12-17).
# A layer is the top-level split a reader must never pool across; a class is
# the exact window/workload rule inside a layer. Every indexed file names
# exactly one class, and the class fixes its layer.
# ---------------------------------------------------------------------------
LAYER_INFO = {
    "legacy": {
        "label": "Legacy layer (pre-r13)",
        "status": "historical",
        "summary": (
            "Everything published before the decode-only cut: v1.1.0 anchors, "
            "r12-and-earlier container/quickstart sessions, and standalone or "
            "llama.cpp studies. The dominant class is the legacy container "
            "generation window (per-iteration prompt prefill inside the "
            "window); every file also names its own comparability_class. Never "
            "pool with the decode-only layer."
        ),
        "not_comparable_with": ["decode-only"],
    },
    "decode-only": {
        "label": "Decode-only layer (schema-1.4-r13 onward)",
        "status": "current",
        "summary": (
            "Measurements from the decode-only protocol: schema-1.4-r13/r14 "
            "container/quickstart assets, current main and the pinned Colab "
            "notebook. Prompt tiled/truncated to context_length 2048 (clamped "
            "to the model maximum) and prefilled once per arm outside the "
            "sampler, then 10 iterations x 256 greedy tokens decoded from the "
            "cached KV prefix. Separate comparability class from the legacy "
            "layer: never scored against the legacy generation-window curve "
            "and never folded into coverage_matrix.csv. First archived session "
            "under data/: the 2026-12-18 A800 r14 replication (three trials), "
            "archived as the decode-only layer v1.0.0 (DOI "
            "10.5281/zenodo.25403148, concept 10.5281/zenodo.25403147)."
        ),
        "not_comparable_with": ["legacy"],
    },
}

COMPARABILITY_CLASSES = {
    "legacy-generation-window": {
        "layer": "legacy",
        "label": "Legacy container generation window (per-iteration prompt prefill)",
        "summary": (
            "The v1.1.0 anchors, r12-and-earlier container/quickstart assets and "
            "the pre-r13 supplementary sessions: NVML sampling starts after "
            "load, quantization and warm-up, and each of the 10 iterations "
            "re-runs the prompt prefill inside the window. Comparable only "
            "with other runs of this class; never pooled with decode-only-2048."
        ),
        "prefill_inside_window": True,
    },
    "legacy-rollup": {
        "layer": "legacy",
        "label": "Derived roll-up over legacy-layer sessions",
        "summary": (
            "Not a primary measurement: a table or report derived from "
            "legacy-layer sessions (and, for coverage_matrix.csv, the llama.cpp "
            "generation-window re-cut row). Its rows inherit the limitations of "
            "their source classes and are not comparable with decode-only-2048."
        ),
    },
    "generation-only-standalone": {
        "layer": "legacy",
        "label": "Standalone generation-only track (torchao FP8)",
        "summary": (
            "The 2026-09-20 torchao FP8 script with its own same-run FP16 "
            "baselines and a generation-only window; comparable inside that "
            "file only, not with the bitsandbytes rows or decode-only-2048."
        ),
    },
    "llama-cpp-decode-only-differenced": {
        "layer": "legacy",
        "label": "llama.cpp decode-only by differencing E(576)-E(64)",
        "summary": (
            "The 2026-09 llama.cpp GGUF study: one 576-token generation per "
            "run, weight-load term differenced out. Despite the local "
            "'decode-only' label it is a different runtime and workload shape, "
            "not the schema-1.4-r13 container decode-only class."
        ),
    },
    "llama-cpp-multi-window": {
        "layer": "legacy",
        "label": "llama.cpp session re-cut over three windows",
        "summary": (
            "The 2026-09-03 llama.cpp runs re-integrated whole-process, "
            "generation-only and decode-only side by side; a window-comparison "
            "artefact, not a session to pool with either layer."
        ),
    },
    "full-run-power-trace": {
        "layer": "legacy",
        "label": "Full-run power traces (re-cuttable)",
        "summary": (
            "Raw per-run llama.cpp power traces covering the whole process; the "
            "window can be re-cut post hoc, so the trace itself belongs to no "
            "single window class."
        ),
    },
    "decode-only-2048": {
        "layer": "decode-only",
        "label": "Decode-only (schema-1.4-r13/r14 / current main / pinned Colab)",
        "summary": (
            "Prompt tiled/truncated to context_length 2048 (clamped to the "
            "model maximum) and prefilled once per arm outside the sampler, "
            "then 10 iterations x 256 greedy tokens decoded from the cached KV "
            "prefix. Comparable only with runs of this class at the same "
            "context_length and engine class; first archived files under "
            "data/ are the 2026-12-18 A800 r14 replication (three trials, "
            "15 files)."
        ),
        "prefill_inside_window": False,
    },
}

# Files that live under data/ but are not datasets (index/README themselves).
NON_DATA_FILES = {"README.md", "index.json"}

# ---------------------------------------------------------------------------
# Curated metadata. Every *.csv / *.json under data/ (recursively) must appear
# here exactly once, or the build fails. `path` is repo-relative.
# ---------------------------------------------------------------------------
FILES = [
    # --- derived roll-up -----------------------------------------------------
    {
        "path": "data/coverage_matrix.csv",
        "title": "Coverage matrix: every measurement on one grid",
        "kind": "roll-up",
        "description": (
            "Not a session: a derived roll-up of the legacy-layer session files "
            "here, build/measured.csv and the legacy-generation-window reports in "
            "data/replications/ (measured basis only; decode-only-layer reports are "
            "a separate comparability class and are excluded), aggregated into "
            "(quantization method x GPU architecture) x model size. "
            "One row per non-empty cell with unweighted mean, full min-max range, "
            "measurement count, cards involved, thermal mode, provenance (maintainer "
            "or @handle + issue link), and paired mean delta-perplexity where it "
            "exists. Starts with reproducibility header lines: generated_at, "
            "source_commit, schema_version."
        ),
        "gpu": None,
        "gpu_arch": None,
        "session_date": "2026-09-09",
        "measurement_window": "generation-only (bnb rows legacy per-iteration prefill; llama.cpp re-cut)",
        "window_note": (
            "Every cell is on the generation window (the file name keeps its original "
            "date): the bitsandbytes rows are the legacy container window (sampling "
            "starts after load, quantization and warm-up, and each of the 10 iterations "
            "re-runs the prompt prefill inside the window), and since 2026-09-24 the "
            "llama.cpp row is re-cut from its archived 100 Hz power traces (see "
            "rtx4090_llamacpp_window_comparison_2026-09-24). Current main, the "
            "schema-1.4-r13/r14 container/quickstart assets and the pinned Colab "
            "notebook measure decode-only (prompt prefilled once per arm outside the "
            "sampler) and form a separate comparability class until the reference "
            "curves are refreshed; decode-only reports in data/replications/ (the "
            "2026-12-18 A800 r14 replication is the first) are excluded from this "
            "matrix. The llama.cpp row is still listed "
            "separately because it is a different runtime and workload shape (1x576 "
            "tokens vs 10x256), not a different denominator."
        ),
        "doi": None,
        "regenerate": "python3 build/make_coverage_matrix.py",
    },
    {
        "path": "data/measured.csv",
        "title": "measured.csv (basis-labelled): input for the paper's tables and figures",
        "kind": "roll-up",
        "description": (
            "The measured.csv the manuscript's table/figure scripts "
            "(build/make_tables.py, build/make_figures.py) consume: the site's "
            "fitted-curve anchors plus the supplementary sessions the paper "
            "tables quote, each row carrying a basis label (28 measured, 1 "
            "estimated - the INT8 row whose FP16 baseline was back-derived "
            "because the report itself was not kept) and explicit n/trial "
            "notes. Derived from build/measured.csv and the archived sessions; "
            "not an independent measurement."
        ),
        "gpu": None,
        "gpu_arch": None,
        "session_date": "2026-11-30",
        "measurement_window": "legacy generation-window (see per-row notes; pre-2026-12 runs re-prefilled each iteration)",
        "doi": "10.5281/zenodo.24709376",
        "regenerate": None,
    },
    # --- RTX 4090, llama.cpp window comparison --------------------------------
    {
        "path": "data/rtx4090_llamacpp_window_comparison_2026-09-24.csv",
        "title": "RTX 4090 llama.cpp session, re-cut over three windows (per run)",
        "kind": "session",
        "description": (
            "The 45 runs of the 2026-09-03 v2 session re-integrated over three "
            "measurement windows: whole-process (NVML hardware counter), generation "
            "window (counter energy allocated by the 100 Hz trace, cut where power "
            "leaves the ~70 W load plateau at 0.5x run-max, sustained), and the "
            "published decode-only differenced figure. Thresholds 0.40/0.55/0.60 "
            "carried per run. Built by build/make_window_comparison.py, which "
            "asserts the whole-process and decode-only columns reproduce the "
            "published summary before writing anything."
        ),
        "gpu": "RTX 4090",
        "gpu_arch": "ada",
        "session_date": "2026-09-24",
        "measurement_window": "three windows side by side (whole-process / generation / decode-only)",
        "window_note": (
            "The window choice is worth ~11-13 points at 64 output tokens "
            "(whole-process -57.8/-55.2 vs generation -68.6/-67.7) and ~2 points at "
            "576 (-61.0/-61.4 vs -62.9/-63.1). The excluded load phase is 193-478 J, "
            "57-78% of a 64-token run but 12-21% of a 576-token run. State the "
            "window AND the output length with every energy claim."
        ),
        "doi": "10.5281/zenodo.22295184",
        "companion_of": "data/rtx4090_llamacpp_window_comparison_2026-09-24.summary.csv",
        "regenerate": "python3 build/make_window_comparison.py",
    },
    {
        "path": "data/rtx4090_llamacpp_window_comparison_2026-09-24.summary.csv",
        "title": "RTX 4090 llama.cpp session, window comparison summary",
        "kind": "summary",
        "description": (
            "Per arm and output length: mean energies per window and Q4_0-vs-F16 "
            "percentages for all of them - whole-process counter, generation window "
            "at thresholds 0.40/0.50/0.55/0.60, and the decode-only differenced "
            "figure. The 0.40 column is flagged as not meaningful for the 64-token "
            "Q4_0 arms (their ~150 W peak puts 0.4x max below the load plateau)."
        ),
        "gpu": "RTX 4090",
        "gpu_arch": "ada",
        "session_date": "2026-09-24",
        "measurement_window": "three windows side by side (whole-process / generation / decode-only)",
        "doi": "10.5281/zenodo.22295184",
    },
    # --- RTX 4090, bitsandbytes NF4 3B re-test, 2026-09-24/25 ------------------
    {
        "path": "data/rtx4090_bnb_2026-09-25.csv",
        "title": "RTX 4090 bitsandbytes NF4 re-test of the 3B crossover anchor, per-trial",
        "kind": "session",
        "description": (
            "Qwen2.5-3B NF4 vs FP16, three independent trials on two physical RTX "
            "4090 cards (trial A on GPU-7c81f257; B and C on GPU-ccb89dd1, after the "
            "rental instance migrated hosts across the trial-A restart): +3.5 / "
            "+0.7 / +0.5%, mean +1.6%. Confirms the July +0.8% break-even anchor at "
            "3B on Ada, closes the -15.1% paired-session reading as an outlier, and "
            "shows the RTX 5090 stack flip did not reproduce on Ada. Current stack "
            "(torch 2.14.0 / CUDA 13.0 / bitsandbytes 0.50.2 - the same versions as "
            "the RTX 5090 2026-09-20 session, deliberately), schema 1.3 reports with "
            "power-trace sidecars, 28 C cold starts, no locked clocks or power caps. "
            "Kept out of build/measured.csv on purpose: single-version, no pooling."
        ),
        "gpu": "RTX 4090",
        "gpu_arch": "ada",
        "session_date": "2026-09-25",
        "measurement_window": "legacy generation-window (container, per-iteration prefill)",
        "window_note": (
            "NVML sampling starts after load, quantization and warm-up; each of the 10 "
            "iterations re-runs the prompt prefill inside the window (legacy "
            "generation-window protocol; current main and the schema-1.4-r13 "
            "container/quickstart assets measure decode-only and are a separate "
            "comparability class); idle not subtracted. Whole-run power-trace "
            "sidecars exist for all six arms "
            "(3 trials x NF4+FP16), so any window can be re-cut post hoc. Trial B's "
            "nvidia-smi power-state log was captured post hoc on the same card "
            "(the pre-run capture was skipped by mistake); clocks and power caps "
            "are card-level defaults either way, not session-tuned."
        ),
        "doi": None,
        "companion_of": "data/rtx4090_bnb_2026-09-25.summary.csv",
        "regenerate": "python3 build/make_rtx4090_bnb_csv.py <unpacked_bundle_dir> data",
    },
    {
        "path": "data/rtx4090_bnb_2026-09-25.summary.csv",
        "title": "RTX 4090 bitsandbytes NF4 3B re-test, per-card summary",
        "kind": "summary",
        "description": (
            "Per card and overall: mean/min/max vs-FP16, absolute energies, power "
            "and throughput. Same-card session spread (B vs C on card-2) is 0.2 pp "
            "while the card-to-card gap (A vs B) is 2.8 pp - an order of magnitude "
            "apart, and the first quantitative evidence on this site for the "
            "'multiple physical cards per architecture' v1.0 requirement."
        ),
        "gpu": "RTX 4090",
        "gpu_arch": "ada",
        "session_date": "2026-09-25",
        "measurement_window": "legacy generation-window (container, per-iteration prefill)",
        "doi": None,
    },
    # --- repeatability ledger, derived ----------------------------------------
    {
        "path": "data/uncertainty_report_2026-09-25.csv",
        "title": "Repeatability ledger: how many sessions and cards sit behind each cell",
        "kind": "roll-up",
        "description": (
            "Derived, not a session: one row per measured configuration with the number "
            "of sessions and physical cards behind it, the observed min-max spread, the "
            "scope of that spread (within-session replicates / across-restart sessions / "
            "across-cards sessions / single trial) and its status against the v1.0 bar "
            "of >= 3 sessions or >= 2 cards. Exactly one configuration currently meets "
            "the bar - RTX 4090 Qwen2.5-3B NF4, n=3 across two cards, spread 3.0 pp - "
            "everything else is still pending, most of it at n=1 or at n=2 within one "
            "session. Read it as a to-do list of what needs repeating, not as error bars."
        ),
        "gpu": None,
        "gpu_arch": None,
        "session_date": "2026-09-25",
        "measurement_window": "generation-only (mostly legacy container window, per-iteration prefill)",
        "window_note": (
            "Derived ledger over the published sessions, whose bitsandbytes rows use "
            "the legacy container generation window (per-iteration prompt prefill "
            "inside the window); decode-only runs on current main and in the "
            "schema-1.4-r13 container/quickstart assets are a separate comparability "
            "class."
        ),
        "doi": None,
        "regenerate": "python3 build/make_uncertainty_report.py",
    },
    # --- RTX 4090 anchor session measured on a third software stack, 2026-09-30 --
    {
        "path": "data/rtx4090_anchor_2026-09-30.csv",
        "title": "RTX 4090 anchors re-measured on the 2026-07-24 stack, per run",
        "kind": "session",
        "description": (
            "Qwen2-1.5B and Qwen2-7B at FP16 / NF4 / INT8, two trials per arm on one "
            "RTX 4090 — the four cells this site already had anchors for, re-measured "
            "on the same software stack those anchors came from: torch 2.4.1+cu121 / "
            "transformers 4.46.3 / bitsandbytes 0.45.5 / accelerate 1.0.1 — the "
            "versions recorded for the 2026-07-24 RTX 4090 session that supplies the "
            "Ada rows in build/measured.csv (Python version not recorded in this "
            "archive). Every report carries matches_reference_pins: false; "
            "that flag compares against the container image's default pins (bnb 0.43.3, "
            "what the 2026-08 sessions used), not against the July rows this repeats. "
            "Read as the same-stack repeat it is: against July, NF4 1.5B moves +15.11% "
            "-> +22.6% and INT8 1.5B +180.73% -> +197.05%, while NF4 7B -28.46% -> "
            "-28.25% and INT8 7B +49.54% -> +50.75% agree within 1.2 points. The "
            "trial-to-trial ranges inside this session are 0.1-4.5 pp and the FP16 "
            "baselines agree to 0.26% (1.5B) and 0.50% (7B). The reports are schema 1.3, "
            "schema-valid but NOT protocol-conformant: they carry no window, decoding or "
            "arm-order record (the arm order below is recovered from timestamps, "
            "FP16 -> NF4 -> INT8, fixed, not randomized). Card identity and start "
            "temperature come from a single environment snapshot, not per-run logs. "
            "Kept out of build/measured.csv and the coverage matrix on purpose: folding "
            "repeats into either changes published numbers and is a separate, visible "
            "decision."
        ),
        "gpu": "RTX 4090",
        "gpu_arch": "ada",
        "session_date": "2026-09-30",
        "measurement_window": "legacy generation-window (container, per-iteration prefill)",
        "window_note": (
            "NVML sampling starts after load, quantization and warm-up; each iteration "
            "re-runs the prompt prefill inside the legacy container generation window "
            "(current main and the schema-1.4-r13 container/quickstart assets measure "
            "decode-only, a separate comparability class). No "
            "power-trace sidecar exists for these runs, so unlike the 2026-09-24 "
            "window-comparison session this window cannot be re-cut post hoc."
        ),
        "doi": None,
        "companion_of": "data/rtx4090_anchor_2026-09-30.summary.csv",
        "regenerate": "python3 build/make_rtx4090_anchor_csv.py <unpacked_bundle_dir> data",
    },
    {
        "path": "data/rtx4090_anchor_2026-09-30.summary.csv",
        "title": "RTX 4090 anchor re-measurement on a third stack, per cell",
        "kind": "summary",
        "description": (
            "One row per (model, precision) cell at n=2: mean/min/max vs-FP16 and the "
            "trial-to-trial range - 4.5 pp for INT8 1.5B, 0.6 pp for NF4 1.5B, 1.3 pp "
            "for INT8 7B, 0.1 pp for NF4 7B - plus paired delta-perplexity (NF4 costs "
            "+6.9% at 1.5B and +12.1% at 7B; INT8 +0.48% and +1.07%)."
        ),
        "gpu": "RTX 4090",
        "gpu_arch": "ada",
        "session_date": "2026-09-30",
        "measurement_window": "legacy generation-window (container, per-iteration prefill)",
        "doi": None,
    },
    # --- RTX 5090, 2026-09-19/20 ---------------------------------------------
    {
        "path": "data/rtx5090_bnb_2026-09-20.csv",
        "title": "RTX 5090 bitsandbytes session, per-run (NF4/INT8, 0.5-7B)",
        "kind": "session",
        "description": (
            "Five models from 0.5B to 7B on one RTX 5090 (Blackwell, 32 GB, driver "
            "580.76.05), NF4 and INT8 against a per-session FP16 baseline, run twice "
            "with a full instance restart between sessions A and B, so every cell is "
            "n=2 across restarts. 256 tokens x 10 iterations, 2 warm-ups, greedy, "
            "NVML at 10 Hz, ecocompute-energy/1.1 reports. The 1.1B model is "
            "TinyLlama-1.1B-intermediate-step-1431k-3T (not the Chat variant)."
        ),
        "gpu": "RTX 5090",
        "gpu_arch": "blackwell",
        "session_date": "2026-09-20",
        "measurement_window": "legacy generation-window (container, per-iteration prefill)",
        "window_note": (
            "NVML sampling starts after the model is loaded, quantized and warmed up; "
            "each of the 10 iterations re-runs the ~10-token prompt prefill inside the "
            "window (legacy generation-window protocol; current main and the "
            "schema-1.4-r13 container/quickstart assets measure decode-only and are "
            "a separate comparability class); idle power is not "
            "subtracted. Earlier site prose called these rows whole-process; the "
            "container source shows load and quantization are outside the sampling "
            "window."
        ),
        "doi": "10.5281/zenodo.22855133",
        "companion_of": "data/rtx5090_bnb_2026-09-20.summary.csv",
        "regenerate": "python3 build/make_rtx5090_csv.py <unpacked_reports_dir> data",
    },
    {
        "path": "data/rtx5090_bnb_2026-09-20.summary.csv",
        "title": "RTX 5090 bitsandbytes session, A-vs-B summary",
        "kind": "summary",
        "description": (
            "Session A vs session B per cell: vs-FP16 percentages, absolute energies, "
            "throughputs and delta-perplexity. Across the ten cells |A-B| averages "
            "2.1 pp and peaks at 5.2 pp (INT8 3B); NF4 cells agree within 1.9 pp. "
            "That is the restart noise floor to attach to any single cell."
        ),
        "gpu": "RTX 5090",
        "gpu_arch": "blackwell",
        "session_date": "2026-09-20",
        "measurement_window": "legacy generation-window (container, per-iteration prefill)",
        "doi": "10.5281/zenodo.22855133",
    },
    {
        "path": "data/rtx5090_fp8_torchao_2026-09-20.csv",
        "title": "RTX 5090 FP8 (torchao) track, per-cell",
        "kind": "session",
        "description": (
            "Same card, different track: standalone bench_fp8_rtx5090.py with torchao "
            "0.18.0, weight-only and dynamic act+weight FP8, three samples per cell, "
            "own same-run FP16 baseline. Both FP8 paths cost energy at every size "
            "because they decode 2-6x slower than FP16. One 1.1B weight-only cell "
            "generated only 177 of 768 tokens (flagged short_generation)."
        ),
        "gpu": "RTX 5090",
        "gpu_arch": "blackwell",
        "session_date": "2026-09-20",
        "measurement_window": "generation-only (standalone script)",
        "window_note": (
            "Energy measured over generation only, with model load and quantize_() "
            "excluded and idle power not subtracted. Its percentages are comparable "
            "inside this file and nowhere else - including against the bitsandbytes "
            "rows of the same date, whose window shape differs (10x256 tokens with "
            "per-iteration prefill)."
        ),
        "doi": "10.5281/zenodo.22855133",
    },
    # --- RTX 4090, llama.cpp --------------------------------------------------
    {
        "path": "data/rtx4090_llamacpp_gguf_v2_2026-09-03.csv",
        "title": "RTX 4090 llama.cpp GGUF session v2, per-run (the one to quote)",
        "kind": "session",
        "description": (
            "One rented RTX 4090 (Ada, 450 W), llama.cpp b10643, Llama-3.1-8B-Instruct, "
            "three GGUF files (F16, Q4_0 ours, Q4_0 the MLPerf Client v2.0 file) x three "
            "output lengths (64/320/576) x five replicates = 45 runs, randomized order, "
            "forced cooldown to idle before every run. Energy is the NVML hardware "
            "energy counter over the whole llama-cli process; a 100 Hz power trace was "
            "recorded alongside as a cross-check."
        ),
        "gpu": "RTX 4090",
        "gpu_arch": "ada",
        "session_date": "2026-09-03",
        "measurement_window": "decode-only (differenced E(576)-E(64))",
        "window_note": (
            "The summary figures difference out the weight-load term; the per-run CSV "
            "also carries the undifferenced whole-process columns (process_energy_j), "
            "and the raw traces under data/llamacpp_v2_traces/ allow any window to be "
            "re-cut (see the window-comparison file). The load phase is 57-78% of a "
            "64-token run but only 12-21% of a 576-token run: window and output "
            "length must be stated together."
        ),
        "doi": "10.5281/zenodo.22295184",
        "companion_of": "data/rtx4090_llamacpp_gguf_v2_2026-09-03.summary.csv",
        "regenerate": "python3 build/make_llamacpp_v2_csv.py <archive_dir> data",
    },
    {
        "path": "data/rtx4090_llamacpp_gguf_v2_2026-09-03.summary.csv",
        "title": "RTX 4090 llama.cpp GGUF session v2, summary",
        "kind": "summary",
        "description": (
            "Per-arm decode-only energy, throughput, decode power, delta-vs-F16 and "
            "perplexity. Q4_0 saves 62-63% per token while drawing MORE power than F16 "
            "(296-319 W vs 273 W) - the saving is throughput, not lower power."
        ),
        "gpu": "RTX 4090",
        "gpu_arch": "ada",
        "session_date": "2026-09-03",
        "measurement_window": "decode-only (differenced E(576)-E(64))",
        "doi": "10.5281/zenodo.22295184",
    },
    {
        "path": "data/rtx4090_llamacpp_gguf_2026-08-31.csv",
        "title": "RTX 4090 llama.cpp GGUF first pass, per-run (superseded)",
        "kind": "session",
        "description": (
            "The provisional first pass: 18 runs, fixed F16-ours-MLPerf order, no "
            "cooldown (16 of 18 runs started on 145-248 W of tail from the previous "
            "run), unverified token counts. Superseded by the v2 session above and "
            "kept published so the correction is auditable."
        ),
        "gpu": "RTX 4090",
        "gpu_arch": "ada",
        "session_date": "2026-08-31",
        "measurement_window": "decode-only (differenced E(576)-E(64))",
        "superseded_by": "data/rtx4090_llamacpp_gguf_v2_2026-09-03.csv",
        "doi": None,
    },
    {
        "path": "data/rtx4090_llamacpp_gguf_2026-08-31.summary.csv",
        "title": "RTX 4090 llama.cpp GGUF first pass, summary (superseded)",
        "kind": "summary",
        "description": (
            "Per-arm summary of the provisional session; the v2 rerun moved the "
            "headline by about 1.7 points. Read as a record of the first pass, not "
            "as current numbers."
        ),
        "gpu": "RTX 4090",
        "gpu_arch": "ada",
        "session_date": "2026-08-31",
        "measurement_window": "decode-only (differenced E(576)-E(64))",
        "superseded_by": "data/rtx4090_llamacpp_gguf_v2_2026-09-03.summary.csv",
        "doi": None,
    },
    # --- RTX 4090, bitsandbytes container -------------------------------------
    {
        "path": "data/rtx4090_paired_energy_quality_2026-08-19.csv",
        "title": "RTX 4090 paired energy+quality session (5 sizes x NF4/INT8)",
        "kind": "session",
        "description": (
            "Ten measured configurations from one RTX 4090 session via "
            "ecocompute-mlcube (schema 1.1), each row carrying its own FP16 energy "
            "baseline AND teacher-forcing perplexity for both the quantized model and "
            "the baseline, from the same run. n=1 per configuration; no thermal block "
            "(added later in schema 1.2), so thermal state is unknown - do not "
            "difference against steady-thermal runs."
        ),
        "gpu": "RTX 4090",
        "gpu_arch": "ada",
        "session_date": "2026-08-19",
        "measurement_window": "legacy generation-window (container, per-iteration prefill)",
        "window_note": (
            "NVML sampling starts after load, quantization and warm-up; each of the "
            "10 iterations re-runs the ~10-token prompt prefill inside the legacy "
            "container generation window (current main and the schema-1.4-r13 "
            "container/quickstart assets measure decode-only, a separate "
            "comparability class); idle not subtracted. Earlier site prose "
            "called this whole-process; the container source shows otherwise."
        ),
        "doi": "10.5281/zenodo.22037483",
    },
    {
        "path": "data/rtx4090_int8_repeats_2026-08-20.csv",
        "title": "RTX 4090 INT8 repeat session, per-run (n=3 per size)",
        "kind": "session",
        "description": (
            "The same INT8 configurations run three times each on the same instance "
            "the day after the paired session, to size run-to-run noise: CV of "
            "delta-E% is 0.6-3.9%, thirty to fifty times smaller than the "
            "cross-session gap. Absolute joules drifted 12-17% lower overnight while "
            "delta-E% held - compare FP16-normalised deltas, not absolute joules."
        ),
        "gpu": "RTX 4090",
        "gpu_arch": "ada",
        "session_date": "2026-08-20",
        "measurement_window": "legacy generation-window (container, per-iteration prefill)",
        "doi": "10.5281/zenodo.22037483",
        "companion_of": "data/rtx4090_int8_repeats_2026-08-20.summary.csv",
    },
    {
        "path": "data/rtx4090_int8_repeats_2026-08-20.summary.csv",
        "title": "RTX 4090 INT8 repeat session, summary (mean/SD/CV per size)",
        "kind": "summary",
        "description": (
            "Mean, SD and CV per size for INT8 delta-vs-FP16, absolute energy and the "
            "FP16 baseline. The noise floor the site attaches to any single-cell "
            "comparison on this protocol."
        ),
        "gpu": "RTX 4090",
        "gpu_arch": "ada",
        "session_date": "2026-08-20",
        "measurement_window": "legacy generation-window (container, per-iteration prefill)",
        "doi": "10.5281/zenodo.22037483",
    },
    # --- community replications ----------------------------------------------
    {
        "path": "data/replications/2026-08-23-gkgoing-rtx3050ti-tinyllama-nf4.energy.json",
        "title": "Community replication: RTX 3050 Ti laptop, TinyLlama-1.1B, NF4",
        "kind": "replication",
        "description": (
            "First external replication, contributed 2026-08-23: an unmodified "
            "ecocompute-mlcube energy.json from a laptop RTX 3050 Ti (Ampere, 60 W "
            "limit). Published as received; the report's own basis/measurement_source "
            "fields say what it is. Historical record: it predates schema 1.2 - its "
            "schema_version is ecocompute-energy/1.1, which the current schema does "
            "not accept, so under the r13/r14 validator the file is schema-invalid "
            "(exit 2) and carries no measurement.window_class."
        ),
        "gpu": "RTX 3050 Ti (laptop)",
        "gpu_arch": "ampere",
        "session_date": "2026-08-23",
        "measurement_window": "legacy generation-window (container, per-iteration prefill, per its own report)",
        "doi": None,
    },
    {
        "path": "data/replications/2026-11-10-oliveryanghoo-v100s-tinyllama-nf4.energy.json",
        "title": "Community replication: Tesla V100S, TinyLlama-1.1B, NF4",
        "kind": "replication",
        "description": (
            "Second external replication, contributed 2026-11-10: an unmodified "
            "ecocompute-mlcube energy.json from a Tesla V100S-PCIE-32GB (Volta) - "
            "the project's first Volta-architecture data. First externally produced "
            "natively protocol-conformant reports (post-#29 container, thermal "
            "block t=c). Disclosed deviation: torch 2.6.0+cu124 (the pinned CUDA-13 "
            "stack ships no sm70 wheel). Published as received."
        ),
        "gpu": "Tesla V100S-PCIE-32GB",
        "gpu_arch": "volta",
        "session_date": "2026-11-10",
        "measurement_window": "legacy generation-window (container, per-iteration prefill, per its own report)",
        "doi": None,
    },
    {
        "path": "data/replications/2026-11-10-oliveryanghoo-v100s-qwen25-3b-nf4.energy.json",
        "title": "Community replication: Tesla V100S, Qwen2.5-3B, NF4",
        "kind": "replication",
        "description": (
            "Second external replication, contributed 2026-11-10: Qwen2.5-3B NF4 on "
            "a Tesla V100S-PCIE-32GB (Volta), -7.9% vs FP16 - the strongest saving "
            "in the Volta set. Same session and disclosed torch deviation as the "
            "TinyLlama run. Published as received."
        ),
        "gpu": "Tesla V100S-PCIE-32GB",
        "gpu_arch": "volta",
        "session_date": "2026-11-10",
        "measurement_window": "legacy generation-window (container, per-iteration prefill, per its own report)",
        "doi": None,
    },
    {
        "path": "data/replications/2026-11-10-oliveryanghoo-v100s-qwen25-7b-nf4.energy.json",
        "title": "Community replication: Tesla V100S, Qwen2.5-7B, NF4",
        "kind": "replication",
        "description": (
            "Second external replication, contributed 2026-11-10: Qwen2.5-7B NF4 on "
            "a Tesla V100S-PCIE-32GB (Volta), -3.6% vs FP16. Same session and "
            "disclosed torch deviation as the TinyLlama run. Published as received."
        ),
        "gpu": "Tesla V100S-PCIE-32GB",
        "gpu_arch": "volta",
        "session_date": "2026-11-10",
        "measurement_window": "legacy generation-window (container, per-iteration prefill, per its own report)",
        "doi": None,
    },
]

# --- first decode-only-layer session: A800 r14 replication, 2026-12-18 ------
# Contributed by @bochencs in hongping-zh/ecocompute-mlcube#52 (r14 rerun,
# 3 trials x 5 files, archived byte-identical). Native run: the reports'
# provenance.code_commit is "unavailable", so the archive metadata names the
# cited schema-1.4-r14 tag commit instead.
R14_BUNDLE = "data/replications/2026-12-18-bochencs-a800-qwen25-3b-nf4-r14"
R14_COMMENT = "https://github.com/hongping-zh/ecocompute-mlcube/issues/52#issuecomment-7838556412"
R14_COMMIT = "6a3dcf4866ef19121cc03928a24e2e12fb9f835c"
R14_GPU = "NVIDIA A800-SXM4-80GB"
# Zenodo deposit "EcoCompute decode-only layer (v1.0.0)", published 2026-12-19
# (creators Hongping Zhang and Bo Chen; 15 data files + README.md + SHA256SUMS).
R14_LAYER_DOI = "10.5281/zenodo.25403148"
R14_LAYER_CONCEPT_DOI = "10.5281/zenodo.25403147"
R14_WINDOW = "decode-only (prompt prefilled once per arm outside the sampler, per its own report)"
R14_WINDOW_NOTE = (
    "Decode-only comparability class (protocol_version ecocompute-protocol/1.2, "
    "measurement.window_class decode-only): prompt tiled/truncated to "
    "context_length 2048 and prefilled once per arm outside the sampler; 10 "
    "iterations x 256 greedy tokens decoded from the cached KV prefix; idle not "
    "subtracted. Not comparable with legacy generation-window files and not "
    "folded into coverage_matrix.csv. Native torch2.7-cu126 pin tier (torch "
    "2.7.1 / CUDA 12.6 / bitsandbytes 0.46.0, driver 535.161.07; "
    "matches_reference_pins false, differs in bitsandbytes 0.46.0 != 0.43.3). "
    "Both cooldowns converged; the run used an in-process pre-init wrapper that "
    "creates the CUDA context before the idle reference is taken (the excluded "
    "GPU 4 attempt is cited only as the Protocol 4.6.2 example, not archived)."
)
_R14_TRIALS = [
    {
        "dir": "trial_1",
        "ts": "2026-12-18T03:27:57Z",
        "nf4": "2602.492",
        "fp16": "2977.943",
        "de": "-12.6",
        "total": "6662.38",
        "hz": "14.809",
        "seed": "784006808",
        "order": "FP16 baseline first, then NF4",
        "cooldown": "cooldown before NF4 2.0 s, before FP16 0.0 s, both converged",
        "samples": (1532, 1242, 1078, 844),
        "integrals": ("6662.379847", "7623.534183"),
        "trial": "trial 1 of 3",
    },
    {
        "dir": "trial_2",
        "ts": "2026-12-18T03:32:03Z",
        "nf4": "2616.762",
        "fp16": "3049.620",
        "de": "-14.2",
        "total": "6698.91",
        "hz": "14.733",
        "seed": "1300432872",
        "order": "FP16 baseline first, then NF4",
        "cooldown": "cooldown before NF4 2.0 s, before FP16 0.0 s, both converged",
        "samples": (1561, 1215, 1114, 878),
        "integrals": ("6698.909657", "7807.028084"),
        "trial": "trial 2 of 3",
    },
    {
        "dir": "trial_3",
        "ts": "2026-12-18T03:36:08Z",
        "nf4": "2619.653",
        "fp16": "2975.239",
        "de": "-12.0",
        "total": "6706.312",
        "hz": "14.481",
        "seed": "1126593081",
        "order": "NF4 first, then the FP16 baseline",
        "cooldown": "cooldown before NF4 0.0 s (already at idle), before FP16 2.1 s, both converged",
        "samples": (1513, 1197, 1102, 879),
        "integrals": ("6706.311647", "7616.612245"),
        "trial": "trial 3 of 3",
    },
]


def _r14_entries():
    entries = []
    for t in _R14_TRIALS:
        base = "%s/%s" % (R14_BUNDLE, t["dir"])
        label = "Community replication (decode-only): %s, Qwen2.5-3B, NF4 — %s" % (
            R14_GPU, t["dir"])
        common = {
            "gpu": R14_GPU,
            "gpu_arch": "ampere",
            "session_date": "2026-12-18",
            "measurement_window": R14_WINDOW,
            "window_note": R14_WINDOW_NOTE,
            "doi": R14_LAYER_DOI,
            "credit": "@bochencs (issue #52)",
            "source_link": R14_COMMENT,
            "code_ref": (
                "schema-1.4-r14 @ %s (reports: provenance.code_commit "
                "unavailable, native run)" % R14_COMMIT),
        }
        entries.append(dict(common, **{
            "path": base + "/energy.json",
            "title": label + " (energy.json)",
            "kind": "replication",
            "description": (
                "First decode-only-layer replication, %s, contributed "
                "2026-12-18 by @bochencs in issue #52: an unmodified "
                "ecocompute-mlcube energy.json (schema ecocompute-energy/1.4, "
                "protocol ecocompute-protocol/1.2, timestamp %s) from a single "
                "%s (Ampere). Decode-only window, 10 iterations x 256 greedy "
                "tokens; protocol-conformant (v1.1-core) and dataset-eligible "
                "under r14 tools/validate.py, 0 violations. NF4 %s vs FP16 %s "
                "mJ/token, %s%% paired (NF4 %.3f J over 2560 tokens); arm "
                "order randomized (seed %s): %s; %s; sample rate %s Hz; "
                "perplexity 5.8006 vs 4.5473 (+27.561%%, 14,123 tokens). Native "
                "torch2.7-cu126 tier: torch 2.7.1 / CUDA 12.6 / bitsandbytes "
                "0.46.0, driver 535.161.07 (matches_reference_pins false). All "
                "four power-trace CSVs archived alongside."
            ) % (t["trial"], t["ts"], R14_GPU, t["nf4"], t["fp16"], t["de"],
                 float(t["total"]), t["seed"], t["order"], t["cooldown"], t["hz"]),
        }))
        csv_meta = [
            ("power_trace.csv", "power-trace",
             "NF4 arm whole-run power trace (columns t_s, power_w; load, warm-up, "
             "measure window and quality scoring)",
             "role primary, stream whole_run, %d samples" % t["samples"][0],
             "The trace starts before the model is loaded, so any window can be re-cut post hoc."),
            ("power_trace_measure.csv", "power-trace",
             "NF4 arm measure-window power trace",
             "role primary, stream measure_window, %d samples; trapezoid-csv-v1 integral "
             "%s J reproduces total_energy_joules (%s)" % (
                 t["samples"][1], t["integrals"][0], t["total"]),
             "In-window samples of the decode-only measurement window (NF4 arm)."),
            ("power_trace_fp16.csv", "power-trace",
             "FP16 baseline whole-run power trace (columns t_s, power_w; load, warm-up, "
             "measure window and quality scoring)",
             "role fp16_baseline, stream whole_run, %d samples" % t["samples"][2],
             "The trace starts before the model is loaded, so any window can be re-cut post hoc."),
            ("power_trace_fp16_measure.csv", "power-trace",
             "FP16 baseline measure-window power trace",
             "role fp16_baseline, stream measure_window, %d samples; trapezoid-csv-v1 "
             "integral %s J reproduces fp16_energy_per_token_mj x 2560 / 1000" % (
                 t["samples"][3], t["integrals"][1]),
             "In-window samples of the decode-only measurement window (FP16 baseline arm)."),
        ]
        role_label = {
            "power_trace.csv": "%s %s NF4 whole-run power trace" % (R14_GPU, t["dir"]),
            "power_trace_measure.csv": "%s %s NF4 measure-window power trace" % (R14_GPU, t["dir"]),
            "power_trace_fp16.csv": "%s %s FP16 baseline whole-run power trace" % (R14_GPU, t["dir"]),
            "power_trace_fp16_measure.csv": "%s %s FP16 baseline measure-window power trace" % (R14_GPU, t["dir"]),
        }
        for name, kind, what, derivation, note in csv_meta:
            entries.append(dict(common, **{
                "path": base + "/" + name,
                "title": "Community replication (decode-only): " + role_label[name],
                "kind": kind,
                "description": (
                    "First decode-only-layer replication, %s, contributed "
                    "2026-12-18 by @bochencs in issue #52: %s of %s/%s/energy.json "
                    "(%s; sha256 matches the report's power_trace.files[].sha256). "
                    "%s"
                ) % (t["trial"], what, R14_BUNDLE, t["dir"], derivation, note),
            }))
    return entries


FILES.extend(_r14_entries())

# --- second decode-only-layer session: H200 r14 replication, 2026-12-26 ----
# Contributed by @utjiachenli2001 in hongping-zh/ecocompute-mlcube#67 (r14
# bundle, 3 trials x 5 files, archived byte-identical). In-repo archive only:
# these files are NOT part of the Zenodo decode-only layer v1.0.0 deposit
# (10.5281/zenodo.25403148), so their entries carry no DOI. Native run: the
# reports' provenance.code_commit is "unavailable", so the archive metadata
# names the cited schema-1.4-r14 tag commit instead.
H200_BUNDLE = "data/replications/2026-12-27-utjiachenli2001-h200-smollm3-3b-nf4-r14"
H200_COMMENT = "https://github.com/hongping-zh/ecocompute-mlcube/issues/67#issuecomment-8135545366"
H200_COMMIT = "6a3dcf4866ef19121cc03928a24e2e12fb9f835c"
H200_GPU = "NVIDIA H200"
H200_WINDOW = "decode-only (prompt prefilled once per arm outside the sampler, per its own report)"
H200_WINDOW_NOTE = (
    "Decode-only comparability class (protocol_version ecocompute-protocol/1.2, "
    "measurement.window_class decode-only): prompt tiled/truncated to "
    "context_length 2048 and prefilled once per arm outside the sampler; 10 "
    "iterations x 256 greedy tokens decoded from the cached KV prefix; idle not "
    "subtracted. First Hopper-architecture record and first SmolLM3 datapoint. "
    "Not comparable with legacy generation-window files and not folded into "
    "coverage_matrix.csv. Native torch2.7-cu126 pin tier (torch 2.7.1 / CUDA "
    "12.6 / bitsandbytes 0.46.0, driver 580.159.04; matches_reference_pins "
    "false, differs in bitsandbytes 0.46.0 != 0.43.3). Both cooldowns "
    "converged. In-repo archive only: not part of the Zenodo decode-only "
    "layer v1.0.0 deposit, so no DOI."
)
_H200_TRIALS = [
    {
        "dir": "trial_1",
        "ts": "2026-12-26T05:08:43Z",
        "nf4": "3609.617",
        "fp16": "2910.617",
        "de": "+24.0",
        "total": "9240.619",
        "hz": "15.0",
        "seed": "344103497",
        "order": "FP16 baseline first, then NF4",
        "cooldown": "cooldown before NF4 2.0 s, before FP16 0.0 s, both converged",
        "samples": (1132, 875, 854, 644),
        "integrals": ("9240.619488", "7451.178311"),
        "trial": "trial 1 of 3",
    },
    {
        "dir": "trial_2",
        "ts": "2026-12-26T05:12:24Z",
        "nf4": "3582.236",
        "fp16": "3007.387",
        "de": "+19.1",
        "total": "9170.525",
        "hz": "15.0",
        "seed": "292446723",
        "order": "NF4 first, then the FP16 baseline",
        "cooldown": "cooldown before NF4 0.0 s (already at idle), before FP16 2.0 s, both converged",
        "samples": (1114, 863, 868, 669),
        "integrals": ("9170.525052", "7698.910155"),
        "trial": "trial 2 of 3",
    },
    {
        "dir": "trial_3",
        "ts": "2026-12-26T05:16:10Z",
        "nf4": "3539.995",
        "fp16": "3046.744",
        "de": "+16.2",
        "total": "9062.388",
        "hz": "15.0",
        "seed": "208063576",
        "order": "NF4 first, then the FP16 baseline",
        "cooldown": "cooldown before NF4 0.0 s (already at idle), before FP16 2.0 s, both converged",
        "samples": (1115, 865, 877, 681),
        "integrals": ("9062.388211", "7799.665885"),
        "trial": "trial 3 of 3",
    },
]


def _h200_entries():
    entries = []
    for t in _H200_TRIALS:
        base = "%s/%s" % (H200_BUNDLE, t["dir"])
        label = "Community replication (decode-only): %s, SmolLM3-3B, NF4 — %s" % (
            H200_GPU, t["dir"])
        common = {
            "gpu": H200_GPU,
            "gpu_arch": "hopper",
            "session_date": "2026-12-26",
            "measurement_window": H200_WINDOW,
            "window_note": H200_WINDOW_NOTE,
            "doi": None,
            "credit": "@utjiachenli2001 (issue #67)",
            "source_link": H200_COMMENT,
            "code_ref": (
                "schema-1.4-r14 @ %s (reports: provenance.code_commit "
                "unavailable, native run)" % H200_COMMIT),
        }
        entries.append(dict(common, **{
            "path": base + "/energy.json",
            "title": label + " (energy.json)",
            "kind": "replication",
            "description": (
                "Second decode-only-layer replication and first "
                "Hopper-architecture record (first SmolLM3 datapoint), %s, "
                "contributed 2026-12-27 by @utjiachenli2001 in issue #67: an "
                "unmodified ecocompute-mlcube energy.json (schema "
                "ecocompute-energy/1.4, protocol ecocompute-protocol/1.2, "
                "timestamp %s) from a single %s (Hopper). Decode-only window, "
                "10 iterations x 256 greedy tokens; protocol-conformant "
                "(v1.1-core) and dataset-eligible under r14 tools/validate.py, "
                "0 violations. NF4 %s vs FP16 %s mJ/token, %s%% paired (NF4 "
                "%.3f J over 2560 tokens); arm order randomized (seed %s): %s; "
                "%s; sample_rate_hz %s; perplexity 5.0356 vs 4.0722 "
                "(+23.658%%, 14,120 tokens). Native torch2.7-cu126 tier: torch "
                "2.7.1 / CUDA 12.6 / bitsandbytes 0.46.0, driver 580.159.04 "
                "(matches_reference_pins false). In-repo archive only: no "
                "Zenodo deposit DOI. All four power-trace CSVs archived "
                "alongside."
            ) % (t["trial"], t["ts"], H200_GPU, t["nf4"], t["fp16"], t["de"],
                 float(t["total"]), t["seed"], t["order"], t["cooldown"], t["hz"]),
        }))
        csv_meta = [
            ("power_trace.csv", "power-trace",
             "NF4 arm whole-run power trace (columns t_s, power_w; load, warm-up, "
             "measure window and quality scoring)",
             "role primary, stream whole_run, %d samples" % t["samples"][0],
             "The trace starts before the model is loaded, so any window can be re-cut post hoc."),
            ("power_trace_measure.csv", "power-trace",
             "NF4 arm measure-window power trace",
             "role primary, stream measure_window, %d samples; trapezoid-csv-v1 integral "
             "%s J reproduces total_energy_joules (%s)" % (
                 t["samples"][1], t["integrals"][0], t["total"]),
             "In-window samples of the decode-only measurement window (NF4 arm)."),
            ("power_trace_fp16.csv", "power-trace",
             "FP16 baseline whole-run power trace (columns t_s, power_w; load, warm-up, "
             "measure window and quality scoring)",
             "role fp16_baseline, stream whole_run, %d samples" % t["samples"][2],
             "The trace starts before the model is loaded, so any window can be re-cut post hoc."),
            ("power_trace_fp16_measure.csv", "power-trace",
             "FP16 baseline measure-window power trace",
             "role fp16_baseline, stream measure_window, %d samples; trapezoid-csv-v1 "
             "integral %s J reproduces fp16_energy_per_token_mj x 2560 / 1000" % (
                 t["samples"][3], t["integrals"][1]),
             "In-window samples of the decode-only measurement window (FP16 baseline arm)."),
        ]
        role_label = {
            "power_trace.csv": "%s %s NF4 whole-run power trace" % (H200_GPU, t["dir"]),
            "power_trace_measure.csv": "%s %s NF4 measure-window power trace" % (H200_GPU, t["dir"]),
            "power_trace_fp16.csv": "%s %s FP16 baseline whole-run power trace" % (H200_GPU, t["dir"]),
            "power_trace_fp16_measure.csv": "%s %s FP16 baseline measure-window power trace" % (H200_GPU, t["dir"]),
        }
        for name, kind, what, derivation, note in csv_meta:
            entries.append(dict(common, **{
                "path": base + "/" + name,
                "title": "Community replication (decode-only): " + role_label[name],
                "kind": kind,
                "description": (
                    "Second decode-only-layer replication and first "
                    "Hopper-architecture record, %s, contributed 2026-12-27 by "
                    "@utjiachenli2001 in issue #67: %s of %s/%s/energy.json "
                    "(%s; sha256 matches the report's power_trace.files[].sha256). "
                    "%s"
                ) % (t["trial"], what, H200_BUNDLE, t["dir"], derivation, note),
            }))
    return entries


FILES.extend(_h200_entries())

# Whole directories of same-shaped raw files, indexed as one entry each.
# Every file under these directories must match the declared pattern, and the
# completeness check below accepts exactly the files that exist there.
DIRS = [
    {
        "path": "data/llamacpp_v2_traces",
        "title": "RTX 4090 llama.cpp v2 session, raw per-run power traces",
        "kind": "raw-traces",
        "description": (
            "The 45 per-run JSONs the rented 4090 wrote on 2026-09-03: full 100 Hz "
            "power_trace_w / temp_trace_c for every run (F16, Q4_0 ours, Q4_0 the "
            "MLPerf Client v2.0 file x 64/320/576 tokens x 5 replicates), plus the "
            "NVML counter aggregate and wall time. The Zenodo record "
            "10.5281/zenodo.22295184 archived only the aggregate CSVs, so these "
            "traces are vendored here to make the window re-analysis "
            "(rtx4090_llamacpp_window_comparison_2026-09-24) reproducible from the "
            "repo alone."
        ),
        "gpu": "RTX 4090",
        "gpu_arch": "ada",
        "session_date": "2026-09-03",
        "measurement_window": "whole-process (full-run trace; re-cuttable to any window)",
        "doi": "10.5281/zenodo.22295184",
        "regenerate": None,
    },
]

# One comparability class per indexed file/directory. The class fixes the layer;
# adding a file without an entry here fails the build.
COMPARABILITY_BY_PATH = {
    "data/coverage_matrix.csv": "legacy-rollup",
    "data/measured.csv": "legacy-rollup",
    "data/rtx4090_llamacpp_window_comparison_2026-09-24.csv": "llama-cpp-multi-window",
    "data/rtx4090_llamacpp_window_comparison_2026-09-24.summary.csv": "llama-cpp-multi-window",
    "data/rtx4090_bnb_2026-09-25.csv": "legacy-generation-window",
    "data/rtx4090_bnb_2026-09-25.summary.csv": "legacy-generation-window",
    "data/uncertainty_report_2026-09-25.csv": "legacy-rollup",
    "data/rtx4090_anchor_2026-09-30.csv": "legacy-generation-window",
    "data/rtx4090_anchor_2026-09-30.summary.csv": "legacy-generation-window",
    "data/rtx5090_bnb_2026-09-20.csv": "legacy-generation-window",
    "data/rtx5090_bnb_2026-09-20.summary.csv": "legacy-generation-window",
    "data/rtx5090_fp8_torchao_2026-09-20.csv": "generation-only-standalone",
    "data/rtx4090_llamacpp_gguf_v2_2026-09-03.csv": "llama-cpp-decode-only-differenced",
    "data/rtx4090_llamacpp_gguf_v2_2026-09-03.summary.csv": "llama-cpp-decode-only-differenced",
    "data/rtx4090_llamacpp_gguf_2026-08-31.csv": "llama-cpp-decode-only-differenced",
    "data/rtx4090_llamacpp_gguf_2026-08-31.summary.csv": "llama-cpp-decode-only-differenced",
    "data/rtx4090_paired_energy_quality_2026-08-19.csv": "legacy-generation-window",
    "data/rtx4090_int8_repeats_2026-08-20.csv": "legacy-generation-window",
    "data/rtx4090_int8_repeats_2026-08-20.summary.csv": "legacy-generation-window",
    "data/replications/2026-08-23-gkgoing-rtx3050ti-tinyllama-nf4.energy.json": "legacy-generation-window",
    "data/replications/2026-11-10-oliveryanghoo-v100s-tinyllama-nf4.energy.json": "legacy-generation-window",
    "data/replications/2026-11-10-oliveryanghoo-v100s-qwen25-3b-nf4.energy.json": "legacy-generation-window",
    "data/replications/2026-11-10-oliveryanghoo-v100s-qwen25-7b-nf4.energy.json": "legacy-generation-window",
    "data/llamacpp_v2_traces": "full-run-power-trace",
}

# First decode-only-layer session: every file of the r14 A800 bundle above is
# decode-only-2048 (energy.json and its four power-trace sidecars per trial).
for _t in _R14_TRIALS:
    for _name in ("energy.json", "power_trace.csv", "power_trace_measure.csv",
                  "power_trace_fp16.csv", "power_trace_fp16_measure.csv"):
        COMPARABILITY_BY_PATH["%s/%s/%s" % (R14_BUNDLE, _t["dir"], _name)] = "decode-only-2048"

# Second decode-only-layer session: the 2026-12-26 H200 r14 bundle (in-repo
# archive only, no Zenodo deposit DOI) is decode-only-2048 as well.
for _t in _H200_TRIALS:
    for _name in ("energy.json", "power_trace.csv", "power_trace_measure.csv",
                  "power_trace_fp16.csv", "power_trace_fp16_measure.csv"):
        COMPARABILITY_BY_PATH["%s/%s/%s" % (H200_BUNDLE, _t["dir"], _name)] = "decode-only-2048"

# Site datasets that live outside data/ but belong in an open-data index.
RELATED = [
    {
        "path": "build/measured.csv",
        "title": "The curve-fitting dataset (2026-07 sessions)",
        "description": (
            "29 anchors, five cards: the FP16 absolute energies and quantization "
            "deltas the site's fitted crossover curves are built from. Carried in "
            "the main dataset; the original seed rows are archived as v1.1.0. Not "
            "pooled with the later supplementary sessions - those are cited by "
            "their own DOIs."
        ),
        "url": SITE + "/build/measured.csv",
        "doi": "10.5281/zenodo.24709376",
        "layer": "legacy",
        "comparability_class": "legacy-generation-window",
    },
    {
        "path": "curves.json",
        "title": "Fitted crossover-curve parameters",
        "description": (
            "The dE%(N) = A - S*(x/(1+x)) parameters per architecture and precision, "
            "as used by the in-browser estimator (/estimate)."
        ),
        "url": SITE + "/curves.json",
        "doi": None,
        "layer": "legacy",
        "derived_from": ["legacy-generation-window"],
    },
    {
        "path": "schema/quantization-energy-report-schema.yaml",
        "title": "Quantization energy report schema",
        "description": (
            "Schema for the /?tab=estimate tool response (a model output, not a "
            "measurement); window_class is always legacy-generation-window."
        ),
        "url": SITE + "/schema/quantization-energy-report-schema.yaml",
        "doi": None,
        "layer": "legacy",
        "comparability_class": "legacy-generation-window",
    },
]

ARCHIVES = [
    {
        "name": "EcoCompute measured dataset (main)",
        "concept_doi": "10.5281/zenodo.19647289",
        "version_doi": "10.5281/zenodo.24709376",
        "layer": "legacy",
        "relation": "main dataset; includes the v1.1.0 seed rows",
        "covers": (
            "the published dataset behind every number on the site; includes "
            "the v1.1.0 seed rows behind build/measured.csv and the fitted curves"
        ),
    },
    {
        "name": "EcoCompute measured dataset v1.1.0 (seed rows)",
        "concept_doi": "10.5281/zenodo.19647289",
        "version_doi": "10.5281/zenodo.19647290",
        "layer": "legacy",
        "relation": "superseded seed rows, included in the main dataset v1.2.0",
        "covers": (
            "the no-GPU reference values: the 2026-07 anchor rows the fitted "
            "curves interpolate"
        ),
    },
    {
        "name": "RTX 4090 deep dive",
        "concept_doi": "10.5281/zenodo.22019741",
        "version_doi": "10.5281/zenodo.22037483",
        "layer": "legacy",
        "relation": "supplement to the main dataset; never pooled into it",
        "covers": (
            "rtx4090_paired_energy_quality_2026-08-19 and "
            "rtx4090_int8_repeats_2026-08-20, with the raw energy.json reports"
        ),
    },
    {
        "name": "RTX 4090 llama.cpp GGUF v2 session",
        "concept_doi": "10.5281/zenodo.22295183",
        "version_doi": "10.5281/zenodo.22295184",
        "layer": "legacy",
        "relation": "supplement (separate llama.cpp runtime/workload class)",
        "covers": (
            "rtx4090_llamacpp_gguf_v2_2026-09-03, with raw run records, scripts, "
            "environment snapshot and model hashes"
        ),
    },
    {
        "name": "RTX 5090 session (bnb + FP8 tracks)",
        "concept_doi": "10.5281/zenodo.22855132",
        "version_doi": "10.5281/zenodo.22855133",
        "layer": "legacy",
        "relation": "supplement to the main dataset; never pooled into it",
        "covers": (
            "rtx5090_bnb_2026-09-20 and rtx5090_fp8_torchao_2026-09-20, with the "
            "raw reports, both scripts and the environment snapshot"
        ),
    },
    {
        "name": "EcoCompute decode-only layer (v1.0.0)",
        "concept_doi": R14_LAYER_CONCEPT_DOI,
        "version_doi": R14_LAYER_DOI,
        "layer": "decode-only",
        "relation": (
            "first archived session of the decode-only layer; never pooled with "
            "the legacy datasets"
        ),
        "covers": (
            "the 2026-12-18 A800 r14 replication by @bochencs (three trials, 15 "
            "files: energy.json plus four power-trace sidecars per trial), with "
            "README.md and SHA256SUMS"
        ),
    },
]

VERSION_CORRESPONDENCE = {
    "legacy": {
        "status": "historical",
        "protocol": (
            "EcoCompute Protocol v1.1 (issued 2026-09-25; DOI "
            "10.5281/zenodo.22958675, concept 10.5281/zenodo.22958674; archived "
            "historical reference for legacy generation-window reports, "
            "superseded for measurement-window semantics by Protocol v1.2, "
            "DOI 10.5281/zenodo.25410365); "
            "the v1.1.0 seed rows follow the implicit v1.0 protocol"
        ),
        "report_schema": [
            "ecocompute-energy/1.2",
            "ecocompute-energy/1.3",
            "ecocompute-energy/1.4",
        ],
        "container_assets": (
            "schema-1.4-r12 and earlier; standalone scripts; llama.cpp studies"
        ),
        "measurement_window": (
            "legacy generation window (per-iteration prompt prefill inside the "
            "window) for container, anchor, replication and roll-up rows; "
            "per-file comparability_class names standalone and llama.cpp classes"
        ),
        "dataset_dois": [
            "10.5281/zenodo.19647290",
            "10.5281/zenodo.24709376",
            "10.5281/zenodo.22037483",
            "10.5281/zenodo.22295184",
            "10.5281/zenodo.22855133",
        ],
        "notes": (
            "All legacy-layer datasets archived to date belong to this layer. "
            "The RTX 5090 archive also carries a standalone FP8 track "
            "(generation-only-standalone) and the llama.cpp archive uses "
            "differenced decode-only; neither is the schema-1.4-r13 container "
            "decode-only class."
        ),
    },
    "decode-only": {
        "status": "current",
        "protocol": (
            "EcoCompute Protocol v1.2 (site edition, 2026-12-17; archived "
            "2026-12-19, DOI 10.5281/zenodo.25410365, concept "
            "10.5281/zenodo.25410364; "
            "https://quantenergy.tech/spec/ecocompute-protocol-v1.2.html); "
            "the frozen Zenodo v1.1 record "
            "predates r13; measurement.window_class: decode-only is required "
            "for measured reports from the schema-1.4-r14 container, "
            "quickstart assets and current main, while schema-1.4-r13 "
            "container reports state decode-only in window_note only and are "
            "unclassified until rerun"
        ),
        "report_schema": ["ecocompute-energy/1.4"],
        "container_assets": (
            "schema-1.4-r14 "
            "(ghcr.io/hongping-zh/ecocompute-mlcube@sha256:"
            "04667168955463e3e0d6cb078c741e1e6956c8f0c258326fc9581b3b45d6529e; "
            "run-v8 one-liner; tag commit "
            "6a3dcf4866ef19121cc03928a24e2e12fb9f835c); schema-1.4-r13 "
            "(ghcr.io/hongping-zh/ecocompute-mlcube@sha256:"
            "7a121484b95a912f5e03bcb298ebeda776dc4b531b7cbe87f448b48dcf49fb7d; "
            "run-v7 one-liner); current main; pinned Colab notebook"
        ),
        "measurement_window": (
            "decode-only: prompt tiled/truncated to context_length 2048 "
            "(clamped to the model maximum) and prefilled once per arm outside "
            "the sampler; 10 iterations x 256 greedy tokens decoded from the "
            "cached KV prefix"
        ),
        "dataset_dois": [R14_LAYER_DOI],
        "notes": (
            "First archived session: the 2026-12-18 A800 r14 replication by "
            "@bochencs (three trials, native torch2.7-cu126 tier with "
            "bitsandbytes 0.46.0; protocol-conformant and dataset-eligible "
            "under r14 tools/validate.py), deposited on Zenodo as the "
            "decode-only layer v1.0.0 (version DOI 10.5281/zenodo.25403148, "
            "concept DOI 10.5281/zenodo.25403147; creators Zhang, Hongping "
            "and Chen, Bo; CC BY 4.0; 15 data files plus README.md and "
            "SHA256SUMS). Measured reports declare measurement.window_class "
            "(decode-only or legacy-generation-window); runs at context_length "
            "!= 2048, non-transformers engines or legacy generation-window "
            "reports are separate classes. Decode-only files are never pooled "
            "with legacy rows, scored against the legacy-fitted curves or "
            "folded into coverage_matrix.csv. Second indexed session: the "
            "2026-12-26 H200 r14 replication by @utjiachenli2001 (issue #67; "
            "three trials, 15 files; first Hopper-architecture record and "
            "first SmolLM3 datapoint), archived in-repo only (no Zenodo "
            "deposit DOI)."
        ),
    },
}

NOTES = [
    (
        "Measurement windows differ across these files and the difference is not "
        "small: re-integrating one llama.cpp session over different windows moved "
        "the 64-token delta-vs-F16 by ~11-13 points while the 576-token figures "
        "agreed within ~2. Every energy claim should name its window AND its "
        "output length."
    ),
    (
        "The bitsandbytes container rows are the legacy container generation window: "
        "NVML sampling starts after the model is loaded, quantized and warmed up, "
        "and each of the 10 iterations re-runs the prompt prefill inside the window "
        "(idle power not subtracted). They were earlier described on this site as "
        "whole-process at a fixed output length; the container source "
        "(ecocompute-mlcube entrypoint.py, measure_once) shows that label was "
        "wrong. Current main, the schema-1.4-r13 container/quickstart assets and "
        "the pinned Colab notebook measure decode-only - prompt tiled/truncated to "
        "context_length 2048 and "
        "prefilled once per arm outside the sampler, then 10x256 greedy tokens from "
        "the cached KV prefix - which is a separate comparability class from these "
        "legacy rows and from the v1.1.0 anchors until reference curves are "
        "refreshed. From container schema 1.3, runs can opt into a power-trace "
        "sidecar so the window can be re-cut post hoc."
    ),
    (
        "All figures are GPU-package joules from NVML software telemetry: no CPU, "
        "DRAM, PSU, wall AC power, PUE or CO2e. Nothing here is an MLPerf result "
        "or a certified benchmark."
    ),
    (
        "Data layers (schema 1.1): every indexed file carries layer (legacy or "
        "decode-only) and comparability_class; layers are never pooled. The "
        "legacy layer holds every pre-r13 file. The decode-only layer holds "
        "the 2026-12-18 A800 r14 replication by @bochencs (three trials, 15 "
        "files) as its first archived session, deposited as the decode-only "
        "layer v1.0.0 (10.5281/zenodo.25403148; concept 10.5281/zenodo.25403147), "
        "and decode-only reports are never scored against the legacy-fitted "
        "curves or folded into coverage_matrix.csv. The second decode-only "
        "session, the 2026-12-26 H200 r14 replication by @utjiachenli2001 "
        "(issue #67; three trials, 15 files), is indexed in-repo only, without "
        "a Zenodo deposit DOI. version_correspondence "
        "maps each layer to its protocol text, report schema, container assets "
        "and dataset DOIs."
    ),
]


# Text files are served from the committed (LF) blobs. A Windows checkout has
# CRLF bytes locally, so the stats below hash the normalized content - the
# bytes a reader actually downloads - not whatever line endings this machine
# happens to have checked out.
TEXT_EXTENSIONS = (".csv", ".json", ".md", ".yaml", ".yml")


def published_bytes(path, raw):
    if path.endswith(TEXT_EXTENSIONS):
        return raw.replace(b"\r\n", b"\n")
    return raw


def file_stats(path):
    with open(path, "rb") as f:
        raw = f.read()
    raw = published_bytes(path, raw)
    rows = 0
    if path.endswith(".csv"):
        # data rows = lines minus header, ignoring a trailing newline
        rows = max(0, raw.count(b"\n") - 1)
        if raw and not raw.endswith(b"\n"):
            rows += 1
    elif path.endswith(".json"):
        try:
            rows = 1  # a single JSON document
        except Exception:
            rows = 0
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "rows": rows}


def comparability_for(path):
    cls = COMPARABILITY_BY_PATH.get(path)
    if cls is None:
        raise SystemExit("no comparability_class for indexed path: %s" % path)
    if cls not in COMPARABILITY_CLASSES:
        raise SystemExit("unknown comparability_class %r for %s" % (cls, path))
    return cls, COMPARABILITY_CLASSES[cls]["layer"]


def index_entry(meta):
    path = meta["path"]
    full = os.path.join(ROOT, path.replace("/", os.sep))
    if not os.path.exists(full):
        raise SystemExit("indexed file missing on disk: %s" % path)
    cls, layer = comparability_for(path)
    entry = {
        "path": path,
        "url": "%s/%s" % (SITE, path),
        "title": meta["title"],
        "kind": meta["kind"],
        "layer": layer,
        "comparability_class": cls,
        "description": meta["description"],
        "gpu": meta.get("gpu"),
        "gpu_arch": meta.get("gpu_arch"),
        "session_date": meta.get("session_date"),
        "measurement_window": meta.get("measurement_window"),
        "license": LICENSE,
    }
    if meta.get("window_note"):
        entry["window_note"] = meta["window_note"]
    if meta.get("doi"):
        entry["doi"] = meta["doi"]
        entry["doi_url"] = "https://doi.org/" + meta["doi"]
    if meta.get("companion_of"):
        entry["companion_of"] = meta["companion_of"]
    if meta.get("superseded_by"):
        entry["superseded_by"] = meta["superseded_by"]
    if meta.get("regenerate"):
        entry["regenerate"] = meta["regenerate"]
    if meta.get("credit"):
        entry["credit"] = meta["credit"]
    if meta.get("source_link"):
        entry["source_link"] = meta["source_link"]
    if meta.get("code_ref"):
        entry["code_ref"] = meta["code_ref"]
    entry.update(file_stats(full))
    return entry


def dir_stats(path):
    names = sorted(os.listdir(path))
    total = 0
    for name in names:
        full = os.path.join(path, name)
        with open(full, "rb") as f:
            total += len(published_bytes(name, f.read()))
    return {"files": len(names), "bytes": total}


def dir_entry(meta):
    path = meta["path"]
    full = os.path.join(ROOT, path.replace("/", os.sep))
    if not os.path.isdir(full):
        raise SystemExit("indexed directory missing on disk: %s" % path)
    cls, layer = comparability_for(path)
    entry = {
        "path": path + "/",
        "url": "%s/%s/" % (SITE, path),
        "title": meta["title"],
        "kind": meta["kind"],
        "layer": layer,
        "comparability_class": cls,
        "description": meta["description"],
        "gpu": meta.get("gpu"),
        "gpu_arch": meta.get("gpu_arch"),
        "session_date": meta.get("session_date"),
        "measurement_window": meta.get("measurement_window"),
        "license": LICENSE,
    }
    if meta.get("doi"):
        entry["doi"] = meta["doi"]
        entry["doi_url"] = "https://doi.org/" + meta["doi"]
    if meta.get("credit"):
        entry["credit"] = meta["credit"]
    if meta.get("source_link"):
        entry["source_link"] = meta["source_link"]
    if meta.get("code_ref"):
        entry["code_ref"] = meta["code_ref"]
    entry.update(dir_stats(full))
    return entry


def check_complete_coverage():
    """Fail if anything under data/ is not in the index (or allow-listed)."""
    indexed = {m["path"] for m in FILES}
    dir_covered = set()
    for dmeta in DIRS:
        dpath = os.path.join(ROOT, dmeta["path"].replace("/", os.sep))
        for name in os.listdir(dpath):
            dir_covered.add(
                os.path.relpath(os.path.join(dpath, name), ROOT).replace(os.sep, "/"))
    on_disk = set()
    base = os.path.join(ROOT, "data")
    for dirpath, _, names in os.walk(base):
        for name in names:
            rel = os.path.relpath(os.path.join(dirpath, name), ROOT).replace(os.sep, "/")
            if os.path.basename(rel) in NON_DATA_FILES:
                continue
            on_disk.add(rel)
    missing = sorted(on_disk - indexed - dir_covered)
    stale = sorted(indexed - on_disk)
    all_indexed = set(indexed)
    for dmeta in DIRS:
        all_indexed.add(dmeta["path"])
    no_class = sorted(all_indexed - set(COMPARABILITY_BY_PATH))
    extra_class = sorted(set(COMPARABILITY_BY_PATH) - all_indexed)
    if no_class:
        raise SystemExit(
            "indexed paths without a comparability_class (add them to "
            "COMPARABILITY_BY_PATH in build/make_data_index.py):\n  "
            + "\n  ".join(no_class))
    if extra_class:
        raise SystemExit(
            "COMPARABILITY_BY_PATH names paths that are not indexed:\n  "
            + "\n  ".join(extra_class))
    for cls, info in COMPARABILITY_CLASSES.items():
        if info.get("layer") not in LAYER_INFO:
            raise SystemExit(
                "comparability_class %r names unknown layer %r" % (cls, info.get("layer")))
    if missing:
        raise SystemExit(
            "data/ contains files without index metadata (add them to FILES or DIRS "
            "in build/make_data_index.py):\n  " + "\n  ".join(missing))
    if stale:
        raise SystemExit(
            "index metadata references files that no longer exist:\n  "
            + "\n  ".join(stale))


def render():
    import datetime
    entries = [index_entry(m) for m in FILES] + [dir_entry(m) for m in DIRS]
    layers = []
    for layer_id, info in LAYER_INFO.items():
        layer = {"id": layer_id}
        layer.update(info)
        layer["comparability_classes"] = [
            cls for cls, cinfo in COMPARABILITY_CLASSES.items()
            if cinfo.get("layer") == layer_id
        ]
        layer["files"] = [e["path"] for e in entries if e["layer"] == layer_id]
        layers.append(layer)
    index = {
        "schema": "quantenergy/data-index/1.1",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc)
            .strftime("%Y-%m-%dT%H:%M:%SZ"),
        "site": SITE,
        "license": LICENSE,
        "layers": layers,
        "comparability_classes": COMPARABILITY_CLASSES,
        "version_correspondence": VERSION_CORRESPONDENCE,
        "files": entries,
        "related": RELATED,
        "archives": ARCHIVES,
        "notes": NOTES,
    }
    return index, json.dumps(index, indent=2, ensure_ascii=False) + "\n"


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    check = "--check" in argv
    check_complete_coverage()
    index, blob = render()
    out = os.path.join(ROOT, "data", "index.json")
    if check:
        import re
        strip = lambda t: re.sub(r'"generated_utc": "[^"]*"',
                                 '"generated_utc": ""', t)
        current = ""
        if os.path.exists(out):
            with open(out, encoding="utf-8", newline="") as f:
                current = f.read()
        if strip(current) != strip(blob):
            raise SystemExit(
                "data/index.json is stale (its stats/entries differ from the "
                "files on disk); regenerate with: python3 build/make_data_index.py")
        print("data/index.json is up to date")
        return
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(blob)
    n_files = len(index["files"])
    n_bytes = sum(e["bytes"] for e in index["files"])
    print("wrote %s: %d files, %d related, %d archives, %.1f kB of data indexed"
          % (out, n_files, len(RELATED), len(ARCHIVES), n_bytes / 1024.0))


if __name__ == "__main__":
    main()

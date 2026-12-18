#!/usr/bin/env python3
"""Build the coverage matrix: what has been measured, and what nobody has measured yet.

Consolidates every energy measurement on the site into one grid of
(quantization method x GPU architecture) x model size, writes it as a CSV and renders
assets/coverage-matrix.png.

Sources, all already published here:
  build/measured.csv                                  29 anchors, five cards
  data/rtx4090_paired_energy_quality_2026-08-19.csv   10 rows with paired perplexity
  data/rtx4090_int8_repeats_2026-08-20.summary.csv     5 rows, n=3 each
  data/replications/*.json                             external contributions,
                                                       legacy generation-window only
  data/rtx4090_llamacpp_window_comparison_2026-09-24.summary.csv
                                                       llama.cpp, n=5, generation window

Every cell is on the generation window now: the bitsandbytes rows are the legacy
container generation window (the container starts NVML sampling after load,
quantization and warm-up - the "whole-process" label this grid once carried was
wrong - and each of the 10 iterations re-prefills the prompt inside that
window), and the llama.cpp row is re-cut from its archived 100 Hz power traces by
build/make_window_comparison.py. Current main, the schema-1.4-r13/r14
container/quickstart assets and the pinned Colab notebook instead measure
decode-only (2048-token prompt prefilled once per arm outside the sampler;
10 x 256 tokens decoded from the cached KV prefix), a separate
comparability class until the reference curves are refreshed: decode-only
reports are never folded into this grid (legacy_generation_window() admits a
report only when it declares legacy-generation-window or predates the v1.2
window_class / protocol_version fields; the first archived decode-only
replication, the 2026-12-18 A800 r14 bundle, is excluded). The llama.cpp
block is still drawn separately because it is a different runtime and workload
shape (one 576-token generation per run vs the container's 10 x 256 tokens) -
same measurement window, different animal, do not read across the line
carelessly.

    python3 build/make_coverage_matrix.py
"""
import csv
import difflib
import glob
import io
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BG = "#0b1020"
PANEL = "#111834"
TXT = "#e6ecff"
MUTED = "#93a0c4"
LINE = "#22305a"
SAVE = "#10b981"     # energy saving
COST = "#f43f5e"     # energy penalty
NEUTRAL = "#94a3b8"  # stack unknown / mixed: interval only, no direction
EMPTY = "#161d3a"

from coverage_grid import (ARCH_LABEL, ROWS, SIZES, SIZE_LABELS, SPLIT_BEFORE,
                          single_known_stack)


# Thermal mode tags, spec §4.6: c = cold, s = steady, u = unknown.
# §4.6.5: sessions recorded before the thermal block existed (the v1.1.0 seed
# dataset, the July/August supplementary sessions, the llama.cpp traces and
# pre-#29 external replications) have UNKNOWN thermal state - not cold.
# Post-#29 external reports carry a native thermal block and enter with their
# own mode tag. Comparisons MUST stay within one mode (§4.6.3), so every cell
# carries its mode tag.
THERMAL_TAG = {"cold": "c", "steady": "s", "unknown": "u"}


def cells_init():
    return {row: {s: {"deltas": [], "n": 0, "gpus": set(), "dppl": [], "thermal": set(),
                     "stacks": set(), "prov": set()}
                  for s in SIZES} for row in ROWS}


def add(cells, method, arch, params_b, delta_pct, n, gpu, dppl=None, thermal="unknown",
        prov=None, stack=None):
    key = (method, arch)
    if key not in cells or params_b not in cells[key]:
        raise KeyError(f"no cell for {key} @ {params_b}B")
    c = cells[key][params_b]
    c["deltas"].append(delta_pct)
    c["n"] += n
    c["gpus"].add(gpu)
    c["thermal"].add(thermal)
    # bitsandbytes version behind this row's direction; blank -> "unknown" so a
    # seed-session anchor can never borrow a stack tag it did not record.
    c["stacks"].add((stack or "").strip() or "unknown")
    if prov is not None:
        c["prov"].add(prov)
    if dppl is not None:
        c["dppl"].append(dppl)


LEGACY_SCHEMAS = ("ecocompute-energy/1.0", "ecocompute-energy/1.1",
                  "ecocompute-energy/1.2", "ecocompute-energy/1.3")


def legacy_generation_window(rep):
    """True only for reports of the legacy generation-window class.

    Decode-only-layer reports (Protocol v1.2 measurement.window_class:
    decode-only, or any class other than legacy-generation-window) are a
    separate comparability class and never enter this grid. Fail closed: a
    report that states no window class is admitted only when it also predates
    the v1.2 fields (no protocol_version and a schema version <= 1.3), which
    is every pre-r13 container report and pre-#29 community submission.
    """
    wc = (rep.get("measurement") or {}).get("window_class")
    if wc is not None:
        return wc == "legacy-generation-window"
    if rep.get("protocol_version") is not None:
        return False
    return rep.get("schema_version") in LEGACY_SCHEMAS


def thermal_label(modes):
    """One cell can mix provenance; the label is honest about the mix."""
    if not modes:
        return "unknown"
    if len(modes) == 1:
        return next(iter(modes))
    return "+".join(sorted(modes))


def load(cells):
    # ── 1. build/measured.csv: FP16 and quantized energy per 1k tokens on the same card ──
    for r in csv.DictReader(open(os.path.join(ROOT, "build", "measured.csv"))):
        fp16, quant = float(r["energy_fp16_j1k"]), float(r["energy_quant_j1k"])
        add(cells,
            "bnb INT8" if r["precision"] == "INT8" else "bnb NF4",
            r["arch"], float(r["params_b"]), (quant / fp16 - 1) * 100,
            int(r["n_trials"]), r["gpu"], stack=r.get("bnb"))

    # ── 2. RTX 4090 paired energy+quality, 2026-08-19 ──
    for r in csv.DictReader(open(os.path.join(
            ROOT, "data", "rtx4090_paired_energy_quality_2026-08-19.csv"))):
        add(cells,
            "bnb INT8" if r["precision"] == "INT8" else "bnb NF4",
            r["gpu_arch"], float(r["params_b"]), float(r["vs_fp16_energy_pct"]),
            int(r["n_trials"]), "RTX 4090",
            float(r["delta_perplexity_pct"]) if r["delta_perplexity_pct"] else None,
            stack=r.get("bitsandbytes"))

    # ── 3. RTX 4090 INT8 repeats, n=3 per cell ──
    for r in csv.DictReader(open(os.path.join(
            ROOT, "data", "rtx4090_int8_repeats_2026-08-20.summary.csv"))):
        add(cells, "bnb INT8", "ada", float(r["params_b"]),
            float(r["vs_fp16_energy_pct_mean"]), int(r["n_trials"]), "RTX 4090",
            float(r["delta_perplexity_pct"]) if r["delta_perplexity_pct"] else None)

    # ── 4. external replications ──
    #    Measured basis only (measurement_source: direct-nvml). Dataset-derived
    #    reference values are estimates and never enter this grid.
    #    Thermal: post-#29 reports carry a native thermal block (mode: cold |
    #    steady); pre-thermal-block submissions have no block and stay t=u.
    repl_index = {}
    try:
        with open(os.path.join(ROOT, "replications", "replications.json"), encoding="utf-8") as fh:
            for e in json.load(fh).get("entries", []):
                if e.get("window_class") == "decode-only":
                    continue
                if e.get("report"):
                    repl_index[os.path.basename(e["report"])] = (e.get("handle"), e.get("link"))
    except OSError:
        pass
    for path in sorted(glob.glob(os.path.join(ROOT, "data", "replications", "*.json"))):
        rep = json.load(open(path, encoding="utf-8"))
        res, wl = rep["results"], rep["workload"]
        if res.get("vs_fp16_energy_pct") is None:
            continue
        if rep.get("measurement_source", "direct-nvml") != "direct-nvml":
            continue
        if not legacy_generation_window(rep):
            # Separate comparability class (Protocol v1.2 window_class): never pooled here.
            print("skipping %s: window class %r is not legacy-generation-window"
                  % (os.path.relpath(path, ROOT).replace(os.sep, "/"),
                     (rep.get("measurement") or {}).get("window_class")), file=sys.stderr)
            continue
        handle, link = repl_index.get(os.path.basename(path), (None, None))
        prov = " ".join(p for p in (handle, f"({link})" if link else "") if p) or "community submission"
        thermal = (rep.get("thermal") or {}).get("mode") or "unknown"
        # post-#29 reports carry a quality block (perplexity, teacher-forced on
        # a vendored text after the power sampler stopped); pre-quality reports
        # have no block and the cell keeps an empty column.
        dppl = (rep.get("quality") or {}).get("delta_vs_fp16_pct")
        stack = ((rep.get("software") or {}).get("packages") or {}).get("bitsandbytes")
        add(cells, "bnb INT8" if wl["precision"] == "INT8" else "bnb NF4",
            rep["system_under_test"]["gpu_arch"], float(wl["params_b"]),
            float(res["vs_fp16_energy_pct"]), 1, rep["system_under_test"]["gpu"],
            dppl=float(dppl) if dppl is not None else None,
            thermal=thermal, prov=prov, stack=stack)

    # ── 5. llama.cpp GGUF, generation window re-cut from the raw traces ──
    #    (build/make_window_comparison.py; supersedes the decode-only figure
    #     this grid used to show. 576 tokens: one long generation per run,
    #     the closest shape to the container's 10 x 256-token iterations.)
    for r in csv.DictReader(open(os.path.join(
            ROOT, "data", "rtx4090_llamacpp_window_comparison_2026-09-24.summary.csv"))):
        if r["n_tokens"] != "576" or r["arm"] == "f16":
            continue
        add(cells, "llama.cpp Q4_0", "ada", 8.0,
            float(r["vs_fp16_pct_gen_th50"]), int(r["n_replicates"]), "RTX 4090", None)


def csv_body(cells):
    """The CSV payload shared by the writer and --check (no timestamps)."""
    rows = [
        ["# schema_version: coverage-matrix-csv/3 "
         "(v3: stack column with the bitsandbytes version behind each cell; "
         "v2: provenance column, neutral filename; v1: coverage_matrix_2026-09-09.csv)"],
        ["method", "gpu_arch", "params_b", "vs_fp16_energy_pct_mean",
         "vs_fp16_energy_pct_min", "vs_fp16_energy_pct_max",
         "n_measurements", "gpus", "delta_perplexity_pct_mean", "thermal_mode",
         "stack", "provenance", "denominator"],
    ]
    for (method, arch) in ROWS:
        denom = ("generation-only (re-cut from the raw trace)"
                 if method.startswith("llama.cpp")
                 else "legacy generation-window (container, per-iteration prefill)")
        for size in SIZES:
            c = cells[(method, arch)][size]
            if not c["deltas"]:
                continue
            d = c["deltas"]
            rows.append([method, arch, size, round(sum(d) / len(d), 1),
                         round(min(d), 1), round(max(d), 1), c["n"],
                         "; ".join(sorted(c["gpus"])),
                         round(sum(c["dppl"]) / len(c["dppl"]), 2) if c["dppl"] else "",
                         thermal_label(c["thermal"]),
                         "+".join(sorted(c["stacks"])) if c["stacks"] else "unknown",
                         "; ".join(sorted(c["prov"])) if c["prov"] else "maintainer",
                         denom])
    return rows


def _render_rows(rows):
    buf = io.StringIO()
    csv.writer(buf).writerows(rows)
    return buf.getvalue().splitlines()


def write_csv(cells, path, source_commit):
    import datetime
    # Reproducibility header (RFC 4180-style '#' preamble lines): when this
    # file was generated, from which commit, and in which layout version.
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = [[f"# generated_at: {now}"], [f"# source_commit: {source_commit}"]] + csv_body(cells)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)


def check_csv(cells):
    """CI gate: the committed CSV must equal a fresh regeneration from source data.

    The two reproducibility preamble lines (generated_at, source_commit) are
    allowed to differ; every schema/layout/data line must match exactly.
    """
    path = os.path.join(ROOT, "data", "coverage_matrix.csv")
    try:
        with open(path, encoding="utf-8-sig", newline="") as fh:
            raw = fh.read()
    except FileNotFoundError:
        print("FAIL: %s is missing - run build/make_coverage_matrix.py" % path,
              file=sys.stderr)
        return 1
    committed = [l for l in raw.splitlines()
                 if not l.startswith("# generated_at:")
                 and not l.startswith("# source_commit:")]
    want = _render_rows(csv_body(cells))
    if committed == want:
        print("coverage matrix CSV matches its source data (%d rows)" % len(want))
        return 0
    print("FAIL: data/coverage_matrix.csv is stale relative to its source data - "
          "run python3 build/make_coverage_matrix.py", file=sys.stderr)
    diff = difflib.unified_diff(committed, want, fromfile="data/coverage_matrix.csv",
                                tofile="regenerated", lineterm="")
    for line in list(diff)[:60]:
        print(line, file=sys.stderr)
    return 1


def colour(delta):
    """Sign carries the message; magnitude only modulates intensity."""
    mag = min(abs(delta) / 120.0, 1.0)
    base = SAVE if delta < 0 else COST
    alpha = 0.20 + 0.62 * mag
    return base, alpha


def render(cells, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    n_rows, n_cols = len(ROWS), len(SIZES)
    fig, ax = plt.subplots(figsize=(11.6, 5.4 + 0.5 * (n_rows - 7)), dpi=140)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    split_index = ROWS.index(SPLIT_BEFORE)
    gap = 0.55   # visual break where the runtime / workload shape changes

    def row_y(ri):
        return n_rows - 1 - ri - (gap if ri >= split_index else 0.0)

    filled = 0
    for ri, row in enumerate(ROWS):
        y = row_y(ri)
        for ci, size in enumerate(SIZES):
            c = cells[row][size]
            if c["deltas"]:
                filled += 1
                mean = sum(c["deltas"]) / len(c["deltas"])
                lo, hi = min(c["deltas"]), max(c["deltas"])
                ttag = "".join(sorted(THERMAL_TAG[m] for m in c["thermal"]))
                stacks = sorted(c["stacks"])
                st = stacks[0] if len(stacks) == 1 else "mixed"
                directional = single_known_stack(c["stacks"])
                if directional:
                    base, alpha = colour(mean)
                else:
                    # stack unknown or mixed: neutral grey, interval only, no direction
                    base, alpha = NEUTRAL, 0.32
                ax.add_patch(Rectangle((ci, y), 0.94, 0.9, facecolor=base, alpha=alpha,
                                       edgecolor=base, lw=1.0))
                if directional:
                    spread = hi - lo > 5
                    label = f"{mean:+.0f}%"
                    ax.text(ci + 0.47, y + (0.74 if spread else 0.64), label,
                            ha="center", va="center", color=TXT,
                            fontsize=11.5 if len(label) <= 4 else 10.2, fontweight="bold")
                    ax.text(ci + 0.47, y + (0.53 if spread else 0.41),
                            f"n={c['n']} \u00b7 t={ttag}",
                            ha="center", va="center", color=MUTED, fontsize=7.5)
                    ax.text(ci + 0.47, y + (0.36 if spread else 0.22),
                            f"bnb {st}", ha="center", va="center",
                            color=MUTED, fontsize=6.3)
                    if spread:
                        ax.text(ci + 0.47, y + 0.17, f"{lo:+.0f}\u2026{hi:+.0f}", ha="center",
                                va="center", color=MUTED, fontsize=6.4)
                else:
                    lo_s, hi_s = f"{lo:+.0f}", f"{hi:+.0f}"
                    if hi - lo < 1e-9 or lo_s == hi_s:
                        label = f"{lo:+.1f}%" if hi - lo < 1e-9 else f"{(lo + hi) / 2:+.1f}%"
                    elif lo > 0:
                        label = f"+{lo:.0f}\u2026{hi:.0f}%"
                    else:
                        label = f"{lo_s}\u2026{hi_s}%"
                    if len(label) <= 5:
                        size_main = 10.5
                    elif len(label) <= 6:
                        size_main = 9.6
                    elif len(label) <= 7:
                        size_main = 8.4
                    elif len(label) <= 8:
                        size_main = 7.3
                    else:
                        size_main = 6.4
                    ax.text(ci + 0.47, y + 0.68, label, ha="center", va="center",
                            color=TXT, fontsize=size_main, fontweight="bold")
                    ax.text(ci + 0.47, y + 0.48, f"n={c['n']} \u00b7 t={ttag}",
                            ha="center", va="center", color=MUTED, fontsize=7.5)
                    ax.text(ci + 0.47, y + 0.31, f"bnb {st}", ha="center", va="center",
                            color=MUTED, fontsize=6.3)
                    ax.text(ci + 0.47, y + 0.15, "no direction", ha="center", va="center",
                            color=MUTED, fontsize=6.4)
            else:
                ax.add_patch(Rectangle((ci, y), 0.94, 0.9, facecolor=EMPTY,
                                       edgecolor=LINE, lw=0.8, ls=(0, (3, 3))))
                ax.text(ci + 0.47, y + 0.45, "?", ha="center", va="center",
                        color="#3d4a75", fontsize=13, fontweight="bold")

    ax.text(-3.6, n_rows + 1.35,
            "Same word, opposite results: where quantization saved energy and where it cost energy",
            ha="left", va="center", color=TXT, fontsize=13, fontweight="bold")
    ax.text(-3.6, n_rows + 0.95,
            "Every published EcoCompute measurement, on one grid. "
            "NVML GPU-package power, batch 1, each cell measured against an FP16 baseline on the same card.",
            ha="left", va="center", color=MUTED, fontsize=9)

    for ci, lab in enumerate(SIZE_LABELS):
        ax.text(ci + 0.47, n_rows + 0.16, lab, ha="center", va="bottom",
                color=TXT, fontsize=10.5, fontweight="bold")
    ax.text(-0.25, n_rows + 0.16, "model size →", ha="right", va="bottom",
            color=MUTED, fontsize=9.5, style="italic")

    for ri, (method, arch) in enumerate(ROWS):
        y = row_y(ri)
        ax.text(-0.25, y + 0.58, method, ha="right", va="center",
                color=TXT, fontsize=10.5, fontweight="bold")
        ax.text(-0.25, y + 0.26, ARCH_LABEL[arch], ha="right", va="center",
                color=MUTED, fontsize=9)

    split_y = row_y(split_index) + 0.9 + gap / 2
    ax.plot([-3.6, n_cols], [split_y, split_y], color=LINE, lw=1.2)
    ax.text(n_cols - 0.06, split_y - 0.08,
            "below the line: llama.cpp — same generation window, different runtime and workload shape (1\u00d7576 tokens vs 10\u00d7256)",
            ha="right", va="top", color=MUTED, fontsize=8, style="italic")

    ax.text(-3.6, -1.17,
            "Change in energy per token vs FP16 on the same card.  "
            "Green = saved within one recorded stack,  red = cost more.  "
            "Grey = stack unknown or mixed: interval only, no direction.",
            ha="left", va="center", color=MUTED, fontsize=9)
    ax.text(-3.6, -1.57,
            f"{filled} of {n_rows * n_cols} cells measured.  "
            "Every ? is a run nobody has done — a free Colab T4 fills one in about half an hour.",
            ha="left", va="center", color=TXT, fontsize=9.5, fontweight="bold")
    ax.text(-3.6, -1.94,
            "t = thermal mode (spec \u00a74.6): c = cold \u00b7 s = steady \u00b7 u = unknown.  "
            "Maintainer cells are all t=u \u2014 recorded before the thermal block existed; unknown is not cold (\u00a74.6.5). "
            "The three Volta cells are t=c, produced natively by the post-schema-1.3 container (issues #42\u201344). "
            "Compare within a mode, never across (\u00a74.6.3); the thermal-block re-tests are deliberately not pooled here.",
            ha="left", va="center", color=MUTED, fontsize=8.2)
    ax.text(-3.6, -2.30,
            "bnb = bitsandbytes version behind the cell's rows; 'unknown' = archived session with no version columns, "
            "'mixed' = several versions pooled (full list in data/coverage_matrix.csv). "
            "Green/red means the mean and direction within one recorded stack; the 5090 3B NF4 cell moved from +11.7% (seed) "
            "to \u22128.0/\u22127.4% on bnb 0.50.2, so unknown/mixed cells show only their interval, in grey.",
            ha="left", va="center", color=MUTED, fontsize=8.2)
    ax.text(-3.6, -2.66,
            "Volta row: community contribution by @OliverYanghoo, n=1 per cell, disclosed deviation torch 2.6.0+cu124 "
            "(the pinned CUDA-13 stack ships no sm70 wheel) \u2014 displayed, annotated, never fitted. "
            "Same rule as the 5090 9-20 session: a deviation from the pins is shown, not hidden.",
            ha="left", va="center", color=MUTED, fontsize=8.2)
    ax.text(-3.6, -3.0,
            "Not on this grid: decode-only-layer reports (Protocol v1.2 window_class: decode-only) are a separate "
            "comparability class \u2014 never pooled with these legacy generation-window rows. The first archived one, the "
            "2026-12-18 @bochencs A800 r14 replication (three trials), is listed in the gallery and data/replications/ only.",
            ha="left", va="center", color=MUTED, fontsize=8.2)
    ax.text(n_cols + 0.05, -1.57, "quantenergy.tech · CC BY 4.0", ha="right", va="center",
            color=MUTED, fontsize=8.5)

    ax.set_xlim(-3.7, n_cols + 0.1)
    ax.set_ylim(-3.35, n_rows + 1.7)
    ax.axis("off")
    fig.tight_layout(pad=0.6)
    fig.savefig(path, facecolor=BG, bbox_inches="tight")
    print(f"wrote {path}  ({filled}/{n_rows * n_cols} cells filled)")


def main():
    import subprocess
    cells = cells_init()
    load(cells)
    if "--check" in sys.argv[1:]:
        return check_csv(cells)
    try:
        source_commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
            capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        source_commit = "unknown"
    csv_path = os.path.join(ROOT, "data", "coverage_matrix.csv")
    write_csv(cells, csv_path, source_commit)
    print(f"wrote {csv_path}")
    render(cells, os.path.join(ROOT, "assets", "coverage-matrix.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

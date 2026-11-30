#!/usr/bin/env python3
"""make_figures.py -- re-draws every figure of the manuscript
"Machine-Reproducible Energy Measurement for Quantized LLM Inference"
from the published data directory (Zenodo v1.2.0 deposit or a quant-energy
checkout). No plotted point was entered by hand.

    python3 make_figures.py <data-dir> <output-dir>

Requires matplotlib and numpy. Outputs fig1..fig7 as PDF and PNG.
"""
import csv
import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------- palette
C_T4 = "#1f77b4"       # Turing blue
C_4090D = "#d95f02"    # Ada orange
C_5090 = "#009e73"     # Blackwell green
C_5090_SEP = "#7fbf7b" # September stack (lighter green, open markers)
C_A800 = "#cc79a7"     # Ampere pink
C_EXT = "#7f7f7f"      # community star
C_INT8 = "#c44e52"     # INT8 red
C_NF4 = "#1f77b4"      # NF4 blue

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 9,
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})

FLOOR = 5.0


def find_file(root, name):
    for sub in ("", "build", "data"):
        p = pathlib.Path(root) / sub / name
        if p.exists():
            return p
    raise FileNotFoundError(name)


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pct(a, b):
    return (a / b - 1.0) * 100.0


# ------------------------------------------------------------- data loads
def load_platforms(root):
    rows = read_rows(find_file(root, "measured.csv"))
    order = ["T4", "RTX 4090D", "RTX 5090", "A800"]
    out = {}
    for r in rows:
        if r["precision"] != "NF4" or r["gpu"] not in order:
            continue
        out.setdefault(r["gpu"], []).append(
            (float(r["params_b"]),
             pct(float(r["energy_quant_j1k"]), float(r["energy_fp16_j1k"]))))
    for k in out:
        out[k].sort()
    return [(p, out[p]) for p in order]


def load_sep5090(root):
    rows = read_rows(find_file(root, "rtx5090_bnb_2026-09-20.summary.csv"))
    pts = []
    for r in rows:
        if r["precision"] != "NF4":
            continue
        mean = (float(r["A_vs_fp16_pct"]) + float(r["B_vs_fp16_pct"])) / 2
        pts.append((float(r["params_b"]), mean))
    pts.sort()
    return pts


def load_external(root):
    p = pathlib.Path(root) / "data" / "replications"
    if not p.exists():
        p = pathlib.Path(root) / "replications"
    out = []
    for f in sorted(p.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        gpu = d.get("system_under_test", {}).get("gpu", "")
        if "3050 Ti" not in gpu:
            continue  # fig1 plots the single contributed 3050 Ti point
        out.append((d["workload"]["model_name"],
                    d["results"]["vs_fp16_energy_pct"]))
    return out


def load_paired(root):
    rows = read_rows(find_file(root,
                "rtx4090_paired_energy_quality_2026-08-19.csv"))
    return rows


def load_repeats(root):
    rows = read_rows(find_file(root,
                "rtx4090_int8_repeats_2026-08-20.summary.csv"))
    out = []
    for r in rows:
        out.append((float(r["params_b"]),
                    float(r["vs_fp16_energy_pct_mean"]),
                    float(r["vs_fp16_energy_pct_sd"])))
    return out


def load_july_int8(root):
    rows = read_rows(find_file(root, "measured.csv"))
    out = []
    for r in rows:
        if r["gpu"] == "RTX 4090" and r["precision"] == "INT8" \
                and "July 2026" in r.get("note", ""):
            out.append((float(r["params_b"]),
                        pct(float(r["energy_quant_j1k"]),
                            float(r["energy_fp16_j1k"]))))
    out.sort()
    return out


def load_runtime(root):
    rows = read_rows(find_file(root,
                "rtx4090_llamacpp_gguf_v2_2026-09-03.summary.csv"))
    return rows


def load_carbon(root):
    """gCO2e per 1000 generated tokens vs FP16, paired session."""
    rows = load_paired(root)
    GRID = 475.0  # gCO2e/kWh, illustrative grid factor used in the paper
    out = []
    for r in rows:
        de_j = float(r["energy_j_per_1k_tok"]) - \
            float(r["fp16_energy_j_per_1k_tok"])
        out.append((float(r["params_b"]), r["precision"],
                    de_j * GRID / 3.6e6))
    return out


# ------------------------------------------------------------------ fig 1
def fig1(root, outdir):
    plats = load_platforms(root)
    sep = load_sep5090(root)
    ext = load_external(root)
    styles = {"T4": (C_T4, "o", "Tesla T4 (Turing)"),
              "RTX 4090D": (C_4090D, "s", "RTX 4090D (Ada)"),
              "RTX 5090": (C_5090, "^", "RTX 5090 (Jan 2026 stack)"),
              "A800": (C_A800, "D", "A800 (Ampere)")}
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    # brackets: January 3.0-7.0B and September 0.5-3.0B (both flanks clear
    # the floor in their own session)
    ax.axvspan(3.0, 7.0, color=C_5090, alpha=0.10, lw=0)
    ax.axvspan(0.5, 3.0, color=C_5090_SEP, alpha=0.13, lw=0)
    ax.text(4.7, 30, "RTX 5090 bracket\n3.0\u20137.0 B (Jan 2026)",
            ha="center", color=C_5090, fontsize=8)
    ax.text(1.7, 46, "RTX 5090 bracket\n0.5\u20133.0 B\n(Sep 2026 stack)",
            ha="center", color="#4a8f4a", fontsize=8)
    for plat, pts in plats:
        c, m, lab = styles[plat]
        xs, ys = zip(*pts)
        ax.plot(xs, ys, ":", color=c, marker=m, ms=6, lw=1.4, label=lab,
                zorder=3)
    xs, ys = zip(*sep)
    ax.plot(xs, ys, ":", color=C_5090_SEP, marker="^", ms=7, mfc="white",
            mec=C_5090, mew=1.4, lw=1.4,
            label="RTX 5090 (Sep 2026 stack)", zorder=3)
    ax.axhline(0, color="k", lw=0.9, zorder=2)
    for name, d in ext:
        ax.plot(1.1, d, marker="*", ms=14, color=C_EXT, ls="none",
                label="RTX 3050 Ti (community, $n=1$)", zorder=4)
    ax.annotate("T4 1.1\u20133.0 B:\nnear zero, not resolved", xy=(2.2, -0.8),
                xytext=(2.0, 5), color=C_T4, fontsize=8, ha="center",
                arrowprops=dict(arrowstyle="-", color=C_T4, lw=0.8))
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 3, 7, 14])
    ax.set_xticklabels(["0.5", "1", "2", "3", "7", "14"])
    ax.minorticks_off()
    ax.set_xlabel("Parameters $N$ (B)")
    ax.set_ylabel("NF4 $\\Delta E$ vs FP16 (%)")
    ax.set_ylim(-40, 62)
    ax.legend(loc="lower left", fontsize=7.5, ncol=1)
    fig.tight_layout()
    for ext_ in ("pdf", "png"):
        fig.savefig(outdir / ("fig1_platforms." + ext_), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ fig 2
def fit_curve(pts):
    xs = np.array([1.0 / n for n, _ in pts])
    ys = np.array([y for _, y in pts])
    b, a = np.polyfit(xs, ys, 1)
    return a, b


def fig2(root, outdir):
    plats = load_platforms(root)
    panels = {"T4": ("Tesla T4 (Turing)", C_T4, 1.56, None, True),
              "RTX 4090D": ("RTX 4090D (Ada)", C_4090D, None, None, False),
              "RTX 5090": ("RTX 5090 (Blackwell)", C_5090, 4.42,
                           (2.7, 5.1), False),
              "A800": ("A800 (Ampere)", C_A800, None, None, False)}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    for ax, (plat, pts) in zip(axes.flat, plats):
        title, c, nstar, band, dagger = panels[plat]
        a, b = fit_curve(pts)
        xs, ys = zip(*pts)
        ax.axhline(0, color="k", lw=0.9)
        if nstar:
            if band:
                ax.axvspan(band[0], band[1], color=c, alpha=0.12, lw=0)
            ax.axvline(nstar, color=c, ls="--", lw=1.0)
        lo, hi = min(xs) * 0.92, max(xs) * 1.18
        grid = np.linspace(lo, hi, 200)
        ax.plot(grid, a + b / grid, "-", color=c, lw=1.6)
        ax.plot(xs, ys, "o", color=c, ms=6, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(lo * 0.85, hi * 1.1)
        ticks = [t for t in (0.5, 1, 2, 3, 4, 7, 9, 14) if lo <= t <= hi]
        ax.set_xticks(ticks)
        ax.set_xticklabels(["%g" % t for t in ticks])
        ax.minorticks_off()
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("$N$ (B)")
        ax.set_ylabel("$\\Delta E$ (%)")
        if plat == "T4":
            ax.annotate("fit implies $N^{*}$=1.56 B\n(flanks below floor;\n"
                        "not resolved)", xy=(3.0, -1.5), xytext=(4.1, 2.0),
                        color=c, fontsize=7.5, ha="center")
        elif nstar:
            fx = (math.log(nstar) - math.log(lo * 0.85)) / \
                 (math.log(hi * 1.1) - math.log(lo * 0.85))
            ax.text(fx + 0.02, 0.08, "$N^{*}=%.2f$ B" % nstar, color=c,
                    fontsize=8, transform=ax.transAxes)
        if plat == "RTX 4090D":
            ax.text(0.55, 0.10, "no crossing resolved\ninside measured range",
                    color=c, fontsize=7.5, ha="center",
                    transform=ax.transAxes)
        if plat == "A800":
            ax.text(0.5, 0.10, "near zero throughout;\nno crossing resolved",
                    color=c, fontsize=7.5, ha="center",
                    transform=ax.transAxes)
    fig.tight_layout()
    for ext_ in ("pdf", "png"):
        fig.savefig(outdir / ("fig2_fits." + ext_), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ fig 3
def fig3(root, outdir):
    rows = load_paired(root)
    int8 = {}
    nf4 = {}
    for r in rows:
        d = (float(r["params_b"]),
             float(r["vs_fp16_energy_pct"]),
             float(r["avg_power_w"]),
             float(r["throughput_tok_s"]))
        (int8 if r["precision"] == "INT8" else nf4)[float(r["params_b"])] = d
    sizes = sorted(int8)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.4))
    bars = [int8[s][1] for s in sizes]
    a1.bar(range(len(sizes)), bars, color=C_INT8, width=0.55)
    for i, (s, v) in enumerate(zip(sizes, bars)):
        a1.text(i, v + 12, "+%d" % round(v), ha="center", color=C_INT8,
                fontsize=8)
    a1.set_xticks(range(len(sizes)))
    a1.set_xticklabels(["%g" % s for s in sizes])
    a1.set_xlabel("Parameters $N$ (B)")
    a1.set_ylabel("INT8 $\\Delta E$ vs FP16 (%)")
    a1.set_title("(a) Energy penalty, paired session ($n=1$)", fontsize=9)
    a1.set_ylim(0, 700)
    x = np.arange(len(sizes))
    w = 0.36
    a2.bar(x - w / 2, [nf4[s][2] for s in sizes], w, color=C_NF4,
           label="NF4 power (W)")
    a2.bar(x + w / 2, [int8[s][2] for s in sizes], w, color=C_INT8,
           label="INT8 power (W)")
    a2.set_ylim(0, 200)
    a2.set_ylabel("Average package power (W)")
    a3 = a2.twinx()
    a3.plot(x, [nf4[s][3] for s in sizes], "o-", color=C_NF4, ms=5,
            label="NF4 tok/s")
    a3.plot(x, [int8[s][3] for s in sizes], "s-", color=C_INT8, ms=5,
            label="INT8 tok/s")
    a3.set_ylabel("Decode throughput (tok/s)")
    a3.set_ylim(0, 70)
    a2.set_xticks(x)
    a2.set_xticklabels(["%g" % s for s in sizes])
    a2.set_xlabel("Parameters $N$ (B)")
    a2.set_title("(b) Power is flat; throughput collapses", fontsize=9)
    h1, l1 = a2.get_legend_handles_labels()
    h2, l2 = a3.get_legend_handles_labels()
    a2.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
    fig.tight_layout()
    for ext_ in ("pdf", "png"):
        fig.savefig(outdir / ("fig3_int8." + ext_), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ fig 4
def fig4(root, outdir):
    reps = load_repeats(root)
    paired = {float(r["params_b"]): float(r["vs_fp16_energy_pct"])
              for r in load_paired(root) if r["precision"] == "INT8"}
    july = load_july_int8(root)
    xs = [r[0] for r in reps]
    means = [r[1] for r in reps]
    sds = [r[2] for r in reps]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.plot(xs, [paired[x] for x in xs], "--s", color="#e08214", ms=6,
            label="2026-08-19, $n=1$ (paired session)")
    jx, jy = zip(*july)
    ax.plot(jx, jy, ":^", color=C_T4, ms=6,
            label="July 2026, $n=1$ (superseded session)")
    ax.errorbar(xs, means, yerr=sds, fmt="-o", color=C_INT8, ms=6,
                capsize=3, label="2026-08-20, $n=3$ (mean $\\pm$ SD)")
    ax.annotate("136 pp\ngap", xy=(3.0, 271), xytext=(3.25, 190),
                fontsize=8, ha="center",
                arrowprops=dict(arrowstyle="<->", lw=0.9))
    ax.text(0.55, 60, "Between-session gap across sizes:\n"
            "56--339 pp = 14--89$\\times$ the within-session SD",
            fontsize=8)
    ax.set_xlabel("Parameters $N$ (B)")
    ax.set_xticks(xs)
    ax.set_ylabel("INT8 $\\Delta E$ vs FP16 (%)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    for ext_ in ("pdf", "png"):
        fig.savefig(outdir / ("fig4_repeats." + ext_), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ fig 5
def fig5(root, outdir):
    rows = load_paired(root)
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for prec, c, m, lab in (("NF4", C_NF4, "o", "NF4 (same runs as its FP16"
                             " baseline)"),
                            ("INT8", "#d95f02", "s",
                             "INT8 (same runs as its FP16 baseline)")):
        xs = [float(r["delta_perplexity_pct"]) for r in rows
              if r["precision"] == prec]
        ys = [float(r["vs_fp16_energy_pct"]) for r in rows
              if r["precision"] == prec]
        ax.plot(xs, ys, m, color=c, ms=7, label=lab)
        for r in rows:
            if r["precision"] == prec:
                ax.annotate("%g B" % float(r["params_b"]),
                            (float(r["delta_perplexity_pct"]),
                             float(r["vs_fp16_energy_pct"])),
                            textcoords="offset points", xytext=(8, 4),
                            fontsize=7.5, color=c)
    ax.axhline(0, color="k", lw=0.9)
    ax.text(11.5, 430, "energy ranking $\\neq$ quality ranking:\n"
            "INT8 is cheap on quality and dear on energy;\n"
            "NF4 the reverse", fontsize=9, style="italic", ha="left")
    ax.set_xlabel("Quality cost: $\\Delta$ perplexity vs FP16 (%)")
    ax.set_ylabel("Energy cost, $\\Delta E$ vs FP16 (%)")
    ax.set_ylim(-60, 620)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    for ext_ in ("pdf", "png"):
        fig.savefig(outdir / ("fig5_quality." + ext_), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ fig 6
def fig6(root, outdir):
    rows = load_runtime(root)
    labels = ["F16", "Q4_0\n(ours)", "Q4_0\n(MLPerf file)"]
    powers = [float(r["decode_avg_power_w"]) for r in rows]
    energies = [float(r["energy_j_per_1k_tok"]) for r in rows]
    thr = [float(r["throughput_tok_s"]) for r in rows]
    cols = ["#7f7f7f", C_NF4, "#6baed6"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.4))
    a1.bar(range(3), powers, color=cols, width=0.55)
    for i, v in enumerate(powers):
        a1.text(i, v + 6, "%d W" % round(v), ha="center", fontsize=8)
    a1.set_xticks(range(3))
    a1.set_xticklabels(labels)
    a1.set_ylabel("Decode power (W)")
    a1.set_title("(a) Quantized arms draw more power", fontsize=9)
    a1.set_ylim(0, 380)
    a2.bar(range(3), energies, color=cols, width=0.55)
    for i, v in enumerate(energies):
        a2.text(i, v + 90, "%d J" % round(v), ha="center", fontsize=8)
    a2.set_xticks(range(3))
    a2.set_xticklabels(labels)
    a2.set_ylabel("Decode energy (J / 1k tokens)")
    a2.set_ylim(0, 5600)
    a2.set_title("(b) ... and still cost far less energy", fontsize=9)
    a3 = a2.twinx()
    a3.plot(range(3), thr, "D--", color=C_INT8, ms=6)
    for i, v in enumerate(thr):
        a3.annotate("%d tok/s" % round(v), (i, v), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8, color=C_INT8)
    a3.set_ylabel("Throughput (tok/s)", color=C_INT8)
    a3.tick_params(axis="y", colors=C_INT8)
    a3.set_ylim(0, 230)
    fig.tight_layout()
    for ext_ in ("pdf", "png"):
        fig.savefig(outdir / ("fig6_runtime." + ext_), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ fig 7
def fig7(root, outdir):
    rows = load_carbon(root)
    order = []
    for s in (0.5, 1.1, 1.5, 3.0, 7.0):
        for prec in ("INT8", "NF4"):
            order.append((s, prec))
    vals = []
    for s, prec in order:
        v = [c for (p, pr, c) in rows if p == s and pr == prec][0]
        vals.append(v)
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    cols = ["#d95f02" if pr == "INT8" else C_NF4 for _, pr in order]
    bars = ax.bar(range(len(order)), vals, color=cols, width=0.6,
                  hatch="//" if False else None)
    for i, (b, (s, pr)) in enumerate(zip(bars, order)):
        hatch = "//" if pr == "INT8" else None
        b.set_hatch(hatch)
        ax.annotate("%.3f" % b.get_height(), (i, b.get_height()),
                    textcoords="offset points",
                    xytext=(0, 4 if b.get_height() >= 0 else -11),
                    ha="center", fontsize=7.5)
    ax.axhline(0, color="k", lw=0.9)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(["%g B\n%s" % (s, pr) for s, pr in order], fontsize=8)
    ax.set_ylabel("gCO$_2$e per 1000 generated tokens\n(vs FP16, GPU package"
                  " only)")
    ax.set_title("Illustrative carbon arithmetic per 1000 generated tokens: "
                 "sign differs by format and by\nmodel size on the same card "
                 "(475 gCO$_2$e/kWh, GPU package only)", fontsize=9)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C_NF4),
                       plt.Rectangle((0, 0), 1, 1, color="#d95f02",
                                     hatch="//")],
              labels=["NF4 (unhatched)", "INT8 (hatched)"], fontsize=8,
              loc="upper left")
    fig.tight_layout()
    for ext_ in ("pdf", "png"):
        fig.savefig(outdir / ("fig7_carbon." + ext_), dpi=200)
    plt.close(fig)


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    root, outdir = sys.argv[1], pathlib.Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    for fn in (fig1, fig2, fig3, fig4, fig5, fig6, fig7):
        fn(root, outdir)
        print("wrote", fn.__name__)
    print("all figures written to", outdir)


if __name__ == "__main__":
    main()

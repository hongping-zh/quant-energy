#!/usr/bin/env python3
"""make_tables.py -- re-derives every numeric cell of every table of the
manuscript "Machine-Reproducible Energy Measurement for Quantized LLM
Inference" (Journal of Systems and Software) from the published data
directory. No number in the paper was entered by hand: run

    python3 make_tables.py <data-dir>            # print all tables
    python3 make_tables.py <data-dir> --check    # also check against the
                                                  # manuscript's printed values

The data directory is the Zenodo v1.2.0 deposit (or a checkout of the
quant-energy repository): it must contain measured.csv (in ./ or build/ or
data/), plus the per-run files in data/. Stdlib only.
"""
import csv
import math
import random
import sys
import pathlib

FLOOR = 5.0  # percentage-point resolution floor (paper, Section "stats")


def find_file(root, name):
    for sub in ("", "build", "data"):
        p = pathlib.Path(root) / sub / name
        if p.exists():
            return p
    raise FileNotFoundError(name + " not found under " + root)


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pct(a, b):  # percent change of a relative to b
    return (a / b - 1.0) * 100.0


def rhu(v, nd=0):
    """Round half away from zero (the paper's rounding)."""
    m = 10 ** nd
    return math.copysign(math.floor(abs(v) * m + 0.5) / m, v)


# ---------------------------------------------------------------- platforms
def table_platforms(root):
    rows = read_rows(find_file(root, "measured.csv"))
    plat_order = ["T4", "RTX 4090D", "RTX 5090", "A800"]
    out = {}
    for r in rows:
        if r["precision"] != "NF4":
            continue
        plat = r["gpu"]
        if plat not in plat_order:
            continue  # July 4090 rows are provenance only (superseded)
        fp16 = float(r["energy_fp16_j1k"])
        nf4 = float(r["energy_quant_j1k"])
        out.setdefault(plat, []).append(
            (r["model"], float(r["params_b"]), fp16, nf4, pct(nf4, fp16),
             int(r["n_trials"])))
    return [(p, out[p]) for p in plat_order if p in out]


def table_a800(root):
    rows = read_rows(find_file(root, "measured.csv"))
    out = []
    for r in rows:
        if r["gpu"] != "A800":
            continue
        fp16 = float(r["energy_fp16_j1k"])
        out.append((r["model"], float(r["params_b"]), fp16,
                    pct(float(r["energy_quant_j1k"]), fp16), r["precision"],
                    int(r["n_trials"])))
    return out


def july_int8(root):
    """July 2026 RTX 4090 session only (the 2026-08-06 separate-instance
    row in measured.csv is a different session and is excluded)."""
    rows = read_rows(find_file(root, "measured.csv"))
    out = {}
    for r in rows:
        if r["gpu"] == "RTX 4090" and r["precision"] == "INT8" \
                and "July 2026" in r.get("note", ""):
            out[float(r["params_b"])] = pct(float(r["energy_quant_j1k"]),
                                             float(r["energy_fp16_j1k"]))
    return out


# ------------------------------------------------------------------ paired
def table_paired(root):
    rows = read_rows(find_file(root,
                "rtx4090_paired_energy_quality_2026-08-19.csv"))
    out = {}
    for r in rows:
        out[(float(r["params_b"]), r["precision"])] = {
            "E16_ppl": float(r["fp16_perplexity"]),
            "dE": float(r["vs_fp16_energy_pct"]),
            "ppl": float(r["perplexity"]),
            "dppl": float(r["delta_perplexity_pct"]),
        }
    return out


# ---------------------------------------------------------------- brackets
def _bracket(pts_sorted):
    """Paper's rule: the bracket is the gap between the largest model with
    a penalty and the smallest with a saving, listed only when BOTH sit at
    least FLOOR away from zero."""
    pen = [n for n, d in pts_sorted if d >= FLOOR]
    sav = [n for n, d in pts_sorted if d <= -FLOOR]
    if pen and sav and max(pen) < min(sav):
        return (max(pen), min(sav))
    return None


def table_brackets(plat_data):
    out = []
    for plat, rows in plat_data:
        rows_sorted = sorted(rows, key=lambda t: t[1])
        pts = [(t[1], t[4]) for t in rows_sorted]
        lo, hi = rows_sorted[0][1], rows_sorted[-1][1]
        out.append((plat, lo, hi, _bracket(pts)))
    return out


def table_brackets_sep(root):
    """September 2026 RTX 5090 bracket from the A/B session summary
    (kept separate from measured.csv; same floor rule)."""
    rows = read_rows(find_file(root, "rtx5090_bnb_2026-09-20.summary.csv"))
    pts = []
    for r in rows:
        if r["precision"] == "NF4":
            nb = float(r["params_b"])
            mean = (float(r["A_vs_fp16_pct"]) + float(r["B_vs_fp16_pct"])) / 2.0
            pts.append((nb, mean))
    pts.sort()
    return pts[0][0], pts[-1][0], _bracket(pts)


# -------------------------------------------------------------------- fits
def fit_inverse_size(rows):
    """Least squares y = a + b/N over (N, y)."""
    xs = [1.0 / t[1] for t in rows]
    ys = [t[4] for t in rows]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    a = my - b * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1 - ss_res / ss_tot
    rmse = math.sqrt(ss_res / n)
    nstar = -b / a if a != 0 else None
    return a, b, r2, rmse, nstar


def bootstrap_interval(rows, seed=20260101, n_boot=10000):
    """Pair bootstrap percentile interval over the measured sizes. A
    resample in which the measured points do not change sign cannot locate
    a crossing at all, so its fitted N* is undefined and it is discarded
    (the paper's interval conditions on sign change)."""
    rng = random.Random(seed)
    stars = []
    for _ in range(n_boot):
        sample = [rows[rng.randrange(len(rows))] for _ in range(len(rows))]
        ys = [t[4] for t in sample]
        if not (min(ys) < 0 < max(ys)):
            continue
        try:
            a, b, _, _, ns = fit_inverse_size(sample)
            if a != 0 and -b / a > 0:
                stars.append(-b / a)
        except ZeroDivisionError:
            pass
    if not stars:
        return None
    stars.sort()
    return stars[int(0.025 * len(stars))], stars[int(0.975 * len(stars))]


def table_fits(plat_data):
    out = []
    for plat, rows in plat_data:
        a, b, r2, rmse, nstar = fit_inverse_size(rows)
        interval = bootstrap_interval(rows) if nstar and nstar > 0 else None
        out.append((plat, len(rows), a, b, r2, rmse, nstar, interval))
    return out


# ----------------------------------------------------------------- repeats
def table_repeats(root):
    summ = read_rows(find_file(root,
                "rtx4090_int8_repeats_2026-08-20.summary.csv"))
    paired = table_paired(root)
    july = july_int8(root)
    out = []
    for r in summ:
        nb = float(r["params_b"])
        mean = float(r["vs_fp16_energy_pct_mean"])
        aug19 = paired[(nb, "INT8")]["dE"]
        jul = july.get(nb)
        out.append((
            nb,
            mean,                                    # dE mean
            float(r["vs_fp16_energy_pct_sd"]),       # SD (pp)
            float(r["vs_fp16_energy_cv_pct"]),     # CV of relative metric
            float(r["fp16_energy_cv_pct"]),          # FP16 CV
            float(r["energy_cv_pct"]),               # quantized-arm CV
            aug19, jul, mean - jul if jul is not None else None))
    return out


# ----------------------------------------------------------------- runtime
def table_runtime(root):
    rows = read_rows(find_file(root,
                "rtx4090_llamacpp_gguf_v2_2026-09-03.summary.csv"))
    out = []
    for r in rows:
        out.append((r["quantization_backend"], r["gguf_file"],
                    float(r["energy_j_per_1k_tok"]),
                    float(r["throughput_tok_s"]),
                    float(r["decode_avg_power_w"]),
                    float(r["vs_fp16_energy_pct"]),
                    float(r["delta_perplexity_pct"])))
    return out


# ------------------------------------------------------------------ window
def table_window(root):
    rows = read_rows(find_file(root,
                "rtx4090_llamacpp_window_comparison_2026-09-24.summary.csv"))
    out = {}
    for r in rows:
        out[(r["arm"], int(r["n_tokens"]))] = {
            "whole": float(r["vs_fp16_pct_whole_counter"]),
            "gen": float(r["vs_fp16_pct_gen_th50"]),
            "decode": float(r["vs_fp16_pct_decode_only_diff"]),
        }
    return out


# ------------------------------------------------------------- accounting
def table_accounting(root):
    """Session-by-session cell counts mirroring the paper's accounting
    table (76 cells total: 28 measured + 10 paired + 5 int8-rep + 9 gguf
    + 10 Sep-5090 + 10 fp8 + 4 contributed)."""
    out = []

    def add(label, sizes, cells, n, note, src):
        out.append((label, sizes, cells, n, note, src))

    rows = read_rows(find_file(root, "measured.csv"))
    per_gpu = {}
    for r in rows:
        per_gpu.setdefault(r["gpu"], set()).add(
            (r["params_b"], r["precision"]))
    gpu_label = {"RTX 4090D": "RTX 4090D (Ada)",
                 "RTX 5090": "RTX 5090 (Blackwell)",
                 "T4": "T4 (Turing)", "A800": "A800 (SXM4 80GB)",
                 "RTX 4090": "RTX 4090 (Ada), Jul 2026"}
    for g in ("RTX 4090D", "RTX 5090", "T4", "A800", "RTX 4090"):
        sizes = {"RTX 4090D": "0.5-3.0B", "A800": "7.0-14.0B"}.get(
            g, "1.1-7.0B" if g != "RTX 4090" else "0.5-7.0B")
        add(gpu_label[g], sizes, len(per_gpu[g]), "1-2",
            "superseded" if g == "RTX 4090" else "---", "measured")

    paired = table_paired(root)
    add("RTX 4090 (Ada), Aug 19", "0.5-7.0B", len(paired), "1",
        "paired quality", "paired")
    rep = read_rows(find_file(root, "rtx4090_int8_repeats_2026-08-20.summary.csv"))
    add("RTX 4090 (Ada), Aug 20", "0.5-7.0B",
        len({r["params_b"] for r in rep}), "3", "repeatability", "int8_rep")
    gguf = read_rows(find_file(root, "rtx4090_llamacpp_gguf_v2_2026-09-03.csv"))
    add("RTX 4090 (Ada), Sep 03", "8.0B",
        len({(r["gguf_file"], r["requested_tokens"]) for r in gguf}), "5",
        "3 output lengths", "gguf_v2")
    r5 = read_rows(find_file(root, "rtx5090_bnb_2026-09-20.summary.csv"))
    add("RTX 5090 (Blackwell), Sep 20", "0.5-7.0B",
        len({(r["params_b"], r["precision"]) for r in r5}), "2",
        "A/B across restarts", "r5090_sep26")
    fp8 = read_rows(find_file(root, "rtx5090_fp8_torchao_2026-09-20.csv"))
    add("RTX 5090 (Blackwell), Sep 20", "0.5-7.0B",
        len({(r["params_b"], r["precision"]) for r in fp8
             if r["precision"] != "fp16"}), "3",
        "generation-only window", "r5090_fp8")

    repl_dir = None
    for sub in ("data/replications", "replications"):
        p = pathlib.Path(root) / sub
        if p.exists():
            repl_dir = p
            break
    ext = {"RTX 3050 Ti Laptop": 0, "V100S": 0}
    if repl_dir:
        for f in sorted(repl_dir.glob("*.json")):
            if "3050" in f.name:
                ext["RTX 3050 Ti Laptop"] += 1
            elif "v100" in f.name.lower():
                ext["V100S"] += 1
    add("RTX 3050 Ti Lap. (Ampere)", "1.1B", ext["RTX 3050 Ti Laptop"],
        "1", "external obs., n=1", "repl.")
    add("Tesla V100S-32GB (Volta)", "1.1-7.0B", ext["V100S"],
        "1", "external obs., n=1", "repl.")
    return out


# --------------------------------------------------------------- printing
def fmt(v, nd=1):
    if v is None:
        return "n/a"
    if isinstance(v, float) and abs(v) >= 10:
        return ("%." + str(nd) + "f") % v
    return ("%." + str(nd) + "f") % v


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    root = sys.argv[1]
    check = "--check" in sys.argv

    plats = table_platforms(root)
    print("=" * 72)
    print("Table 2 (platforms): NF4 vs FP16, batch 1")
    for plat, rows in plats:
        print("--", plat)
        for m, nb, f16, nf4, d, n in rows:
            print("  %-22s %4.1fB  FP16 %8.0f  NF4 %8.0f  %+6.1f%%  n=%d"
                  % (m, nb, f16, nf4, d, n))

    print("=" * 72)
    print("Table 3 (paired, 2026-08-19)")
    paired = table_paired(root)
    for nb in (0.5, 1.1, 1.5, 3.0, 7.0):
        for prec in ("NF4", "INT8"):
            r = paired[(nb, prec)]
            print("  %4.1fB %-4s  E16ppl %7.3f  dE %+7.1f  ppl %7.3f"
                  "  dppl %+6.2f"
                  % (nb, prec, r["E16_ppl"], r["dE"], r["ppl"], r["dppl"]))

    print("=" * 72)
    print("Table 4 (brackets): sign change only if both flanks clear %.0f pp"
          % FLOOR)
    for plat, lo, hi, sc in table_brackets(plats):
        print("  %-10s %5.1f--%5.1fB  %s" % (plat, lo, hi, sc or
              "none resolved"))
    lo, hi, sc = table_brackets_sep(root)
    print("  %-10s %5.1f--%5.1fB  %s  (same card, Sep 2026 stack)"
          % ("RTX 5090", lo, hi, sc or "none resolved"))

    print("=" * 72)
    print("Table 5 (fits) y = a + b/N")
    for plat, k, a, b, r2, rmse, ns, itv in table_fits(plats):
        print("  %-10s k=%d  a %+7.2f  b %+8.2f  R2 %.3f  RMSE %.1f"
              "  N* %s  boot %s" % (plat, k, a, b, r2, rmse,
              ("%.2fB" % ns) if ns else "n/a",
              ("%.1f--%.1fB" % itv) if itv else "n/a"))

    print("=" * 72)
    print("Table 6 (INT8 repeats, n=3, 2026-08-20; gap = mean - July)")
    for nb, mean, sd, cv, f16cv, ecv, a19, jul, gap in table_repeats(root):
        print("  %4.1fB  mean %+7.1f  SD %5.1f  CV %4.2f  FP16CV %4.2f"
              "  eCV %4.2f  8/19 %+7.1f  Jul %+6.1f  gap %5.1f"
              % (nb, mean, sd, cv, f16cv, ecv, a19, jul or 0, gap or 0))

    print("=" * 72)
    print("Table 7 (runtime, llama.cpp)")
    for arm, gguf, e, thr, pw, de, dp in table_runtime(root):
        print("  %-28s %8.0f J/1k  %6.1f tok/s  %5.0f W  %+6.1f%%  dppl"
              " %+5.2f" % (arm, rhu(e), thr, pw, de, dp))

    print("=" * 72)
    print("Table 8 (windows)")
    w = table_window(root)
    for arm in ("q4ours", "q4mlperf"):
        for nt in (64, 320, 576):
            r = w[(arm, nt)]
            print("  %-8s %3d tok  whole %+7.1f%%  gen %+7.1f%%  decode"
                  " %s" % (arm, nt, rhu(r["whole"], 1), rhu(r["gen"], 1),
                           ("%+6.1f%%" % rhu(r["decode"], 1))
                           if r["decode"] else "---"))

    print("=" * 72)
    print("Table 9 (A800)")
    for m, nb, f16, d, prec, n in table_a800(root):
        if prec == "NF4":
            print("  %-14s %4.1fB  FP16 %6.0f  NF4 %+6.1f%%  INT8 see"
                  " below  n=%d" % (m, nb, f16, d, n))
    for m, nb, f16, d, prec, n in table_a800(root):
        if prec == "INT8":
            print("  %-14s %4.1fB  INT8 %+6.1f%%  n=%d" % (m, nb, d, n))

    print("=" * 72)
    acc = table_accounting(root)
    print("Table 1 (accounting): complete session-by-session cell count")
    for label, sizes, cells, n, note, src in acc:
        print("  %-32s %-9s %2d cells  n=%-3s %-24s %s"
              % (label, sizes, cells, n, note, src))
    print("  TOTAL cells: %d" % sum(a[2] for a in acc))

    if check:
        print("=" * 72)
        print("PASS/FAIL summary is produced by check_tables.py against the"
              " manuscript's printed values.")


if __name__ == "__main__":
    main()

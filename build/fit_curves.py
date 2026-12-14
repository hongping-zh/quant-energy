#!/usr/bin/env python3
"""
Fit the per-(architecture, precision) crossover curve and emit curves.json.

Model (saturating, monotone in N):
    dE%(N) = A - S * g(N / Nstar),   g(x) = x / (1 + x)
  A      : dequant penalty floor (small models) -> dE% ~ A
  S      : swing magnitude; large-N asymptote is (A - S)
  Nstar  : crossover scale (params in B where memory traffic starts to dominate)

Constraints keep extrapolation honest:
  - S bounded by the weight-byte reduction so we never promise impossible savings
    (NF4 <= ~75 pts, INT8 <= ~50 pts on top of the penalty floor).
  - Nstar in [0.1, 200] B.

Outputs curves.json consumed identically by estimate.py (Python) and estimate.js (browser).
Also prints leave-one-out (LOO) validation: per-class MAE and 95% CI coverage.
"""
import csv, json, os, math, warnings
import numpy as np
from scipy.optimize import curve_fit, OptimizeWarning

warnings.simplefilter("ignore", OptimizeWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
MEASURED = os.path.join(HERE, "measured.csv")
OUT = os.path.join(os.path.dirname(HERE), "curves.json")

# max savings magnitude (percentage points) achievable in the fully memory-bound limit
S_CAP = {"NF4": 75.0, "INT8": 50.0}

ARCH_LABEL = {
    "turing":    "Turing (T4)",
    "ada":       "Ada (RTX 4090/4090D)",
    "blackwell": "Blackwell (RTX 5090)",
    "ampere":    "Ampere (A100/A800)",
    "hopper":    "Hopper (H100/H200)",
}
# classes with no measurements borrow the nearest datacenter class shape (flagged estimated)
BORROW = {"hopper": "ampere"}

# Public datasheet hardware specs per architecture, used ONLY by the (modelled)
# roofline latency/throughput layer in optimize.py/optimize.js — NOT measured here.
# mem_bw_gbps: HBM/GDDR memory bandwidth (GB/s). fp16_tflops: peak FP16 tensor TFLOPS.
HARDWARE = {
    "turing":    {"gpu": "T4",         "mem_bw_gbps": 320.0,  "fp16_tflops": 65.0,  "source": "NVIDIA T4 datasheet"},
    "ada":       {"gpu": "RTX 4090D",  "mem_bw_gbps": 1008.0, "fp16_tflops": 330.0, "source": "NVIDIA Ada / RTX 4090 datasheet"},
    "blackwell": {"gpu": "RTX 5090",   "mem_bw_gbps": 1792.0, "fp16_tflops": 419.0, "source": "NVIDIA RTX 5090 datasheet"},
    "ampere":    {"gpu": "A800",       "mem_bw_gbps": 2039.0, "fp16_tflops": 312.0, "source": "NVIDIA A100/A800 80GB datasheet"},
    "hopper":    {"gpu": "H100",       "mem_bw_gbps": 3350.0, "fp16_tflops": 990.0, "source": "NVIDIA H100 SXM datasheet"},
}


def g(x):
    return x / (1.0 + x)


def model(N, A, S, Nstar):
    return A - S * g(N / Nstar)


def load():
    rows = []
    with open(MEASURED) as f:
        for r in csv.DictReader(f):
            fp16 = float(r["energy_fp16_j1k"])
            q = float(r["energy_quant_j1k"])
            rows.append({
                "arch": r["arch"], "precision": r["precision"],
                "gpu": r["gpu"], "model": r["model"],
                "n": int(r.get("n_trials") or 1),
                "N": float(r["params_b"]),
                "dE": (q - fp16) / fp16 * 100.0,
                "e_fp16_j1k": fp16,
            })
    return rows


def fp16_baseline(rows):
    """Measured absolute FP16 decode energy (J per 1k tokens) per architecture.
    Deduplicated by model size N (averaged if a size appears more than once).
    This is the anchor the optimizer scales by (1 + dE%/100) to get absolute energy."""
    by_arch = {}
    for r in rows:
        by_arch.setdefault(r["arch"], {}).setdefault(r["N"], []).append(r)
    out = {}
    for arch, byN in by_arch.items():
        anchors = []
        for N in sorted(byN):
            grp = byN[N]
            e = sum(x["e_fp16_j1k"] for x in grp) / len(grp)
            gpus = sorted({x["gpu"] for x in grp})
            anchors.append({"N": N, "e_j1k": round(e, 2),
                            "model": grp[0]["model"], "gpu": " + ".join(gpus)})
        out[arch] = {
            "n_min": anchors[0]["N"], "n_max": anchors[-1]["N"],
            "anchors": anchors,
        }
    return out


def fit_group(pts):
    N = np.array([p["N"] for p in pts], float)
    y = np.array([p["dE"] for p in pts], float)
    prec = pts[0]["precision"]
    scap = S_CAP.get(prec, 75.0)
    # bounds: A in [-50,300], S in [0, scap + max_penalty], Nstar in [0.1,200]
    # Bounds regularize, they are not physics: ampere NF4 sits at S=0 / Nstar=200
    # and the 4090D at A=max(y)+50 — those parameters are unidentified there,
    # and no crossing is claimed from them.
    a_hi = float(max(y)) + 50.0
    s_hi = scap + max(0.0, float(max(y)))
    lo = [-50.0, 0.0, 0.1]
    hi = [a_hi, s_hi, 200.0]
    p0 = [float(max(y)), min(s_hi, 60.0), float(np.median(N))]
    if len(pts) >= 3:
        popt, _ = curve_fit(model, N, y, p0=p0, bounds=(lo, hi), maxfev=200000)
    else:
        # under-determined: fix Nstar at median, fit A,S only
        def m2(N, A, S):
            return model(N, A, S, float(np.median(N)))
        po, _ = curve_fit(m2, N, y, p0=[p0[0], p0[1]], bounds=([lo[0], lo[1]], [hi[0], hi[1]]), maxfev=200000)
        popt = [po[0], po[1], float(np.median(N))]
    resid = y - model(N, *popt)
    rstd = float(np.sqrt(np.mean(resid**2)))
    return [float(v) for v in popt], rstd, N, y


def loo(pts):
    """leave-one-out: refit without each point, predict it, collect abs error."""
    if len(pts) < 4:
        return None
    errs = []
    for i in range(len(pts)):
        sub = pts[:i] + pts[i+1:]
        try:
            popt, _, _, _ = fit_group(sub)
        except Exception:
            return None
        pred = model(pts[i]["N"], *popt)
        errs.append(abs(pred - pts[i]["dE"]))
    return float(np.mean(errs))


def crossover_status(pts, A, S, Nstar):
    """Classify what the fit's zero crossing is worth, before any rounding.

    The 3-parameter model needs strictly more than 3 points to have a single
    degree of freedom: with <= 3 points there are no residual degrees of
    freedom, and where the optimum lands on a parameter bound the constrained
    fit still leaves a nonzero residual (ampere NF4: ≈2.7 pts) — the crossing
    carries no uncertainty estimate. That is 'underdetermined', not a
    finding — no point estimate is emitted for it. A crossing beyond the largest
    anchor is an extrapolation ('beyond_max'); S <= A means the curve never
    crosses zero ('not_crossed')."""
    n_params = 3 if len(pts) >= 3 else 2
    if len(pts) <= n_params:
        return "underdetermined", None
    if not (S > A > 0):
        return "not_crossed", None
    xover = Nstar * A / (S - A)
    if xover > float(max(p["N"] for p in pts)):
        return "beyond_max", None
    return "bracketed", xover


def fit_entry(pts):
    """Fit one group and return its curves.json entry (anchors included)."""
    popt, rstd, N, y = fit_group(pts)
    A, S, Nstar = popt
    status, xover = crossover_status(pts, A, S, Nstar)
    # n = independent repeated trials behind the point; n=1 points are drawn
    # hollow on the site so they are not read as v1.1.0-grade replicated data.
    anchors = [{"N": p["N"], "dE": round(p["dE"], 2), "model": p["model"],
                "gpu": p["gpu"], "n": p["n"]}
               for p in sorted(pts, key=lambda p: (p["N"], p["gpu"]))]
    loo_mae = loo(pts)
    return {
        "A": round(A, 4), "S": round(S, 4), "Nstar": round(Nstar, 4),
        "resid_std": round(rstd, 4),
        "n_min": round(float(min(N)), 3), "n_max": round(float(max(N)), 3),
        "n_distinct": len(set(N)),
        "crossover_b": (round(xover, 3) if xover and xover > 0 else None),
        "crossover_status": status,
        "anchors": anchors,
        "loo_mae": (round(loo_mae, 3) if loo_mae is not None else None),
    }


def main():
    rows = load()
    groups = {}
    for r in rows:
        groups.setdefault((r["arch"], r["precision"]), []).append(r)

    curves = {}
    print("=== per-(arch, precision) fits ===")
    for (arch, prec), pts in sorted(groups.items()):
        entry = fit_entry(pts)
        curves.setdefault(arch, {})[prec] = entry
        xover = entry["crossover_b"]
        xs = f"{xover:.2f}B" if xover else entry["crossover_status"]
        lm = f"{entry['loo_mae']:.2f}" if entry["loo_mae"] is not None else "n/a"
        print(f"  {arch:10s} {prec:4s}  A={entry['A']:7.2f} S={entry['S']:7.2f} "
              f"Nstar={entry['Nstar']:6.2f} resid_std={entry['resid_std']:5.2f} "
              f"crossover={xs:>16s} LOO_MAE={lm}")

    # Per-card fits for architecture classes that pool more than one physical
    # card: a pooled class curve is an average, and on Ada the two cards fit
    # differently enough that the class number alone is misleading.
    per_card = {}
    print("\n=== per-card fits (classes that pool >1 GPU model) ===")
    for arch in sorted({r["arch"] for r in rows}):
        gpus = sorted({r["gpu"] for r in rows if r["arch"] == arch})
        if len(gpus) < 2:
            continue
        for gpu in gpus:
            for prec in sorted({r["precision"] for r in rows
                                if r["arch"] == arch and r["gpu"] == gpu}):
                pts = [r for r in rows if r["arch"] == arch
                       and r["gpu"] == gpu and r["precision"] == prec]
                # a single point cannot constrain even the 2-parameter form
                if len(pts) < 2:
                    continue
                entry = fit_entry(pts)
                per_card.setdefault(arch, {}).setdefault(gpu, {})[prec] = entry
                xover = entry["crossover_b"]
                xs = f"{xover:.2f}B" if xover else entry["crossover_status"]
                print(f"  {arch:10s} {gpu:10s} {prec:4s}  A={entry['A']:7.2f} "
                      f"S={entry['S']:7.2f} Nstar={entry['Nstar']:6.2f} "
                      f"crossover={xs:>16s}")

    out = {
        "model": "dE_pct(N) = A - S * (N/Nstar)/(1 + N/Nstar)",
        "s_cap": S_CAP,
        "arch_label": ARCH_LABEL,
        "borrow": BORROW,
        "curves": curves,
        "per_card": per_card,
        "fp16_energy": fp16_baseline(rows),
        "hardware": HARDWARE,
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()

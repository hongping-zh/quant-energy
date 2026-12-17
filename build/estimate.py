#!/usr/bin/env python3
"""
Reference estimator (Python). ../estimate.js in the demo mirrors this logic 1:1.

estimate(N, arch, precision, data=None, batch=1, ctx=2048, card=None) -> dict with:
  delta_pct, ci=[lo,hi], basis (measured|interpolated|estimated),
  confidence (high|medium|low), anchors, recommendation, verdict, notes,
  modelled (bool), weight_gb, weight_gb_fp16,
  window_class ("legacy-generation-window": the fitted curves are calibrated to
  legacy generation-window anchors, never comparable to decode-only reports)

batch/ctx default to the measurement baseline (=> identical to the pure curve).
The published curves are fitted to legacy generation-window anchors (per-iteration
prompt prefill included; nominal ~20-token prompts in v1.1.0). Current main, the
schema-1.4-r13 container/quickstart assets and the pinned Colab notebook measure
decode-only (2048-token prompt prefilled once per arm outside the sampler), a
separate comparability class until reference curves are refreshed.
card selects one card's per-card fit (data["per_card"]) instead of the pooled
class curve; the default (None) answers from the pooled curve.
When they deviate they apply a transparent, conservative MODEL (not measurements):
savings shrink toward zero, never turning into a penalty. Output is flagged
modelled with lower confidence and a wider band.
"""
import json, os, math

HERE = os.path.dirname(os.path.abspath(__file__))
CURVES = os.path.join(os.path.dirname(HERE), "curves.json")
Z = 1.96  # ~95%
BITS = {"FP16": 16, "INT8": 8, "NF4": 4}  # bits per weight (weight-only quant)
CTX_BASE = 2048   # nominal measurement context baseline (legacy anchors)
BATCH_HALF = 8    # batch where memory-bound savings ~halve


def _load():
    with open(CURVES) as f:
        return json.load(f)


def _g(x):
    return x / (1.0 + x)


def _model(N, c):
    if c.get("Nstar") is None:  # degenerate curve (S pinned at 0): constant in N
        return c["A"]
    return c["A"] - c["S"] * _g(N / c["Nstar"])


def weight_gb(N, precision):
    """Approx weight-only memory footprint in GB (standard calc, not measured)."""
    bits = BITS.get(precision, 16)
    return round(N * bits / 8.0, 2)


def base_sigma(c):
    """Predictive sigma floor for a fitted curve: max(in-sample residual, LOO error)."""
    return max(c["resid_std"], c.get("loo_mae") or 0.0, 2.0)


def savings_factor(batch=1, ctx=CTX_BASE):
    """Factor in (0,1] shrinking savings toward zero as batch/context grow.
    1.0 at batch=1 and ctx<=baseline (reproduces the measured curve)."""
    b = batch if (batch and batch > 1) else 1
    f_batch = 1.0 / (1.0 + (b - 1) / BATCH_HALF)
    c = ctx if (ctx and ctx > CTX_BASE) else CTX_BASE
    f_ctx = 1.0 / (1.0 + max(0.0, math.log2(c / CTX_BASE)) * 0.12)
    return f_batch * f_ctx


def estimate(N, arch, precision, data=None, batch=1, ctx=CTX_BASE, card=None):
    data = data or _load()
    curves = data["curves"]
    s_cap = data["s_cap"].get(precision, 75.0)
    borrow = data.get("borrow", {})

    borrowed_from = None
    src_arch = arch
    if arch not in curves or precision not in curves.get(arch, {}):
        if arch in borrow and precision in curves.get(borrow[arch], {}):
            src_arch = borrow[arch]
            borrowed_from = src_arch
        elif arch in curves and precision not in curves[arch]:
            return {"error": f"{precision} not measured for {arch}",
                    "supported_precisions": list(curves[arch].keys())}
        else:
            return {"error": f"no curve for arch '{arch}'",
                    "supported_archs": list(curves.keys())}

    c = curves[src_arch][precision]
    # optional per-card fit: the pooled curve is a class average, card selects
    # the fit that applies to one physical card (data["per_card"]).
    card_used = None
    if card and borrowed_from is None:
        pcv = ((data.get("per_card") or {}).get(src_arch) or {}).get(card, {}).get(precision)
        if pcv:
            c = pcv
            card_used = card
    delta = _model(N, c)
    delta = max(delta, -s_cap)  # never promise more savings than the weight-byte bound

    # basis
    exact = []
    if borrowed_from is None:
        exact = [a for a in c["anchors"] if abs(a["N"] - N) < 1e-6]
    spread = 0.0
    # a size measured only once (n=1) is an observation, not a distribution: it stays
    # "measured", but it never earns "high" confidence and says so in the notes
    single_trial = bool(exact) and all(int(a.get("n", 2)) < 2 for a in exact)
    if exact:
        basis = "measured"
        # a class can pool several cards; a size measured on more than one of them gets
        # their mean, and the disagreement is carried into the band instead of hidden
        delta = sum(a["dE"] for a in exact) / len(exact)
        spread = max(a["dE"] for a in exact) - min(a["dE"] for a in exact)
    elif borrowed_from is not None:
        basis = "estimated"
    elif c["n_min"] <= N <= c["n_max"]:
        basis = "interpolated"
    else:
        basis = "estimated"

    # uncertainty: residual floor + extrapolation distance (log) + borrowed penalty.
    # The in-sample residual is optimistic on a fit with a handful of anchors, so the
    # leave-one-out error (how far the curve moves when one anchor is withheld) sets
    # the floor: that is the scale at which a *new* measurement disagrees with us.
    base = base_sigma(c)
    if N < c["n_min"]:
        dd = math.log(c["n_min"] / N)
    elif N > c["n_max"]:
        dd = math.log(N / c["n_max"])
    else:
        dd = 0.0
    # optional batch/context adjustment (modelled, not measured): shrink savings only
    factor = savings_factor(batch, ctx)
    modelled = factor < 0.999
    delta_base = delta
    if modelled and delta < 0:
        delta = delta * factor

    extrap = (base + 4.0) * dd * 1.2
    borrowed_term = 10.0 if borrowed_from is not None else 0.0
    modelled_term = abs(delta_base) * (1.0 - factor) * 0.5 if modelled else 0.0
    sigma = math.sqrt(base**2 + extrap**2 + borrowed_term**2 + modelled_term**2)
    if basis == "measured" and not modelled:
        sigma = max(base * 0.5, spread / 2.0)

    lo = max(delta - Z * sigma, -s_cap)
    hi = delta + Z * sigma
    width = hi - lo

    # confidence
    if basis == "measured" and not modelled:
        # cards inside a class that disagree by more than 10 pts are not a "high" answer
        confidence = "medium" if (spread > 10.0 or single_trial) else "high"
    elif borrowed_from is not None:
        confidence = "low"
    elif basis == "interpolated":
        confidence = "high" if width < 12 else ("medium" if width < 22 else "low")
    else:  # estimated/extrapolated
        confidence = "medium" if (dd < 0.5 and width < 25) else "low"
    if modelled and confidence == "high":
        confidence = "medium"
    if modelled and factor < 0.5 and confidence == "medium":
        confidence = "low"
    # a degenerate fit has no trend across its anchors (e.g. Ampere NF4):
    # it cannot support a high-confidence point estimate
    if c.get("degenerate"):
        confidence = "low"

    # recommendation from the band's relation to zero. The recommendation is a
    # property of this card (class) and the stack its anchors were measured on —
    # never a verdict for an arbitrary card, so the wording carries the scope.
    scope = f"on {card_used}" if card_used else "on this card class"
    if hi < 0:
        recommendation = "quantize"
        verdict = f"{precision} ≈ {delta:.0f}% energy — saves {scope}; worth quantizing."
    elif lo > 0:
        recommendation = "do_not_quantize"
        verdict = f"{precision} ≈ +{delta:.0f}% energy — costs more at this size {scope}; keep FP16."
    else:
        recommendation = "depends"
        verdict = (f"{precision} ≈ {delta:+.0f}% energy, but the range crosses zero — "
                   f"near the crossover; verify on your stack.")

    # Stack provenance gates the direction. A fit whose anchors never recorded
    # their bnb/torch/CUDA versions cannot support a quantize / stay-FP16 call:
    # the same cell moved sign on a newer stack, so the answer is a range over
    # recorded stacks, not a direction.
    stack = c.get("stack") or "unknown"
    stack_detail = c.get("stack_detail") or ""
    stack_unknown = stack == "unknown"
    stack_range = None
    if stack_unknown:
        vals = [a["dE"] for a in c["anchors"] if abs(a["N"] - N) < 1e-6]
        for e in ((data.get("cross_stack") or {}).get(src_arch, {}).get(precision) or []):
            if abs(e["N"] - N) < 1e-6:
                vals.append(e["dE"])
        if vals:
            stack_range = [round(min(vals), 1), round(max(vals), 1)]
        span = ""
        if stack_range and stack_range[0] != stack_range[1]:
            span = (f" recorded values across stacks span {stack_range[0]:+.1f}% to "
                    f"{stack_range[1]:+.1f}% at this size;")
        recommendation = "depends"
        verdict = (f"{precision} ≈ {delta:+.0f}% energy, but the anchors' software stack was "
                   f"not recorded —{span} the sign is not attributable to one stack, so no "
                   f"quantize/stay-FP16 call is made.")

    # A fitted point outside the measured range is an extrapolation, not a
    # directional measurement. The stack-unknown gate above keeps priority.
    extrapolated = basis == "estimated" and borrowed_from is None
    if extrapolated and not stack_unknown:
        recommendation = "depends"
        verdict = (f"{precision} ≈ {delta:+.0f}% energy, extrapolated beyond the "
                   f"measured {c['n_min']:g}–{c['n_max']:g}B range — no directional "
                   f"recommendation; measure on your stack.")

    notes = []
    if single_trial:
        n_str = ", ".join(sorted({a["gpu"] for a in exact}))
        notes.append(f"Measured once (n=1) on {n_str}: a single trial with no measured "
                     f"spread, so this is one observation rather than a replicated result.")
    if len(exact) > 1:
        per_card = ", ".join(f"{a['gpu']} {a['dE']:+.0f}%" for a in exact)
        notes.append(f"{len(exact)} cards in this architecture class measured this size and "
                     f"disagree by {spread:.0f} pts ({per_card}); the value shown is their mean "
                     f"and the band covers the spread.")
    if borrowed_from is not None:
        src_label = (data.get("arch_label") or {}).get(borrowed_from, borrowed_from)
        notes.append(f"No measurements for this architecture; curve shape borrowed from "
                     f"{src_label} — treat as a rough estimate.")
    if basis == "estimated" and borrowed_from is None:
        rng = f"{c['n_min']:g}–{c['n_max']:g}B"
        notes.append(f"Extrapolated beyond the measured range ({rng}); uncertainty is wider.")
    if modelled:
        notes.append(f"Batch/context effect is modelled (batch={batch}, context={ctx}) — "
                     f"not yet measured; treated as savings shrinking toward zero.")
    if stack_unknown:
        notes.append("Software-stack provenance not recorded for this curve: its anchors come "
                     "from the v1.1.0 seed session with bnb/torch/cuda blank in "
                     "build/measured.csv. Re-measuring the same cell on bnb 0.50.2 moved the "
                     "sign (RTX 5090 3B NF4: recorded anchor +11.7%; new stack −8.0% … −7.4%), "
                     "so no directional verdict is issued.")
    if c.get("degenerate"):
        span_pts = max(a["dE"] for a in c["anchors"]) - min(a["dE"] for a in c["anchors"])
        notes.append(f"Degenerate fit (Nstar=null, S=0): the anchors span only {span_pts:.1f} pts "
                     f"— less than the 8.2-pt single-trial disagreement documented between "
                     f"repeated runs of one configuration (method page). The ≈{c['A']:+.0f}% "
                     f"constant is a no-trend observation, not a measurable saving, and no shape "
                     f"or crossover is claimed from it.")
    if c.get("crossover_b") is None and basis != "measured":
        status = c.get("crossover_status")
        if status == "underdetermined":
            resid = c.get("resid_std")
            resid_txt = f"still leaves a ≈{resid:.1f}-pt residual" if isinstance(resid, (int, float)) else "still leaves a nonzero residual"
            notes.append(f"Crossover unresolved: {c.get('n_distinct', 'only a few')} distinct model "
                         f"sizes for 3 fitted parameters leave no residual degrees of freedom — the "
                         f"constrained fit {resid_txt} and its zero crossing is not statistically "
                         f"established, so no point estimate is given.")
        elif status == "not_crossed":
            notes.append("This curve does not cross zero at any measured or extrapolated size: "
                         "quantization costs energy at every model size on this architecture and precision.")
        else:
            notes.append("Crossover not pinned down within the measured range for this architecture.")
    pc = (data.get("per_card") or {}).get(src_arch)
    if pc and card_used is None and basis != "measured":
        parts = []
        for gpu in sorted(pc):
            pe = pc[gpu].get(precision)
            if not pe:
                continue
            if pe.get("crossover_b") is not None:
                parts.append(f"{gpu} ≈{pe['crossover_b']:g}B")
            elif pe.get("crossover_status") == "underdetermined":
                parts.append(f"{gpu} unresolved")
            elif pe.get("crossover_status") == "beyond_max":
                parts.append(f"{gpu} crossing beyond {pe['n_max']:g}B")
            else:
                parts.append(f"{gpu} no crossing ≤{pe['n_max']:g}B")
        if len(parts) > 1:
            notes.append("Per-card fits split this class: " + ", ".join(parts) +
                         " — the curve shown is the pooled class average, not a prediction "
                         "for a specific card.")
    if card_used:
        notes.append(f"Per-card fit selected: {card_used} ({c['n_distinct']} distinct sizes, "
                     f"{c['n_min']:g}–{c['n_max']:g}B). The pooled class figure is a class "
                     f"average, not a card prediction.")

    out = {
        "delta_pct": round(delta, 1),
        "ci": [round(lo, 1), round(hi, 1)],
        "basis": basis,
        "confidence": confidence,
        # The fitted curves are calibrated to legacy generation-window anchors
        # (per-iteration prompt prefill inside the window), not decode-only
        # measurements. Say so on every answer in a machine-readable field.
        "window_class": "legacy-generation-window",
        "recommendation": recommendation,
        "verdict": verdict,
        "crossover_b": c.get("crossover_b"),
        "anchors": c["anchors"],
        "arch_used": src_arch,
        "modelled": modelled,
        "weight_gb": weight_gb(N, precision),
        "weight_gb_fp16": weight_gb(N, "FP16"),
        "notes": notes,
        "stack": stack,
        "stack_detail": stack_detail,
        "stack_range": stack_range,
        "directional": not stack_unknown and not extrapolated,
        "extrapolated": extrapolated,
    }
    if card_used:
        out["card_used"] = card_used
    return out


if __name__ == "__main__":
    import sys
    data = _load()
    tests = [
        (13, "ampere", "NF4"), (5, "blackwell", "NF4"), (0.7, "blackwell", "NF4"),
        (70, "ada", "NF4"), (3, "ada", "NF4"), (13, "hopper", "NF4"),
        (7, "ampere", "INT8"), (2, "turing", "NF4"), (7, "blackwell", "NF4"),
    ]
    for N, a, p in tests:
        r = estimate(N, a, p, data)
        print(f"\n{N}B {a} {p}:")
        print(f"  delta={r['delta_pct']}%  ci={r['ci']}  basis={r['basis']}  "
              f"conf={r['confidence']}  rec={r['recommendation']}")
        for n in r["notes"]:
            print(f"   - {n}")

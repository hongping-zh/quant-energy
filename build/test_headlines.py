#!/usr/bin/env python3
"""Headline-consistency test: what the site claims in prose must be what the
estimator actually answers.

Born from quant-energy PR #5 (July 2026): the site said "7B NF4 saves ~29% on
Ada" while every estimator path answered +20% "do not quantize" — the curves
had been refit but the anchors never reached the paths that answer users. Two
guards, both run here:

  1. estimate.py (the reference) answers the headline claims with the right
     basis, sign and recommendation;
  2. estimate.js (the browser tab / Worker / MCP path) gives the same numbers —
     node runs it and Python asserts the answers agree.

Exit code 0 == consistent.
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import estimate as est  # noqa: E402

JS = r"""
const est = require(process.argv[1]);
const q = JSON.parse(process.argv[2]);
const opts = q.card ? { card: q.card } : undefined;
const r = est.estimate(q.N, q.arch, q.precision, opts);
console.log(JSON.stringify({delta_pct: r.delta_pct, basis: r.basis,
                            recommendation: r.recommendation, card_used: r.card_used,
                            stack: r.stack, directional: r.directional,
                            stack_range: r.stack_range}));
"""


def js_estimate(N, arch, precision, card=None):
    q = {"N": N, "arch": arch, "precision": precision}
    if card:
        q["card"] = card
    out = subprocess.check_output(
        ["node", "-e", JS, os.path.join(ROOT, "estimate.js"), json.dumps(q)],
        text=True)
    return json.loads(out)


# (N, arch, precision, basis, sign (-1 saving / +1 penalty / 0 either),
#  recommendation, why this is a site claim)
CLAIMS = [
    (7.0, "ada", "NF4", "measured", -1, "quantize",
     "headline: NF4 saves ~29% energy at 7B on Ada (July 2026 RTX 4090 run)"),
    (7.0, "ada", "INT8", "measured", +1, "do_not_quantize",
     "claim: LLM.int8() costs energy at 7B on Ada (+50%)"),
    (3.0, "ada", "NF4", "measured", 0, "depends",
     "crossover cell: 3B on Ada is break-even for NF4 "
     "(July anchor stands; 2026-09-25 re-test mean +1.6%, not pooled by design)"),
]

# Per-card fits (curves.json per_card): a selected card must answer from its own
# fit, not from the pooled class average.
# (N, arch, precision, card, basis, sign (-1/+1), recommendation, why)
CARD_CLAIMS = [
    (7.0, "ada", "NF4", "RTX 4090", "measured", -1, "quantize",
     "per-card: the RTX 4090 crosses at ≈2.7B, so 7B NF4 saves on this card"),
    (3.0, "ada", "NF4", "RTX 4090D", "measured", +1, "do_not_quantize",
     "per-card: the RTX 4090D never crosses ≤3B, so 3B NF4 costs on this card"),
]

DRIFT_TOL = 0.05  # percentage points between estimate.py and estimate.js

# Cells whose anchors carry no recorded software stack. The estimator must not
# issue a directional verb for these; where the same size was re-measured on a
# newer stack, it must report the cross-stack span instead.
# (N, arch, precision, stack, directional, stack_range, why)
STACK_CLAIMS = [
    (3.0, "blackwell", "NF4", "unknown", False, [-8.0, 11.7],
     "homepage default cell: seed-v1.1.0 anchor (+11.7%) vs bnb 0.50.2 "
     "re-tests (−8.0%/−7.4%) at RTX 5090 3B NF4 — sign not attributable"),
    (13.0, "ampere", "NF4", "unknown", False, None,
     "Ampere NF4 anchors come from the seed session with blank stack columns"),
]


def _parity(why, py, js, errs):
    if abs(py["delta_pct"] - js["delta_pct"]) > DRIFT_TOL:
        errs.append("Python/JS drift: %s vs %s (%s)"
                    % (py["delta_pct"], js["delta_pct"], why))
    for field in ("stack", "directional", "stack_range"):
        if py.get(field) != js.get(field):
            errs.append("Python/JS drift in %s: %r vs %r (%s)"
                        % (field, py.get(field), js.get(field), why))


def check_stack(claim):
    N, arch, prec, stack_want, directional_want, range_want, why = claim
    py = est.estimate(N, arch, prec)
    js = js_estimate(N, arch, prec)
    errs = []
    for name, r in (("estimate.py", py), ("estimate.js", js)):
        if r.get("stack") != stack_want:
            errs.append("%s stack=%r, want %r (%s)"
                        % (name, r.get("stack"), stack_want, why))
        if r.get("directional") is not directional_want:
            errs.append("%s directional=%r, want %r (%s)"
                        % (name, r.get("directional"), directional_want, why))
        if r.get("stack_range") != range_want:
            errs.append("%s stack_range=%r, want %r (%s)"
                        % (name, r.get("stack_range"), range_want, why))
        if not directional_want and r.get("recommendation") != "depends":
            errs.append("%s recommendation=%r but a stack-unknown cell must be "
                        "'depends' (%s)" % (name, r.get("recommendation"), why))
    _parity(why, py, js, errs)
    return errs


def check_data_invariants():
    """curves.json shape: a dead parameter must be unrepresentable downstream."""
    with open(os.path.join(ROOT, "curves.json"), encoding="utf-8") as f:
        data = json.load(f)
    errs = []
    for arch, byprec in data["curves"].items():
        for prec, c in byprec.items():
            if c["S"] == 0.0 and c.get("Nstar") is not None:
                errs.append("%s/%s has S=0 but Nstar=%r — inert parameter "
                            "published" % (arch, prec, c.get("Nstar")))
            if c.get("Nstar") is None and not c.get("degenerate"):
                errs.append("%s/%s has Nstar=null but degenerate is not true"
                            % (arch, prec))
            if not c.get("stack"):
                errs.append("%s/%s has no stack tag" % (arch, prec))
    amp = data["curves"]["ampere"]["NF4"]
    if amp.get("Nstar") is not None or not amp.get("degenerate"):
        errs.append("ampere/NF4 must be degenerate (Nstar=null, degenerate=true)")
    if data["curves"]["ada"]["NF4"].get("stack") != "0.45.5":
        errs.append("ada/NF4 stack tag lost (want '0.45.5')")
    return errs


def check(claim):
    N, arch, prec, basis_want, sign_want, rec_want, why = claim
    py = est.estimate(N, arch, prec)
    js = js_estimate(N, arch, prec)
    errs = []
    for name, r in (("estimate.py", py), ("estimate.js", js)):
        if r.get("basis") != basis_want:
            errs.append("%s basis=%r, want %r (%s)" % (name, r.get("basis"), basis_want, why))
        if sign_want == -1 and not r["delta_pct"] < 0:
            errs.append("%s delta_pct=%s but the site claims a SAVING (%s)"
                        % (name, r["delta_pct"], why))
        if sign_want == +1 and not r["delta_pct"] > 0:
            errs.append("%s delta_pct=%s but the site claims a PENALTY (%s)"
                        % (name, r["delta_pct"], why))
        if r.get("recommendation") != rec_want:
            errs.append("%s recommendation=%r, want %r (%s)"
                        % (name, r.get("recommendation"), rec_want, why))
    _parity(why, py, js, errs)
    return errs


def check_card(claim):
    N, arch, prec, card, basis_want, sign_want, rec_want, why = claim
    py = est.estimate(N, arch, prec, card=card)
    js = js_estimate(N, arch, prec, card)
    errs = []
    for name, r in (("estimate.py", py), ("estimate.js", js)):
        if r.get("basis") != basis_want:
            errs.append("%s basis=%r, want %r (%s)" % (name, r.get("basis"), basis_want, why))
        if sign_want == -1 and not r["delta_pct"] < 0:
            errs.append("%s delta_pct=%s but the per-card claim is a SAVING (%s)"
                        % (name, r["delta_pct"], why))
        if sign_want == +1 and not r["delta_pct"] > 0:
            errs.append("%s delta_pct=%s but the per-card claim is a PENALTY (%s)"
                        % (name, r["delta_pct"], why))
        if r.get("recommendation") != rec_want:
            errs.append("%s recommendation=%r, want %r (%s)"
                        % (name, r.get("recommendation"), rec_want, why))
        if r.get("card_used") != card:
            errs.append("%s card_used=%r, want %r (%s)"
                        % (name, r.get("card_used"), card, why))
    _parity(why, py, js, errs)
    return errs


def main():
    bad = check_data_invariants()
    for claim in CLAIMS:
        bad += check(claim)
    for claim in CARD_CLAIMS:
        bad += check_card(claim)
    for claim in STACK_CLAIMS:
        bad += check_stack(claim)
    if bad:
        for e in bad:
            print("FAIL: %s" % e, file=sys.stderr)
        return 1
    print("headline consistency: %d claims + %d per-card + %d stack claims; "
          "curves.json invariants OK on estimate.py and estimate.js"
          % (len(CLAIMS), len(CARD_CLAIMS), len(STACK_CLAIMS)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

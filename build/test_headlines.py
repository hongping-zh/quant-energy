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
import json, os, re, subprocess, sys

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
                            confidence: r.confidence,
                            window_class: r.window_class,
                            recommendation: r.recommendation, verdict: r.verdict,
                            notes: r.notes, card_used: r.card_used,
                            stack: r.stack, directional: r.directional,
                            extrapolated: r.extrapolated,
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

# Extrapolation is not a directional measurement: outside the fitted curve's
# measured range the estimator must refuse a quantize / stay-FP16 call even
# when the anchors' software stack is known (e.g. 0.3B on Ada, below 0.5B).
# (N, arch, precision, recommendation, why)
EXTRAP_CLAIMS = [
    (0.3, "ada", "NF4", "depends",
     "0.3B is below Ada NF4's 0.5-7B measured range"),
    (0.3, "ada", "INT8", "depends",
     "0.3B is below Ada INT8's 0.5-7B measured range"),
]


def _parity(why, py, js, errs):
    if abs(py["delta_pct"] - js["delta_pct"]) > DRIFT_TOL:
        errs.append("Python/JS drift: %s vs %s (%s)"
                    % (py["delta_pct"], js["delta_pct"], why))
    for field in ("confidence", "stack", "directional", "extrapolated",
                  "stack_range", "recommendation", "verdict", "notes",
                  "window_class"):
        if py.get(field) != js.get(field):
            errs.append("Python/JS drift in %s: %r vs %r (%s)"
                        % (field, py.get(field), js.get(field), why))
    if py.get("window_class") != "legacy-generation-window":
        errs.append("estimate() must label its curves window_class="
                    "'legacy-generation-window', got %r (%s)"
                    % (py.get("window_class"), why))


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


def check_extrap(claim):
    N, arch, prec, rec_want, why = claim
    py = est.estimate(N, arch, prec)
    js = js_estimate(N, arch, prec)
    errs = []
    for name, r in (("estimate.py", py), ("estimate.js", js)):
        if r.get("basis") != "estimated":
            errs.append("%s basis=%r, want 'estimated' (%s)"
                        % (name, r.get("basis"), why))
        if r.get("recommendation") != rec_want:
            errs.append("%s recommendation=%r, want %r (%s)"
                        % (name, r.get("recommendation"), rec_want, why))
        if r.get("extrapolated") is not True:
            errs.append("%s extrapolated=%r, want True (%s)"
                        % (name, r.get("extrapolated"), why))
        if r.get("directional") is not False:
            errs.append("%s directional=%r, want False (%s)"
                        % (name, r.get("directional"), why))
        v = r.get("verdict") or ""
        if "extrapolated beyond the measured" not in v or "no directional recommendation" not in v:
            errs.append("%s verdict=%r lacks the extrapolation refusal (%s)"
                        % (name, v, why))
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


def check_degenerate_confidence():
    """A degenerate fit (no trend across its anchors) may never answer high."""
    with open(os.path.join(ROOT, "curves.json"), encoding="utf-8") as f:
        data = json.load(f)
    errs = []
    checked = 0
    seen = []
    for arch, byprec in data["curves"].items():
        for prec, c in byprec.items():
            if not c.get("degenerate"):
                continue
            seen.append("%s/%s" % (arch, prec))
            sizes = [round((c["n_min"] + c["n_max"]) / 2.0, 3)]
            if arch == "ampere" and prec == "NF4":
                sizes.append(13.0)  # the homepage default query
            for N in sizes:
                py = est.estimate(N, arch, prec)
                js = js_estimate(N, arch, prec)
                why = "degenerate fit %s/%s at %sB" % (arch, prec, N)
                checked += 1
                for name, r in (("estimate.py", py), ("estimate.js", js)):
                    if r.get("confidence") != "low":
                        errs.append("%s confidence=%r on a degenerate fit, want 'low' (%s)"
                                    % (name, r.get("confidence"), why))
                _parity(why, py, js, errs)
    if "ampere/NF4" not in seen:
        errs.append("curves.json has no degenerate ampere/NF4 curve to guard")
    return errs, checked


def check_coverage_neutral():
    """Coverage grid: colour + direction only for a single recorded stack."""
    import coverage_grid as cg
    import make_coverage_page as mcp
    import csp_lib
    errs = []
    cells = mcp.load_cells()
    page = mcp.render(cells)
    unsafe = "unsafe-" + "inline"
    if unsafe in page.lower():
        errs.append("coverage page still contains %s" % unsafe)
    try:
        if csp_lib.apply_csp(page) != page:
            errs.append("coverage page CSP meta is not self-consistent")
    except ValueError as exc:
        errs.append("coverage page CSP cannot be emitted: %s" % exc)
    tds = re.findall(
        r'<td class="m (good|bad|unk)" title="([^"]*)"><span>([^<]*)</span><small>([^<]*)</small></td>',
        page)
    expected = []
    for m, a in cg.ROWS:
        for s in cg.SIZES:
            c = cells.get((m, a, round(s, 3)))
            if c:
                expected.append((m, a, s, c))
    if len(tds) != len(expected):
        errs.append("coverage page: parsed %d measured cells, want %d" % (len(tds), len(expected)))
        return errs
    neutral = directional = 0
    for (cls, title, span, small), (m, a, s, c) in zip(tds, expected):
        lo = float(c["vs_fp16_energy_pct_min"])
        hi = float(c["vs_fp16_energy_pct_max"])
        mean = float(c["vs_fp16_energy_pct_mean"])
        stack = c["stack"]
        where = "%s / %s / %sB (stack %s)" % (m, a, s, stack)
        if cg.single_known_stack(stack):
            directional += 1
            if cls not in ("good", "bad"):
                errs.append("%s has a single known stack but class=%r (want good/bad)"
                            % (where, cls))
            elif (cls == "good") != (mean < 0):
                errs.append("%s has direction class=%r but mean=%+.1f%%" % (where, cls, mean))
            if span != "%+.1f%%" % mean:
                errs.append("%s directional cell shows %r, want mean %+.1f%%"
                            % (where, span, mean))
        else:
            neutral += 1
            if cls != "unk":
                errs.append("%s stack unknown/mixed must be neutral (class 'unk'), got %r"
                            % (where, cls))
            if "no direction" not in title:
                errs.append("%s neutral tooltip does not say 'no direction': %r"
                            % (where, title))
            if abs(hi - lo) < 1e-9:
                want = "%+.1f%%" % lo
                if span != want:
                    errs.append("%s single-value neutral cell shows %r, want %r"
                                % (where, span, want))
            else:
                if min(abs(lo), abs(hi)) >= 100:
                    want = "%+.0f\u2026%+.0f%%" % (lo, hi)
                else:
                    want = "%+.1f\u2026%+.1f%%" % (lo, hi)
                if span != want:
                    errs.append("%s interval shows %r, want %r" % (where, span, want))
            want_note = "stack unknown" if stack == "unknown" else "mixed stacks"
            if want_note not in small:
                errs.append("%s neutral small text %r lacks %r" % (where, small, want_note))
    # Anchor cases called out in the brief.
    by_key = {(m, a, s): tds[i][0] for i, (m, a, s, _c) in enumerate(expected)}
    checks = [
        (("bnb NF4", "ampere", 1.1), "good", "single known stack 0.43.3 stays directional"),
        (("bnb NF4", "ada", 7.0), "unk", "mixed 0.43.3+0.45.5 stack must be neutral"),
        (("bnb NF4", "blackwell", 3.0), "unk", "unknown 5090 stack must be neutral"),
        (("bnb INT8", "ampere", 7.0), "unk", "unknown Ampere INT8 stack must be neutral"),
        (("llama.cpp Q4_0", "ada", 8.0), "unk", "unknown llama.cpp stack must be neutral"),
    ]
    for key, want_cls, why in checks:
        got = by_key.get(key)
        if got is None:
            errs.append("coverage page has no cell %r (%s)" % (key, why))
        elif got != want_cls:
            errs.append("coverage cell %r has class=%r, want %r (%s)"
                        % (key, got, want_cls, why))
    if neutral == 0 or directional == 0:
        errs.append("coverage neutral check saw neutral=%d directional=%d"
                    % (neutral, directional))
    low = page.lower()
    if "neutral grey" not in low or "no direction" not in low:
        errs.append("coverage legend/prose does not state the neutral-grey interval-only rule")
    return errs


def check_csp():
    """Every page carries a current per-page hash CSP; no inline allowance anywhere."""
    import csp_lib
    import make_csp
    errs = []
    unsafe = "unsafe-" + "inline"
    pages = make_csp.iter_pages(ROOT)
    if len(pages) < 30:
        errs.append("make_csp.iter_pages found only %d pages" % len(pages))
    for rel in pages:
        path = os.path.join(ROOT, rel)
        with open(path, "rb") as fh:
            text = fh.read().decode("utf-8")
        if "Content-Security-Policy" not in text:
            errs.append("%s has no CSP meta tag" % rel)
            continue
        if unsafe in text.lower():
            errs.append("%s still mentions %s" % (rel, unsafe))
        try:
            want = csp_lib.apply_csp(text)
        except ValueError as exc:
            errs.append("%s: %s" % (rel, exc))
            continue
        if want != text:
            errs.append("%s CSP meta is stale - run build/make_csp.py" % rel)
    google = os.path.join(ROOT, "google338ed2ddb01a5d8f.html")
    if os.path.exists(google):
        with open(google, "rb") as fh:
            gtext = fh.read().decode("utf-8")
        if "Content-Security-Policy" in gtext:
            errs.append("Google verification file must stay untouched")
    worker_path = os.path.join(ROOT, "api", "headers-worker.js")
    with open(worker_path, "rb") as fh:
        worker = fh.read().decode("utf-8")
    if unsafe in worker.lower():
        errs.append("api/headers-worker.js still ships an inline allowance")
    for needle in ("Content-Security-Policy", "frame-ancestors", "http-equiv"):
        if needle not in worker:
            errs.append("api/headers-worker.js no longer handles %s" % needle)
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


def check_h1_h2_copy_consistency():
    """H1/H2 (review 2026-12-16): generated and hand-maintained pages must keep
    the decode-only/legacy comparability disclosure, and the pinned Colab
    notebook must keep its r14 validation gate. Generated pages are also
    guarded inside make_coverage_page.py / make_colab_notebook.py --check;
    this catches the committed copies drifting away from those statements."""
    import make_colab_notebook as mcn
    import make_coverage_page as mcp
    errs = []
    try:
        page = mcp.render(mcp.load_cells())
        for marker in mcp.DISCLOSURE_MARKERS:
            if marker not in page:
                errs.append("generated coverage page lost H1 marker %r" % marker)
    except Exception as exc:
        errs.append("coverage page render/disclosure check failed: %s" % exc)
    required = {
        "coverage/index.html": (
            "legacy container window with per-iteration prompt prefill",
            "schema-1.4-r14 container and quickstart assets measure decode-only",
            "decode-only runs on current-main, the schema-1.4-r14 container and quickstart, "
            "and the pinned Colab notebook are a separate comparability class"),
        "measured/index.html": (
            "legacy container generation window", "decode-only",
            "separate comparability class",
            "schema-1.4-r14 container and quickstart assets measure decode-only"),
        "contribute/index.html": (
            "separate comparability classes", "legacy", "decode-only",
            "not directly comparable",
            "schema-1.4-r14 container and quickstart assets measure decode-only"),
        "method/index.html": (
            "legacy generation window", "decode-only", "comparability",
            "schema-1.4-r14 container and quickstart assets measure decode-only"),
        "spec/ecocompute-protocol-v1.1.md": (
            "legacy generation-window", "decode-only",
            "not directly comparable", "comparability class",
            "schema-1.4-r13 container and quickstart assets measure decode-only"),
        "spec/ecocompute-protocol-v1.2.md": (
            "legacy generation-window", "decode-only",
            "not directly comparable", "comparability class",
            "schema-1.4-r14 container and quickstart assets measure decode-only"),
    }
    for rel, phrases in required.items():
        path = os.path.join(ROOT, rel)
        if not os.path.isfile(path):
            errs.append("missing H1 page %s" % rel)
            continue
        text = open(path, encoding="utf-8").read().lower()
        # tolerate source line wraps and markdown emphasis around a phrase
        text = " ".join(text.replace("*", "").replace("`", "").split())
        for phrase in phrases:
            if phrase.lower() not in text:
                errs.append("%s lost H1 disclosure phrase %r" % (rel, phrase))
    notebook_text = mcn.render()
    for phrase in ("schema-1.4-r14", "load_pinned_validator", "decode-only",
                   "pinned schema-1.4-r14",
                   "r12-and-earlier container/quickstart"):
        if phrase not in notebook_text:
            errs.append("generated Colab notebook lost H2 marker %r" % phrase)
    if "blob/main/notebooks/ecocompute-measure.ipynb" in notebook_text:
        errs.append("generated Colab notebook links to mutable main")
    nb_path = os.path.join(ROOT, "notebooks", "ecocompute-measure.ipynb")
    if not os.path.isfile(nb_path):
        errs.append("missing notebooks/ecocompute-measure.ipynb")
    else:
        committed = open(nb_path, encoding="utf-8").read()
        for phrase in ("schema-1.4-r14", "load_pinned_validator", "decode-only"):
            if phrase not in committed:
                errs.append("committed Colab notebook lost H2 marker %r" % phrase)
    return errs


def check_data_layers():
    """Data stratification (schema 1.1): every indexed file names a layer and a
    comparability class belonging to it; the two layers are disjoint; the
    version correspondence maps every layer to its archived dataset DOIs (the
    decode-only layer v1.0.0 deposit 10.5281/zenodo.25403148 covers the 15
    A800 r14 files; the in-repo-only H200 r14 bundle carries no DOI)."""
    with open(os.path.join(ROOT, "data", "index.json"), encoding="utf-8") as f:
        idx = json.load(f)
    errs = []
    if idx.get("schema") != "quantenergy/data-index/1.1":
        errs.append("data/index.json schema is %r, want 1.1" % idx.get("schema"))
    layers = {l["id"]: l for l in idx.get("layers", []) if "id" in l}
    if set(layers) != {"legacy", "decode-only"}:
        errs.append("data layers are %r, want exactly legacy + decode-only" % sorted(layers))
        return errs
    classes = idx.get("comparability_classes") or {}
    vc = idx.get("version_correspondence") or {}
    entries = idx.get("files") or []
    seen = set()
    for e in entries:
        path, layer = e.get("path"), e.get("layer")
        cls = e.get("comparability_class")
        if path in seen:
            errs.append("%s indexed twice" % path)
        seen.add(path)
        if layer not in layers:
            errs.append("%s has unknown layer %r" % (path, layer))
        if cls not in classes:
            errs.append("%s has unknown comparability_class %r" % (path, cls))
        elif classes[cls].get("layer") != layer:
            errs.append("%s class %r belongs to layer %r, not %r"
                        % (path, cls, classes[cls].get("layer"), layer))
        if layer == "legacy" and cls == "decode-only-2048":
            errs.append("%s is legacy but claims decode-only-2048" % path)
    for lid, layer in layers.items():
        listed = set(layer.get("files", []))
        actual = {e["path"] for e in entries if e.get("layer") == lid}
        if listed != actual:
            errs.append("layer %s files drifted: %r vs %r"
                        % (lid, sorted(listed), sorted(actual)))
        if lid not in vc:
            errs.append("version_correspondence missing layer %r" % lid)
        for cid in layer.get("comparability_classes", []):
            if classes.get(cid, {}).get("layer") != lid:
                errs.append("layer %s lists foreign class %r" % (lid, cid))
    if not layers["legacy"].get("files"):
        errs.append("legacy layer is empty")
    decode_paths = set(layers["decode-only"].get("files") or [])
    if not decode_paths:
        errs.append("decode-only layer is empty (the 2026-12-18 A800 r14 replication is archived there)")
    a800_prefix = "data/replications/2026-12-18-bochencs-a800-qwen25-3b-nf4-r14/"
    a800 = 0
    for e in entries:
        if e.get("path") in decode_paths:
            is_a800 = e["path"].startswith(a800_prefix)
            a800 += is_a800
            if e.get("comparability_class") != "decode-only-2048":
                errs.append("%s is in the decode-only layer but class %r, want decode-only-2048"
                            % (e["path"], e.get("comparability_class")))
            doi = e.get("doi")
            if is_a800:
                if doi != "10.5281/zenodo.25403148":
                    errs.append("%s is an A800 r14 file but its DOI is %r, want "
                                "10.5281/zenodo.25403148 (decode-only layer v1.0.0)"
                                % (e["path"], doi))
                elif e.get("doi_url") != "https://doi.org/10.5281/zenodo.25403148":
                    errs.append("%s has doi_url %r" % (e["path"], e.get("doi_url")))
            elif doi is not None:
                errs.append("%s is not in the decode-only layer v1.0.0 deposit but "
                            "carries doi %r, want none (in-repo-only session)"
                            % (e["path"], doi))
            elif "doi_url" in e:
                errs.append("%s has doi_url without doi" % e["path"])
    if a800 != 15:
        errs.append("decode-only layer lost A800 r14 files: found %d of 15" % a800)
    for cid in ("legacy-generation-window", "decode-only-2048"):
        if cid not in classes:
            errs.append("comparability class %r missing" % cid)
    if classes.get("legacy-generation-window", {}).get("prefill_inside_window") is not True:
        errs.append("legacy-generation-window must record prefill_inside_window=true")
    if classes.get("decode-only-2048", {}).get("prefill_inside_window") is not False:
        errs.append("decode-only-2048 must record prefill_inside_window=false")
    if "10.5281/zenodo.25403148" not in vc.get("decode-only", {}).get("dataset_dois", []):
        errs.append("decode-only layer lost its archived dataset DOI 10.5281/zenodo.25403148")
    if "10.5281/zenodo.24709376" not in vc.get("legacy", {}).get("dataset_dois", []):
        errs.append("legacy layer lost the main dataset DOI")
    archives = idx.get("archives", [])
    for e in archives:
        layer = e.get("layer")
        if layer not in layers:
            errs.append("archive %r has unknown layer %r" % (e.get("name"), layer))
        elif e.get("version_doi") not in vc.get(layer, {}).get("dataset_dois", []):
            errs.append("archive %r version DOI %s is not in %s dataset_dois"
                        % (e.get("name"), e.get("version_doi"), layer))
    if not any(a.get("layer") == "decode-only"
               and a.get("version_doi") == "10.5281/zenodo.25403148"
               and a.get("concept_doi") == "10.5281/zenodo.25403147"
               for a in archives):
        errs.append("archives lost the decode-only layer v1.0.0 entry "
                    "(10.5281/zenodo.25403148, concept 10.5281/zenodo.25403147)")
    if not any(a.get("layer") == "legacy" for a in archives):
        errs.append("archives lost the legacy-layer entries")
    return errs


def check_stub_and_prefetch_copy():
    """The site stub is a thin 52-line script, not the 20-line stub current
    copy used to claim, and the --prefetch bullet must disclose that the
    estimator's legacy-generation-window prediction is not directly comparable
    with the container's decode-only measurement."""
    def norm(path):
        with open(os.path.join(ROOT, path), encoding="utf-8") as fh:
            return " ".join(fh.read().replace("*", "").replace("`", "").split())

    errs = []
    with open(os.path.join(ROOT, "run.sh"), encoding="utf-8") as fh:
        n_lines = len(fh.read().splitlines())
    pages = {rel: norm(rel)
             for rel in ("index.html", "container/index.html", "run.sh")}
    for rel, text in pages.items():
        if "20-line" in text or "~20 lines" in text:
            errs.append("%s still describes the %d-line stub as 20 lines"
                        % (rel, n_lines))
    if "thin %d-line stub" % n_lines not in pages["index.html"]:
        errs.append("index.html does not call run.sh a thin %d-line stub" % n_lines)
    if "thin %d-line stub" % n_lines not in pages["container/index.html"]:
        errs.append("container/index.html does not call run.sh a thin %d-line stub"
                    % n_lines)
    if "%d lines in total" % n_lines not in pages["run.sh"]:
        errs.append("run.sh audit note does not state its %d-line length" % n_lines)
    container = pages["container/index.html"]
    idx = container.find("--prefetch</code>")
    bullet = container[idx:idx + 900] if idx >= 0 else ""
    for phrase in ("--prefetch", "window_class",
                   'window_class: "legacy-generation-window"',
                   "not directly comparable", "decode-only"):
        if phrase not in bullet:
            errs.append("container/index.html --prefetch bullet lacks %r" % phrase)
    return errs


def main():
    bad = check_data_invariants()
    for claim in CLAIMS:
        bad += check(claim)
    for claim in CARD_CLAIMS:
        bad += check_card(claim)
    for claim in STACK_CLAIMS:
        bad += check_stack(claim)
    for claim in EXTRAP_CLAIMS:
        bad += check_extrap(claim)
    deg_errs, deg_n = check_degenerate_confidence()
    bad += deg_errs
    bad += check_coverage_neutral()
    bad += check_h1_h2_copy_consistency()
    bad += check_data_layers()
    bad += check_stub_and_prefetch_copy()
    bad += check_csp()
    if bad:
        for e in bad:
            print("FAIL: %s" % e, file=sys.stderr)
        return 1
    print("headline consistency: %d claims + %d per-card + %d stack claims + "
          "%d extrapolation claims; curves.json invariants OK on estimate.py and "
          "estimate.js; %d degenerate confidence check(s) capped low; coverage "
          "grid stack-neutral; H1/H2 window disclosures current; CSP hashes current on every page"
          % (len(CLAIMS), len(CARD_CLAIMS), len(STACK_CLAIMS),
             len(EXTRAP_CLAIMS), deg_n))
    return 0


if __name__ == "__main__":
    sys.exit(main())

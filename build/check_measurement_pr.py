#!/usr/bin/env python3
"""Measurement check for PRs touching build/measured.csv or data/replications/.

Diffs the measurement data against a base ref, validates every new CSV row and
replication report, and compares each new measurement with the published fitted
curve (build/estimate.py). Prints a sticky markdown comment; with --post it
creates or updates that comment on the pull request via gh (CI only).

    python3 build/check_measurement_pr.py --base origin/main
    PR_NUMBER=123 GH_TOKEN=... python3 build/check_measurement_pr.py \
        --base origin/main --post

New reports are graded by the vendored ecocompute-mlcube validator
(build/vendor/mlcube/, schema and validator from release schema-1.4-r13,
commit 98c0ae0: schema 1.4 unchanged, strict 10 Hz achieved-rate floor,
full-L0 per-arm targets, verifiable dataset sidecars, power/throughput,
thermal-peak, model_format and quality checks):
schema-invalid reports and Protocol violations fail the check the same
way a malformed row does. Under Protocol v1.2 §4.4 a measured report (schema
1.2+) must also declare the machine-readable measurement.window_class
(decode-only or legacy-generation-window); a missing or unknown class fails
closed. Residuals against the fitted legacy curves are only shown for
legacy-generation-window reports: decode-only and unclassified reports are a
separate comparability class and get a non-comparable cell instead.
The check is blocking; a maintainer who decides to accept a non-conformant
report must override the CI result explicitly.

Exit codes: 0 = data parses and loads, 1 = malformed rows/reports or a report
that fails the schema/validator (the comment lists them). Residuals and sign
mismatches are informational, never failures.
"""
import argparse
import csv
import io
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import estimate  # noqa: E402

MARKER = "<!-- measurement-check -->"
CSV_PATH = "build/measured.csv"
REP_DIR = "data/replications/"
REQUIRED_COLS = ("gpu", "arch", "model", "params_b", "precision",
                 "energy_fp16_j1k", "energy_quant_j1k")
VENDOR = os.path.join(HERE, "vendor", "mlcube")
# Conformance is defined against schema 1.2+ (the validator's own floor);
# older archived reports stay on the structural checks only.
REPORT_VERSIONS = ("ecocompute-energy/1.2", "ecocompute-energy/1.3",
                   "ecocompute-energy/1.4")
WINDOW_CLASSES = ("decode-only", "legacy-generation-window")

_validator = None
_schema = None


def load_validator():
    """The vendored mlcube validator module + schema (loaded once)."""
    global _validator, _schema
    if _validator is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "vendored_mlcube_validate",
            os.path.join(VENDOR, "tools", "validate.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with open(os.path.join(VENDOR, "schema", "energy.schema.json"),
                  encoding="utf-8") as fh:
            _schema = json.load(fh)
        _validator = mod
    return _validator, _schema


def git_show(ref, path):
    try:
        out = subprocess.run(["git", "show", "%s:%s" % (ref, path)],
                             capture_output=True, text=True, check=True)
        return out.stdout
    except (subprocess.CalledProcessError, OSError):
        return None


def read_csv(text):
    lines = [l for l in text.splitlines()
             if l.strip() and not l.lstrip('"').startswith("#")]
    return list(csv.DictReader(io.StringIO("\n".join(lines))))


def row_key(row):
    return tuple(row.get(c, "") for c in REQUIRED_COLS) + (row.get("session", ""),)


def check_csv_row(row, where):
    problems = []
    for c in REQUIRED_COLS:
        if not (row.get(c) or "").strip():
            problems.append("%s: empty column %r" % (where, c))
    if problems:
        return problems
    try:
        fp16, quant = float(row["energy_fp16_j1k"]), float(row["energy_quant_j1k"])
        float(row["params_b"])
    except ValueError:
        return ["%s: non-numeric energy/params value" % where]
    if fp16 <= 0 or quant <= 0:
        problems.append("%s: energy values must be positive" % where)
    if row["precision"] not in ("NF4", "INT8"):
        problems.append("%s: precision must be NF4 or INT8, got %r"
                        % (where, row["precision"]))
    return problems


def fitted(params_b, arch, precision):
    """(delta_pct, note, est): fitted curve value, or the estimator's note."""
    try:
        est = estimate.estimate(float(params_b), arch, precision)
    except Exception as exc:  # estimator must never crash the check
        return None, "estimator error: %s" % exc, None
    if "error" in est:
        return None, est["error"], None
    return est.get("delta_pct"), None, est


def pct(v):
    return "%+.1f%%" % v


def stack_relation(run_bnb, est):
    """(relation, curve_stack): same-stack residuals get a magnitude; anything
    else is direction-only, because quantization kernels move between bnb
    releases and the residual would not be attributable to the GPU."""
    curve_stack = (est or {}).get("stack") or "unknown"
    if curve_stack == "unknown":
        return "unknown-curve", curve_stack
    if not run_bnb:
        return "unknown-run", curve_stack
    return ("same" if str(run_bnb) == str(curve_stack) else "cross"), curve_stack


def residual_cell(measured, fit, note, relation="same", curve_stack="",
                  window_class="legacy-generation-window"):
    if window_class != "legacy-generation-window":
        if window_class == "decode-only":
            return "not comparable (decode-only vs legacy curve)"
        return "not comparable (window class unclassified)"
    if fit is None:
        return "— (%s)" % note if note else "—"
    r = measured - fit
    sign_flip = (measured < 0) != (fit < 0)
    if relation == "same":
        flag = " ⚠️ sign" if sign_flip else ""
        return "%+.1f pp%s" % (r, flag)
    if relation == "cross":
        return ("cross-stack: direction %s" % ("FLIPS ⚠️" if sign_flip else "agrees"))
    if relation == "unknown-run":
        return "not attributable (run stack not recorded)"
    return "not attributable (fit stack not recorded)"


def check_reports(base):
    problems, rows = [], []
    out = subprocess.run(["git", "diff", "--name-status", base, "--", REP_DIR],
                         capture_output=True, text=True)
    changed = []
    for line in out.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) == 2 and parts[0] in ("A", "M") and parts[1].endswith(".json"):
            changed.append(parts[1])
    for path in sorted(changed):
        try:
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, ValueError) as exc:
            problems.append("`%s`: does not parse (%s)" % (path, exc))
            continue
        name = os.path.basename(path)
        ver = str(d.get("schema_version", ""))
        if not ver.startswith("ecocompute-energy/"):
            problems.append("`%s`: schema_version %r" % (name, ver))
        sut = d.get("system_under_test") or {}
        wl = d.get("workload") or {}
        gpu = sut.get("gpu") if isinstance(sut, dict) else None
        model = wl.get("model_name") if isinstance(wl, dict) else None
        prec = wl.get("precision") if isinstance(wl, dict) else None
        params = wl.get("params_b") if isinstance(wl, dict) else None
        if not gpu:
            problems.append("`%s`: missing system_under_test.gpu" % name)
        if not model or not isinstance(params, (int, float)) or params <= 0:
            problems.append("`%s`: missing/invalid workload.model_name or params_b" % name)
        if prec not in ("NF4", "INT8"):
            problems.append("`%s`: workload.precision must be NF4 or INT8, got %r"
                            % (name, prec))
        if ver in REPORT_VERSIONS:
            # Full schema + protocol validation with the same checker the
            # project asks contributors to run. report_dir is omitted: the
            # report's L0 sidecars may live outside the repository.
            try:
                validator, schema = load_validator()
                verdict, violations, _ = validator.validate_report(
                    d, schema, "v1.1-core")
            except SystemExit:
                problems.append(
                    "`%s`: vendored validator unavailable (install jsonschema: "
                    "pip install jsonschema)" % name)
            except Exception as exc:
                problems.append("`%s`: validator error (%s)" % (name, exc))
            else:
                if verdict != "protocol-conformant":
                    detail = "; ".join(violations[:5]) or "no detail"
                    if len(violations) > 5:
                        detail += "; (+%d more)" % (len(violations) - 5)
                    problems.append(
                        "`%s`: %s with the vendored validator - %s"
                        % (name, verdict, detail))
            # Protocol v1.2 §4.4: the vendored schema-1.4-r13 validator predates
            # the additive window_class field, so the measurement gate enforces
            # the machine-readable class here. Missing fails closed; it must
            # never be inferred from the free-text window_note.
            mblk = d.get("measurement") if isinstance(d.get("measurement"), dict) else {}
            wclass = mblk.get("window_class")
            res0 = d.get("results") if isinstance(d.get("results"), dict) else {}
            measured_claim = (res0.get("basis") == "measured"
                              or mblk.get("measurement_source") == "direct-nvml")
            if measured_claim and wclass is None:
                problems.append(
                    "`%s`: measurement.window_class not stated for a measured "
                    "report (Protocol v1.2 §4.4; declare decode-only or "
                    "legacy-generation-window - window_note is not enough)"
                    % name)
            elif wclass is not None and wclass not in WINDOW_CLASSES:
                problems.append(
                    "`%s`: measurement.window_class %r is not one of %s "
                    "(Protocol v1.2 §4.4)"
                    % (name, wclass, ", ".join(WINDOW_CLASSES)))
        mblk = d.get("measurement") if isinstance(d.get("measurement"), dict) else {}
        wclass = mblk.get("window_class")
        wclass_known = wclass if wclass in WINDOW_CLASSES else None
        measured, fit_cell, resid = None, "—", "—"
        stack_txt = "—"
        res = d.get("results") if isinstance(d.get("results"), dict) else {}
        vs = res.get("vs_fp16_energy_pct")
        arch = sut.get("gpu_arch") if isinstance(sut, dict) else None
        pkgs = ((d.get("software") or {}).get("packages") or {})
        run_bnb = pkgs.get("bitsandbytes") or ""
        if isinstance(vs, (int, float)) and arch and isinstance(params, (int, float)):
            measured = float(vs)
            fit, note, est = fitted(params, arch, prec)
            rel, curve_stack = stack_relation(run_bnb, est)
            stack_txt = "bnb %s / fit %s" % (run_bnb or "not recorded", curve_stack)
            fit_cell = pct(fit) if fit is not None else "—"
            resid = residual_cell(measured, fit, note, rel, curve_stack,
                                  wclass_known)
        rows.append({
            "file": name, "gpu": gpu or "?", "model": model or "?",
            "prec": prec or "?", "stack": stack_txt,
            "measured": pct(measured) if measured is not None else "—",
            "fit": fit_cell, "resid": resid,
        })
    return len(changed), problems, rows


def build_comment(base, n_csv, csv_problems, old_rows, rows_md,
                  n_rep, rep_problems, rep_rows):
    bad = csv_problems + rep_problems
    parts = [MARKER, "## Measurement check", ""]
    if not n_csv and not n_rep and not bad:
        parts.append("No measurement-data changes against `%s`." % base)
        return "\n".join(parts) + "\n"
    parts.append("Changes against `%s`: **%d new row(s)** in `%s`, **%d new/updated "
                 "replication report(s)** in `%s`."
                 % (base, n_csv, CSV_PATH, n_rep, REP_DIR))
    if rows_md:
        parts += ["", "### New rows in `%s`" % CSV_PATH, "",
                  "| GPU | Arch | Model | Params | Prec | Stack | ΔE measured | ΔE fitted | Residual |",
                  "| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: |"]
        for r in rows_md:
            parts.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                r["gpu"], r["arch"], r["model"], r["params"], r["prec"],
                r["stack"], r["measured"], r["fit"], r["resid"]))
        parts += ["", "ΔE is energy per token vs the FP16 baseline on the same card; "
                  "fitted values come from `build/estimate.py` (published curves built "
                  "from legacy generation-window anchors, batch 1, ctx 2048; decode-only "
                  "current-main and r13-container runs are a separate comparability class until the curves "
                  "are refreshed). Reports must declare measurement.window_class (Protocol v1.2 §4.4); "
                  "a missing or unknown class fails the check. A magnitude residual (pp) is only shown for "
                  "legacy-generation-window reports when the "
                  "row's bitsandbytes version matches the curve's fit stack; rows from "
                  "another stack, or with either stack unrecorded, get a direction-only "
                  "cell instead — their distance from the curve is not attributable to "
                  "the GPU. Residuals are informational, not a failed check."]
    if rep_rows:
        parts += ["", "### New / updated replication reports", "",
                  "| Report | GPU | Model | Prec | Stack | ΔE measured | ΔE fitted | Residual |",
                  "| --- | --- | --- | --- | --- | ---: | ---: | ---: |"]
        for r in rep_rows:
            parts.append("| `%s` | %s | %s | %s | %s | %s | %s | %s |" % (
                r["file"], r["gpu"], r["model"], r["prec"], r["stack"],
                r["measured"], r["fit"], r["resid"]))
    if old_rows:
        parts += ["", "%d row(s) in `%s` were removed or edited in place — "
                  "`data/coverage_matrix.csv` and the grid regenerate downstream."
                  % (len(old_rows), CSV_PATH)]
    parts.append("")
    if bad:
        parts += ["**Verdict: FAIL — %d problem(s)**" % len(bad), ""]
        parts += ["- %s" % p for p in bad]
    else:
        parts.append("**Verdict: OK — every new row parses and every new report "
                     "passes the vendored schema + validator.**")
    return "\n".join(parts) + "\n"


def post_comment(markdown):
    pr = os.environ.get("PR_NUMBER")
    repo = os.environ.get("GITHUB_REPOSITORY")
    if not (pr and repo):
        print("not posting (PR_NUMBER/GITHUB_REPOSITORY unset)", file=sys.stderr)
        return
    try:
        found = subprocess.run(
            ["gh", "api", "--paginate",
             "repos/%s/issues/%s/comments" % (repo, pr),
             "--jq", '.[] | select(.body | contains("%s")) | .id' % MARKER],
            capture_output=True, text=True, check=True).stdout.split()
        payload = json.dumps({"body": markdown})
        if found:
            url = "repos/%s/issues/comments/%s" % (repo, found[0])
            method = "PATCH"
        else:
            url = "repos/%s/issues/%s/comments" % (repo, pr)
            method = "POST"
        subprocess.run(["gh", "api", "--method", method, url, "--input", "-"],
                       input=payload, text=True, capture_output=True, check=True)
        print("comment %s on PR #%s" % ("updated" if found else "created", pr))
    except (subprocess.CalledProcessError, OSError) as exc:
        # Fork PRs get a read-only token; never fail the check over the comment.
        print("WARN: could not post comment: %s" % exc, file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="origin/main",
                    help="git ref to diff against (default: origin/main)")
    ap.add_argument("--post", action="store_true",
                    help="create/update the sticky PR comment via gh")
    args = ap.parse_args()

    with open(os.path.join(ROOT, CSV_PATH), encoding="utf-8-sig") as fh:
        current = read_csv(fh.read())
    base_text = git_show(args.base, CSV_PATH)
    base_rows = read_csv(base_text) if base_text else []
    base_keys = {row_key(r) for r in base_rows}
    new_rows = [r for r in current if row_key(r) not in base_keys]
    current_keys = {row_key(r) for r in current}
    old_rows = [r for r in base_rows if row_key(r) not in current_keys]

    csv_problems, rows_md = [], []
    for i, row in enumerate(new_rows, 1):
        where = "`%s` new row %d (%s %sB %s)" % (
            CSV_PATH, i, row.get("gpu", "?"), row.get("params_b", "?"),
            row.get("precision", "?"))
        row_problems = check_csv_row(row, where)
        csv_problems += row_problems
        if row_problems:
            continue
        fp16, quant = float(row["energy_fp16_j1k"]), float(row["energy_quant_j1k"])
        measured = (quant - fp16) / fp16 * 100.0
        fit, note, est = fitted(row["params_b"], row["arch"], row["precision"])
        rel, curve_stack = stack_relation((row.get("bnb") or "").strip(), est)
        rows_md.append({
            "gpu": row["gpu"], "arch": row["arch"], "model": row["model"],
            "params": row["params_b"], "prec": row["precision"],
            "stack": "bnb %s / fit %s" % (row.get("bnb") or "not recorded", curve_stack),
            "measured": pct(measured),
            "fit": pct(fit) if fit is not None else "—",
            "resid": residual_cell(measured, fit, note, rel, curve_stack),
        })

    n_rep, rep_problems, rep_rows = check_reports(args.base)
    comment = build_comment(args.base, len(new_rows), csv_problems, old_rows,
                            rows_md, n_rep, rep_problems, rep_rows)
    print(comment)
    if args.post:
        post_comment(comment)
    return 1 if (csv_problems or rep_problems) else 0


if __name__ == "__main__":
    sys.exit(main())

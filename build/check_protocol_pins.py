#!/usr/bin/env python3
"""Protocol v1.2 current-main pins and protocol_version consistency.

The spec, changelog and reader pages publish SHA-256 pins for the current-main
schema/validator and state the v1.2 protocol_version requirement. This guard
fails when

  * a pre-protocol_version current-main pin survives in current-facing copy,
  * the spec (Markdown + HTML) or key pages drift from the required pins or
    the protocol_version wording, or
  * the pinned r14 release artifacts (vendor + notebook) stop matching their
    hashes or the notebook stops declaring protocol_version +
    measurement.window_class (the historical r13 artifacts predated both
    fields but accepted them as additive properties).
"""
import hashlib
import html
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

SCHEMA_SHA = "026f2ca8e4d1c837c43be13f028298531583a8bd2a0f85eefeae94e618c57408"
VALIDATOR_SHA = "db0763afe1998f5ba9ae9cde423c62c347845ffffc44039aa8b112863fc9c07f"
SCHEMA_SHORT = "026f2ca8…18c57408"
VALIDATOR_SHORT = "db0763af…3fc9c07f"
OLD_SCHEMA_SHA = "86a9a109aaf25845c8e862583c5e536e42eea1146a70edbd2912b2fe3f31e9bf"
OLD_VALIDATOR_SHA = "5c468fe2081d4971a4fccfeeae333fbdb6d74645298a4231c93ccbb0de6b9257"
OLD_SCHEMA_SHORT = "86a9a109…3f31e9bf"
OLD_VALIDATOR_SHORT = "5c468fe2…de6b9257"
R13_SCHEMA_SHA = "094bec1555f559ada7979bc0a47b0752388f74a237876d4156d0f07f632c7d0f"
R13_VALIDATOR_SHA = "e45dc4fb27cac67dfc268571835d6893c25547f326f46818c193befc78955eac"
PATTERN = r"^ecocompute-protocol/[0-9]+\.[0-9]+$"

CURRENT_FACING = [
    "index.html",
    "container/index.html",
    "zh/index.html",
    "schema/index.html",
    "changelog/index.html",
    "method/index.html",
    "contribute/index.html",
    "measured/index.html",
    "cite/index.html",
    "spec/ecocompute-protocol-v1.2.md",
    "spec/ecocompute-protocol-v1.2.html",
]


def read_text(rel):
    with open(os.path.join(ROOT, rel), "rb") as fh:
        return fh.read().decode("utf-8")


def flat(text):
    return " ".join(text.split())


def strip_html(text):
    return re.sub(r"<[^>]+>", "", text)


def main():
    errs = []
    docs = {rel: read_text(rel) for rel in CURRENT_FACING}

    for rel, text in docs.items():
        for old in (OLD_SCHEMA_SHA, OLD_VALIDATOR_SHA, OLD_SCHEMA_SHORT, OLD_VALIDATOR_SHORT):
            if old in text:
                errs.append("%s: stale pre-protocol_version current-main pin %s survives" % (rel, old))

    for rel in ("spec/ecocompute-protocol-v1.2.md", "spec/ecocompute-protocol-v1.2.html"):
        raw = docs[rel]
        if rel.endswith(".html"):
            flat_text = flat(html.unescape(strip_html(raw)))
        else:
            flat_text = flat(raw.replace("`", "").replace("*", ""))
        for label, needle in (
            ("schema full sha", SCHEMA_SHA),
            ("validator full sha", VALIDATOR_SHA),
            ("schema short sha", SCHEMA_SHORT),
            ("validator short sha", VALIDATOR_SHORT),
            ("protocol_version", "protocol_version"),
            ("pattern", PATTERN),
            ("protocol 1.2 value", "ecocompute-protocol/1.2"),
            ("section 4.4.5", "4.4.5"),
            ("r13 predates both fields", "predates window_class and protocol_version"),
            ("r13 accepts additive fields", "accept additive properties"),
            ("r13 schema history pin", R13_SCHEMA_SHA),
            ("r13 validator history pin", R13_VALIDATOR_SHA),
            ("r14 release schema pin", SCHEMA_SHA),
            ("r14 release validator pin", VALIDATOR_SHA),
            ("Level A protocol_version pattern", "protocol_version, when present, must match"),
            ("Level B protocol_version floor", "protocol_version ecocompute-protocol/1.2 or later"),
            ("missing/older fails closed", "missing or older fails closed"),
            ("r13 unclassified", "unclassified"),
        ):
            if needle not in flat_text:
                errs.append("%s: missing %s (%r)" % (rel, label, needle))

    for rel, needles in (
        ("schema/index.html", (
            "protocol_version", PATTERN, "protocol_version, when present, must match",
            "ecocompute-protocol/1.2 or later", "missing or older",
            "accept them as additive properties",
        )),
        ("index.html", (
            "protocol_version", "ecocompute-protocol/1.2", "decode-only report",
        )),
        ("container/index.html", (
            "protocol_version", PATTERN, "Protocol v1.2 §4.4.5", "missing or older fails closed",
            "additive property",
        )),
        ("zh/index.html", ("protocol_version", "ecocompute-protocol/1.2")),
        ("contribute/index.html", (
            "protocol_version", "ecocompute-protocol/1.2", "§4.4.5", "missing or older fails closed",
        )),
        ("method/index.html", (
            "protocol_version", "ecocompute-protocol/1.2", "§4.4.5", "missing or older", "additive property",
        )),
        ("measured/index.html", (
            "protocol_version", "ecocompute-protocol/1.2", "§4.4.5", "unclassified",
        )),
        ("cite/index.html", ("protocol_version",)),
        ("changelog/index.html", (
            SCHEMA_SHORT, VALIDATOR_SHORT, "protocol_version", PATTERN, "§4.4.5",
        )),
    ):
        flat_text = flat(html.unescape(strip_html(docs[rel])))
        for needle in needles:
            if needle not in flat_text:
                errs.append("%s: missing protocol_version marker %r" % (rel, needle))

    cr = read_text("build/colab_report.py")
    for label, token in (
        ("SCHEMA_VERSION", 'SCHEMA_VERSION = "ecocompute-energy/1.4"'),
        ("PROTOCOL_VERSION", 'PROTOCOL_VERSION = "ecocompute-protocol/1.2"'),
        ("r14 schema pin", 'PINNED_SCHEMA_SHA256 = "%s"' % SCHEMA_SHA),
        ("r14 validator pin", 'PINNED_VALIDATOR_SHA256 = "%s"' % VALIDATOR_SHA),
        ("report protocol_version", '"protocol_version": PROTOCOL_VERSION'),
        ("report window_class", '"window_class": "decode-only"'),
    ):
        if token not in cr:
            errs.append("build/colab_report.py: %s drifted (%r)" % (label, token))

    for rel, want in (
        ("build/vendor/mlcube/schema/energy.schema.json", SCHEMA_SHA),
        ("build/vendor/mlcube/tools/validate.py", VALIDATOR_SHA),
    ):
        data = open(os.path.join(ROOT, rel), "rb").read()
        got = hashlib.sha256(data).hexdigest()
        if got != want:
            errs.append("%s: vendored r14 hash %s != %s" % (rel, got, want))

    nb = json.load(open(os.path.join(ROOT, "notebooks", "ecocompute-measure.ipynb"), encoding="utf-8"))
    code = "\n".join(
        "".join(cell.get("source", [])) for cell in nb.get("cells", [])
        if cell.get("cell_type") == "code"
    )
    for label, needle in (
        ("notebook PROTOCOL_VERSION", 'PROTOCOL_VERSION = "ecocompute-protocol/1.2"'),
        ("notebook protocol_version", '"protocol_version": PROTOCOL_VERSION'),
        ("notebook window_class", '"window_class": "decode-only"'),
        ("notebook r14 schema pin", SCHEMA_SHA),
        ("notebook r14 validator pin", VALIDATOR_SHA),
    ):
        if needle not in code:
            errs.append("notebooks/ecocompute-measure.ipynb: missing %s (%r)" % (label, needle))

    if errs:
        for e in errs:
            print("FAIL: %s" % e, file=sys.stderr)
        return 1
    print(
        "protocol pins OK: current-main schema %s / validator %s across %d current-facing files; "
        "protocol_version floor documented; r14 release pins in vendor + notebook; "
        "r13 pins retained as history"
        % (SCHEMA_SHORT, VALIDATOR_SHORT, len(CURRENT_FACING))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

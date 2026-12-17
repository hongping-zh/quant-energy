#!/usr/bin/env python3
"""Guard the r13 conformance copy (N3): the released schema-1.4-r13 reports are
schema-valid ecocompute-energy/1.4 but lack machine-readable
measurement.window_class, so under Protocol v1.2 they are unclassified and not
protocol-conformant. Current-facing pages must not claim r13 reports validate
against / are conformant under current Protocol v1.2; they must keep the
warning and the rerun path, and the site measurement gate must fail closed on a
missing window_class (never infer it from prose).

    python3 build/test_site_claims.py
"""
import html
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

PAGES = [
    "index.html", "container/index.html", "zh/index.html",
    "measured/index.html", "contribute/index.html", "method/index.html",
    "schema/index.html", "cite/index.html",
    "spec/ecocompute-protocol-v1.2.md", "spec/ecocompute-protocol-v1.2.html",
]


def visible(text, is_html):
    if is_html:
        text = re.sub(r"<[^>]+>", " ", text)
        text = html.unescape(text)
    return " ".join(text.split())


FORBIDDEN = [
    r"whose reports validate as ecocompute-energy/1\.4 against the current protocol v1\.2",
    r"r13[^.]{0,160}validate[s]?[^.]{0,80}against the current protocol v1\.2",
    r"其报告按 ecocompute-energy/1\.4 校验、?对照当前协议 v1\.2",
    r"(?<!not )(?<!非 )protocol-conformant(?=[^.]{0,40}under (?:the )?(?:current )?protocol v1\.2)"
    r"[^.]{0,80}r13",
]


def main():
    errs = []
    texts = {}
    for rel in PAGES:
        path = ROOT / rel
        if not path.is_file():
            errs.append("missing current-facing page %s" % rel)
            continue
        raw = path.read_text(encoding="utf-8")
        texts[rel] = visible(raw, rel.endswith(".html"))
        lowered = texts[rel].lower()
        for pat in FORBIDDEN:
            for m in re.finditer(pat, lowered if pat.isascii() else texts[rel],
                                 flags=re.IGNORECASE):
                errs.append("%s matches forbidden r13 conformance claim: %r"
                            % (rel, m.group(0)[:140]))

    def need(rel, phrases):
        text = texts.get(rel, "").lower()
        for phrase in phrases:
            if phrase.lower() not in text:
                errs.append("%s lost required r13 copy: %r" % (rel, phrase))

    need("index.html", [
        "unclassified and not protocol-conformant",
        "rerun with the schema-1.4-r14 release or current main",
    ])
    need("container/index.html", [
        "unclassified and not protocol-conformant",
        "rerun with the schema-1.4-r14 release or current main",
        "never infers it from prose",
    ])
    for rel in ("index.html", "container/index.html"):
        if "/spec/ecocompute-protocol-v1.2.html#s8-version-correspondence" not in \
                (ROOT / rel).read_text(encoding="utf-8"):
            errs.append("%s lost link to spec §8 version correspondence" % rel)
    need("zh/index.html", ["未分类、非 protocol-conformant", "重跑"])
    need("measured/index.html", ["unclassified until rerun"])
    need("contribute/index.html", ["unclassified until rerun"])
    need("schema/index.html", ["unclassified under"])
    need("cite/index.html", ["unclassified under v1.2"])
    need("method/index.html", ["not protocol-conformant"])
    need("spec/ecocompute-protocol-v1.2.md", [
        "schema-valid but unclassified and not protocol-conformant"])
    need("spec/ecocompute-protocol-v1.2.html", [
        "schema-valid but unclassified and not protocol-conformant"])

    container_raw = (ROOT / "container/index.html").read_text(encoding="utf-8")
    if 'id="r13-conformance"' not in container_raw:
        errs.append("container/index.html lost top r13 conformance callout")
    else:
        callout = text_pos = None
        for pos, line in enumerate(container_raw.splitlines(), 1):
            if 'id="r13-conformance"' in line:
                callout = pos
            if "0 · What the container guarantees" in line and text_pos is None:
                text_pos = pos
        if callout is None or text_pos is None or callout > text_pos:
            errs.append("r13 conformance callout must stay near the top of container/index.html")

    gate = " ".join(
        (ROOT / "build/check_measurement_pr.py").read_text(encoding="utf-8").split())
    for marker in (
        "measurement.window_class not stated for a measured",
        "never be inferred from the free-text window_note",
        "window_note is not enough",
        "missing or unknown class fails closed",
    ):
        if marker not in gate:
            errs.append("check_measurement_pr.py lost window_class fail-closed marker %r"
                        % marker)

    if errs:
        for e in errs:
            print("FAIL: %s" % e, file=sys.stderr)
        return 1
    print("r13 conformance copy OK: %d pages, forbidden claims absent, warnings and "
          "rerun path present, measurement gate fails closed" % len(PAGES))
    return 0


if __name__ == "__main__":
    sys.exit(main())

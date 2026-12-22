#!/usr/bin/env python3
"""Check the pinned Colab notebook tag across code, template and site copy.

    python3 build/check_notebook_pin.py
    python3 build/check_notebook_pin.py --require-tag

The expected tag is single-sourced from build/colab_report.py NOTEBOOK_PIN.
Every current-facing notebook link / "pinned tag" mention, the generator
template and the notebook's embedded NOTEBOOK_PIN must use that tag. When the
local repository has the tag, the notebook bytes at the tag must equal the
working-tree notebook; --require-tag turns a missing tag into a failure.
changelog/index.html is historical and may keep mentioning older tags.
"""
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUILD = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(BUILD))
import colab_report as cr  # noqa: E402

NOTEBOOK_REL = "notebooks/ecocompute-measure.ipynb"
SKIP_DIRS = {".git", "node_modules", "vendor", "__pycache__", ".wrangler"}
SCAN_SUFFIXES = {".html", ".md", ".json", ".ipynb", ".py", ".sh", ".yml", ".yaml", ".txt"}
HISTORICAL = {"changelog/index.html"}
# hf/dataset/metadata/ is a verbatim snapshot of the paper repo's session
# metadata (mirrored to Hugging Face), not current-facing copy: its links stay
# byte-identical to upstream.
SNAPSHOT_PREFIXES = ("hf/dataset/metadata/",)
SELF = "build/check_notebook_pin.py"
BLOB_RE = re.compile(r"/blob/([^/\s\"'<>]+)/notebooks/ecocompute-measure\.ipynb")
PIN_TEXT_RE = re.compile(r"pinned (?:to )?tag (?:<code>)?([A-Za-z0-9._-]+)(?:</code>)?")


def iter_files():
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() not in SCAN_SUFFIXES:
            continue
        if path.relative_to(ROOT).as_posix().startswith(SNAPSHOT_PREFIXES):
            continue
        yield path


def main(argv):
    require_tag = "--require-tag" in argv
    pin = cr.NOTEBOOK_PIN
    errs = []

    if not re.fullmatch(r"site-\d{4}-\d{2}-\d{2}[a-z]?", pin):
        errs.append("colab_report.NOTEBOOK_PIN is not a site tag: %r" % pin)

    notebook_path = ROOT / NOTEBOOK_REL
    if not notebook_path.is_file():
        errs.append("missing %s" % NOTEBOOK_REL)
        cells_text = ""
    else:
        nb = json.loads(notebook_path.read_text(encoding="utf-8"))
        cells_text = "\n".join(
            "".join(c.get("source", [])) for c in nb.get("cells", [])
            if c.get("cell_type") == "code")
        if 'NOTEBOOK_PIN = "%s"' % pin not in cells_text:
            errs.append("committed notebook does not embed NOTEBOOK_PIN = %r" % pin)

    template = (BUILD / "make_variable_matrix.py").read_text(encoding="utf-8")
    if "/blob/%s/notebooks/ecocompute-measure.ipynb" % pin not in template:
        errs.append("make_variable_matrix.py template does not link %s" % pin)

    test_src = (BUILD / "test_colab_notebook.py").read_text(encoding="utf-8")
    if "NOTEBOOK_TAG = cr.NOTEBOOK_PIN" not in test_src:
        errs.append("test_colab_notebook.py must take NOTEBOOK_TAG from colab_report")

    links = 0
    for path in iter_files():
        rel = path.relative_to(ROOT).as_posix()
        if rel == SELF:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for m in BLOB_RE.finditer(text):
            links += 1
            if m.group(1) != pin:
                errs.append("%s links notebook at tag %s, want %s" % (rel, m.group(1), pin))
        if rel in HISTORICAL:
            continue
        for m in PIN_TEXT_RE.finditer(text):
            tag = m.group(1).rstrip(".,;")
            if tag.startswith("site-") and tag != pin:
                errs.append("%s mentions pinned tag %s, want %s" % (rel, tag, pin))
    if links < 5:
        errs.append("expected at least 5 pinned notebook links, found %d" % links)

    tag_status = "missing"
    try:
        commit = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--verify", "-q",
             "refs/tags/%s^{commit}" % pin],
            capture_output=True, text=True, check=False)
    except OSError as exc:
        commit = None
        errs.append("cannot run git to verify tag %s: %s" % (pin, exc))
    if commit is not None and commit.returncode == 0:
        tag_commit = commit.stdout.strip()
        shown = subprocess.run(
            ["git", "-C", str(ROOT), "show", "%s:%s" % (pin, NOTEBOOK_REL)],
            capture_output=True, check=False)
        if shown.returncode != 0:
            errs.append("tag %s has no %s" % (pin, NOTEBOOK_REL))
        elif notebook_path.is_file() and shown.stdout != notebook_path.read_bytes():
            errs.append(
                "tag %s (%s) notebook bytes differ from the working tree: the "
                "pinned tag must carry the current notebook, cut a new tag "
                "instead of moving it" % (pin, tag_commit[:7]))
        else:
            tag_status = "verified at %s" % tag_commit[:7]
    else:
        if require_tag:
            errs.append("tag %s is not present locally (--require-tag)" % pin)
        else:
            tag_status = "absent locally (skipped; pass --require-tag to enforce)"

    if errs:
        for e in errs:
            print("FAIL: %s" % e, file=sys.stderr)
        return 1
    print("notebook pin %s OK: %d link(s), template, notebook embed; tag %s"
          % (pin, links, tag_status))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

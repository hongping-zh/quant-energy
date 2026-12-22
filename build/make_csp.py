#!/usr/bin/env python3
"""Stamp every HTML page's <meta> Content-Security-Policy with per-page hashes.

    python3 build/make_csp.py           # rewrite stale pages
    python3 build/make_csp.py --check   # CI: fail if any page is stale
    python3 build/make_csp.py FILE...   # check/refresh specific pages
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import csp_lib  # noqa: E402

# hf/ is the Hugging Face mirror source tree (dataset card + static demo Space),
# served by Hugging Face, not GitHub Pages: its pages must stay byte-identical
# to what hf-sync pushes and are not stamped with a site CSP.
SKIP_DIRS = {".git", "node_modules", "vendor", ".wrangler", "__pycache__", "hf"}


def iter_pages(root=ROOT):
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            if not name.lower().endswith(".html"):
                continue
            if name.startswith("google") and name.endswith(".html"):
                continue  # Google site verification: must stay a one-line text file
            out.append(os.path.relpath(os.path.join(dirpath, name), root))
    return out


def refresh(path, check_only):
    with open(path, "rb") as fh:
        data = fh.read()
    text = data.decode("utf-8")
    try:
        updated = csp_lib.apply_csp(text)
    except ValueError as exc:
        return "ERROR %s: %s" % (path, exc)
    if updated == text:
        return None
    if check_only:
        return "STALE %s" % path
    with open(path, "wb") as fh:
        fh.write(updated.encode("utf-8"))
    return "stamped %s" % path


def main(argv):
    check_only = "--check" in argv
    args = [a for a in argv if not a.startswith("--")]
    pages = args or iter_pages()
    changed = errors = 0
    for rel in pages:
        path = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
        message = refresh(path, check_only)
        if not message:
            continue
        if message.startswith("ERROR"):
            errors += 1
            print(message, file=sys.stderr)
        else:
            changed += 1
            print(message)
    if check_only and changed:
        print("FAIL: %d page(s) have a stale CSP - run python3 build/make_csp.py"
              % changed, file=sys.stderr)
        return 1
    if errors:
        return 1
    if check_only:
        print("CSP hashes OK on %d page(s)" % len(pages))
    else:
        print("CSP stamped: %d updated, %d already current" % (changed, len(pages) - changed))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

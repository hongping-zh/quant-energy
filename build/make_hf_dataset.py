#!/usr/bin/env python3
"""Check (or refresh) the Hugging Face mirror under hf/.

hongping-zh/quant-energy is the single source of truth; the Hugging Face
dataset hongpingzhang/ecocompute-energy-efficiency and the static Space
hongpingzhang/ecocompute-energy-demo are mirrors that
.github/workflows/hf-sync.yml pushes from hf/ after a push to main.

Derived copies owned by this script (refreshed when run without --check):
  hf/dataset/measured.csv      <- data/measured.csv
  hf/dataset/curves.json       <- curves.json
  hf/dataset/replications.csv  <- replications/replications.json (CSV render)
  hf/dataset/assets/<figure>   <- assets/<figure> for every card figure listed

Hand-maintained files checked here:
  hf/dataset/README.md   YAML viewer configs present, relative links resolve,
                         quantenergy.tech links carry the dataset_card UTM tags,
                         the Space is linked
  hf/dataset/metadata/   required files present, non-empty, no git-lfs pointers
  hf/space/README.md     sdk: static, license, datasets: link to the dataset
  hf/space/index.html    embedded DATA equals data/measured.csv, no external
                         scripts/styles/images, quantenergy.tech links UTM-tagged

    python3 build/make_hf_dataset.py           # refresh derived copies
    python3 build/make_hf_dataset.py --check   # fail when anything drifted
"""
import csv
import io
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HF = os.path.join(ROOT, "hf")
DATASET = os.path.join(HF, "dataset")
SPACE = os.path.join(HF, "space")

DATASET_REPO = "hongpingzhang/ecocompute-energy-efficiency"
SPACE_REPO = "hongpingzhang/ecocompute-energy-demo"
SPACE_URL = "https://huggingface.co/spaces/" + SPACE_REPO
CARD_UTM = ("utm_source=huggingface", "utm_medium=dataset_card")
SPACE_UTM = ("utm_source=huggingface", "utm_medium=space")

# Card figures: assets/<name> is copied to hf/dataset/assets/<name> and the
# card refers to it as assets/<name>.
CARD_FIGURES = ["rtx5090-crossover-moved.png"]

# Columns of the HF replications.csv (a flattened view of
# replications/replications.json; bnb/torch/reports stay in the JSON).
REPLICATION_COLUMNS = [
    "handle", "affiliation", "gpu", "arch", "model", "params_b", "precision",
    "dE", "basis", "n", "cv_pct", "date", "window_class", "report", "link",
    "note",
]
WINDOW_CLASSES = ("legacy-generation-window", "decode-only")

# Session metadata mirrored from hongping-zh/ecocompute-dynamic-eval.
REQUIRED_METADATA = (
    "README.md",
    "COMPLETE_DATASET_MEMO.md",
    "a800_metadata.json",
    "rtx4090d_metadata.json",
    "rtx5090_metadata.json",
    "pure_int8_metadata.json",
    "batch_size_experiment/README.md",
    "batch_size_experiment/a800_mistral7b_pure_int8_batch_size_metadata_20260215_131345.json",
    "batch_size_experiment/a800_mistral7b_pure_int8_batch_size_raw_20260215_131345.csv",
    "batch_size_experiment/a800_mistral7b_pure_int8_batch_size_summary_20260215_131345.csv",
    "batch_size_experiment/batch_size_results_20260215.png",
)

LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"
URL_RE = re.compile(r"https?://[^\s)\]>\"']+")


def read_bytes(rel):
    with open(os.path.join(ROOT, rel.replace("/", os.sep)), "rb") as f:
        return f.read()


def published_lf(rel):
    # A Windows checkout has CRLF bytes locally; the published (committed) blob
    # is LF, so derive from the normalized bytes.
    return read_bytes(rel).replace(b"\r\n", b"\n")


def write_bytes(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def render_replications():
    """Render hf/dataset/replications.csv from replications/replications.json."""
    doc = json.loads(read_bytes("replications/replications.json").decode("utf-8"))
    entries = doc["entries"]
    if not entries:
        raise SystemExit("replications.json has no entries")
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(REPLICATION_COLUMNS)
    for i, e in enumerate(entries):
        where = "replications.json entries[%d]" % i
        if not str(e.get("handle") or "").startswith("@"):
            raise SystemExit("%s: handle must start with @: %r" % (where, e.get("handle")))
        if int(e.get("n", 0)) < 1:
            raise SystemExit("%s: n must be >= 1" % where)
        wc = e.get("window_class")
        if wc is not None and wc not in WINDOW_CLASSES:
            raise SystemExit("%s: unknown window_class %r" % (where, wc))
        row = []
        for col in REPLICATION_COLUMNS:
            if col == "window_class":
                # absent/null window_class = pre-v1.2 report: legacy window
                val = wc or "legacy-generation-window"
            else:
                val = e.get(col)
            row.append("" if val is None else str(val))
        writer.writerow(row)
    return buf.getvalue().encode("utf-8")


def derived():
    """hf/dataset-relative path -> fresh bytes computed from the sources."""
    out = {
        "measured.csv": published_lf("data/measured.csv"),
        "curves.json": published_lf("curves.json"),
        "replications.csv": render_replications(),
    }
    for name in CARD_FIGURES:
        out["assets/" + name] = read_bytes("assets/" + name)
    return out


def quantenergy_urls(text):
    return [u for u in URL_RE.findall(text) if "quantenergy.tech" in u]


def check_card():
    errors = []
    path = os.path.join(DATASET, "README.md")
    if not os.path.isfile(path):
        return ["hf/dataset/README.md: missing"]
    text = open(path, encoding="utf-8").read()
    if not text.startswith("---\n"):
        errors.append("hf/dataset/README.md: missing YAML front matter")
    else:
        fm = text.split("\n---\n", 1)[0]
        for needle in ("license: cc-by-4.0", "config_name: measured",
                       "path: measured.csv", "config_name: replications",
                       "path: replications.csv"):
            if needle not in fm:
                errors.append("hf/dataset/README.md front matter: missing %r" % needle)
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if re.match(r"^[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
            continue
        rel = target.split("#", 1)[0].split("?", 1)[0]
        if rel and not os.path.exists(os.path.join(DATASET, rel.replace("/", os.sep))):
            errors.append("hf/dataset/README.md: relative link does not resolve: %s" % target)
    for url in quantenergy_urls(text):
        for tag in CARD_UTM:
            if tag not in url:
                errors.append("hf/dataset/README.md: quantenergy.tech URL lacks %s: %s" % (tag, url))
    if SPACE_URL not in text:
        errors.append("hf/dataset/README.md: no link to the Space %s" % SPACE_URL)
    return errors


def check_metadata():
    errors = []
    base = os.path.join(DATASET, "metadata")
    for rel in REQUIRED_METADATA:
        p = os.path.join(base, rel.replace("/", os.sep))
        if not os.path.isfile(p):
            errors.append("hf/dataset/metadata/%s: missing" % rel)
            continue
        with open(p, "rb") as f:
            b = f.read()
        if not b:
            errors.append("hf/dataset/metadata/%s: empty" % rel)
        elif b.startswith(LFS_POINTER):
            errors.append("hf/dataset/metadata/%s: git-lfs pointer stub, not the file" % rel)
    return errors


def check_space_readme():
    p = os.path.join(SPACE, "README.md")
    if not os.path.isfile(p):
        return ["hf/space/README.md: missing"]
    errors = []
    text = open(p, encoding="utf-8").read()
    if not text.startswith("---\n"):
        return ["hf/space/README.md: missing YAML front matter"]
    fm = text.split("\n---\n", 1)[0]
    for needle in ("sdk: static", "license: cc-by-4.0",
                   "datasets:\n  - " + DATASET_REPO):
        if needle not in fm:
            errors.append("hf/space/README.md front matter: missing %r" % needle)
    for url in quantenergy_urls(text):
        for tag in SPACE_UTM:
            if tag not in url:
                errors.append("hf/space/README.md: quantenergy.tech URL lacks %s: %s" % (tag, url))
    return errors


def expected_space_data():
    """The DATA array hf/space/index.html must embed, from data/measured.csv."""
    text = read_bytes("data/measured.csv").decode("utf-8")
    out = []
    for r in csv.DictReader(io.StringIO(text)):
        fp16 = float(r["energy_fp16_j1k"])
        quant = float(r["energy_quant_j1k"])
        out.append({
            "gpu": r["gpu"],
            "arch": r["arch"],
            "model": r["model"],
            "params_b": float(r["params_b"]),
            "precision": r["precision"],
            "fp16": fp16,
            "quant": quant,
            "dE": round((quant - fp16) / fp16 * 100.0, 1),
            "n": int(r["n_trials"]),
            "basis": r["basis"],
            "note": r["note"],
        })
    return out


def check_space_html():
    p = os.path.join(SPACE, "index.html")
    if not os.path.isfile(p):
        return ["hf/space/index.html: missing"]
    errors = []
    html = open(p, encoding="utf-8").read()
    m = re.search(r"const DATA = (\[.*?\]);", html)
    if not m:
        errors.append("hf/space/index.html: const DATA = [...] not found")
    else:
        try:
            data = json.loads(m.group(1))
        except ValueError as e:
            errors.append("hf/space/index.html: DATA is not valid JSON: %s" % e)
            data = None
        if data is not None:
            want = expected_space_data()
            if len(data) != len(want):
                errors.append("hf/space/index.html: DATA has %d rows, data/measured.csv has %d"
                              % (len(data), len(want)))
            for i, (got, exp) in enumerate(zip(data, want)):
                if got != exp:
                    bad = [k for k in exp if got.get(k) != exp[k]] or ["unexpected keys"]
                    errors.append("hf/space/index.html: DATA[%d] differs from data/measured.csv in %s"
                                  % (i, ", ".join(bad)))
    low = html.lower()
    if re.search(r"<script[^>]+\bsrc\s*=", low):
        errors.append("hf/space/index.html: external <script src> found (page must stay self-contained)")
    if re.search(r"<link\b|</?(?:img|iframe)\b", low):
        errors.append("hf/space/index.html: <link>/<img>/<iframe> found (page must stay self-contained)")
    for href in re.findall(r'href="([^"]+)"', html):
        url = href.replace("&amp;", "&")
        if "quantenergy.tech" in url:
            for tag in SPACE_UTM:
                if tag not in url:
                    errors.append("hf/space/index.html: quantenergy.tech link lacks %s: %s"
                                  % (tag, href))
    return errors


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    check = "--check" in argv
    fresh = derived()
    if not check:
        for rel, blob in fresh.items():
            write_bytes(os.path.join(DATASET, rel.replace("/", os.sep)), blob)
            print("wrote hf/dataset/%s (%d bytes)" % (rel, len(blob)))
    errors = []
    for rel, blob in fresh.items():
        p = os.path.join(DATASET, rel.replace("/", os.sep))
        if not os.path.isfile(p):
            errors.append("hf/dataset/%s: missing (run: python3 build/make_hf_dataset.py)" % rel)
            continue
        with open(p, "rb") as f:
            have = f.read()
        if have != blob:
            errors.append("hf/dataset/%s is stale; regenerate with: python3 build/make_hf_dataset.py" % rel)
    errors += check_card() + check_metadata() + check_space_readme() + check_space_html()
    if errors:
        raise SystemExit("hf/ mirror check failed:\n  " + "\n  ".join(errors))
    print("hf/ mirror is up to date: %d derived files, %d metadata files, "
          "card + Space checks passed" % (len(fresh), len(REQUIRED_METADATA)))


if __name__ == "__main__":
    main()
